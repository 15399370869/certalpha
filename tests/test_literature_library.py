import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pymupdf
import pytest

from certalpha.literature_library import (ingest_original, read_state, deletion_preview,
    delete_item, restore_item, hidden_documents, deleted_articles, pdf_removed, save_machine_draft)
from certalpha.knowledge_model import write_pdf_page_store, read_pdf_page_store
from certalpha.rag_evidence import get_index


def source(tmp_path, content='Momentum signal with a sample period and trading costs.'):
    root = tmp_path / 'session'
    root.mkdir(exist_ok=True)
    pdf = root / 'same-title.pdf'
    d = pymupdf.open()
    for n in range(2):
        page = d.new_page()
        page.insert_text((72, 72), f'Page {n+1}: {content}')
    d.save(str(pdf))
    d.close()
    sidecar = root / 'same-title.pdf.pages.json'
    store = write_pdf_page_store(pdf, sidecar)
    return dict(n=1, id='test:paper', title='Synthetic paper', url='https://example.org/paper',
                source_type='paper', pdf_verified=True, pdf_sha256=store['pdf_sha256'],
                page_store_path=str(sidecar), page_store_sha256=hashlib.sha256(sidecar.read_bytes()).hexdigest(),
                excerpt='AI INVENTED CLAIM MUST NEVER ENTER ORIGINAL')


def test_ingest_verified_original_and_exclude_machine_claim(tmp_path):
    src = source(tmp_path)
    root = tmp_path / 'shared'
    result = ingest_original(src, root)
    assert result['status'] == 'INGESTED'
    text = (root/result['doc']).read_text(encoding='utf-8')
    assert 'AI INVENTED' not in text
    assert 'PDF 原文第 2 页' in text
    assert 'PENDING' in text
    assert result['claim_status'] == 'NOT_CHECKED'
    store = read_pdf_page_store(root/'rag_pdfs'/result['page_store'])
    assert store['pdf_sha256'] == src['pdf_sha256']
    assert result['doc'] in {c.doc for c in get_index(str(root)).chunks}


def test_idempotent_and_concurrent_duplicate(tmp_path):
    src = source(tmp_path);root = tmp_path/'shared'
    with ThreadPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(lambda _: ingest_original(src,root),range(3)))
    assert len({r['doc'] for r in results}) == 1
    assert sum(r['status']=='INGESTED' for r in results)==1
    assert len(read_state(root)['originals'])==1
    assert len(list(root.glob('papermine_original_*.md')))==1


def test_same_title_different_pdf_is_new_version(tmp_path):
    a = tmp_path/'a';a.mkdir(); b = tmp_path/'b';b.mkdir()
    root=tmp_path/'shared'
    x=ingest_original(source(a),root)
    y=ingest_original(source(b,'Different content and new evidence.'),root)
    assert x['pdf']!=y['pdf'] and x['doc']!=y['doc']


@pytest.mark.parametrize('field', ['pdf_sha256','page_store_sha256'])
def test_tampered_identity_rejected(tmp_path,field):
    src=source(tmp_path);src[field]='0'*64
    with pytest.raises(ValueError):
        ingest_original(src,tmp_path/'shared')
    assert not list((tmp_path/'shared').glob('*.md'))


def test_tampered_pdf_rejected(tmp_path):
    src=source(tmp_path)
    (tmp_path/'session/same-title.pdf').write_bytes(b'%PDF-invalid')
    with pytest.raises(ValueError):
        ingest_original(src,tmp_path/'shared')


def test_original_not_silently_overwritten(tmp_path):
    src=source(tmp_path);root=tmp_path/'shared';r=ingest_original(src,root)
    (root/r['doc']).write_text('corrupt',encoding='utf-8')
    with pytest.raises(ValueError,match='被修改'):
        ingest_original(src,root)


def test_draft_is_separate_pending_and_not_indexed(tmp_path):
    root=tmp_path/'shared';r=ingest_original(source(tmp_path),root)
    before=(root/r['doc']).read_bytes()
    name=save_machine_draft(root,r['doc'],'AI analysis fixture','session-A')
    assert name==save_machine_draft(root,r['doc'],'AI analysis fixture','session-A')
    assert (root/r['doc']).read_bytes()==before
    assert 'PENDING' in (root/name).read_text(encoding='utf-8')
    assert name not in {c.doc for c in get_index(str(root)).chunks}


@pytest.mark.parametrize('scope',['article','pdf'])
def test_delete_restore_and_cache_refresh(tmp_path,scope):
    root=tmp_path/'shared';src=source(tmp_path);r=ingest_original(src,root)
    index=get_index(str(root));plan=deletion_preview(root,r['doc'],scope)
    removed=delete_item(root,r['doc'],scope,plan['token'])
    assert delete_item(root,r['doc'],scope,plan['token'])['id']==removed['id']
    assert r['doc'] in hidden_documents(root)
    assert pdf_removed(root,r['pdf'])
    assert get_index(str(root)) is not index
    assert r['doc'] not in {c.doc for c in get_index(str(root)).chunks}
    assert (root/'rag_pdfs'/r['pdf']).exists() # historic evidence kept
    assert ingest_original(src,root)['status']=='RECYCLED'
    restore_item(root,removed['id'])
    assert not pdf_removed(root,r['pdf'])
    assert r['doc'] in {c.doc for c in get_index(str(root)).chunks}


def test_shared_pdf_article_delete_keeps_other_document_access(tmp_path):
    root=tmp_path/'shared';r=ingest_original(source(tmp_path),root)
    other=root/'papermine_other.md'
    other.write_bytes((root/r['doc']).read_bytes())
    plan=deletion_preview(root,r['doc'])
    delete_item(root,r['doc'],'article',plan['token'])
    assert not pdf_removed(root,r['pdf'])
    plan=deletion_preview(root,other.name,'pdf')
    assert set(plan['affected_docs'])=={other.name,r['doc']}
    delete_item(root,other.name,'pdf',plan['token'])
    assert pdf_removed(root,r['pdf'])


@pytest.mark.parametrize('name',['../a.md','a/../x.md','C:evil.md','a\\x.md','config.json'])
def test_invalid_delete_path(tmp_path,name):
    with pytest.raises(ValueError):
        deletion_preview(tmp_path,name)


def test_changed_file_rejects_old_confirmation_and_restore(tmp_path):
    root=tmp_path/'shared';r=ingest_original(source(tmp_path),root)
    plan=deletion_preview(root,r['doc'])
    p=root/r['doc'];p.write_bytes(p.read_bytes()+b'\nchanged')
    with pytest.raises(ValueError,match='变化'):
        delete_item(root,r['doc'],'article',plan['token'])
    plan=deletion_preview(root,r['doc']);row=delete_item(root,r['doc'],'article',plan['token'])
    p.write_bytes(p.read_bytes()+b'\nchanged again')
    with pytest.raises(ValueError,match='变化'):
        restore_item(root,row['id'])


def test_corrupt_registry_does_not_reset_or_publish_article(tmp_path):
    src=source(tmp_path);root=tmp_path/'shared';root.mkdir()
    (root/'kb_corpus.json').write_text('broken',encoding='utf-8')
    with pytest.raises(ValueError):
        ingest_original(src,root)
    assert (root/'kb_corpus.json').read_text()=='broken'
    assert not list(root.glob('*.md'))


def test_new_alias_of_deleted_pdf_stays_out_of_retrieval(tmp_path):
    root=tmp_path/'shared';r=ingest_original(source(tmp_path),root)
    plan=deletion_preview(root,r['doc'],'pdf')
    delete_item(root,r['doc'],'pdf',plan['token'])
    alias=root/'papermine_original_alias.md'
    alias.write_bytes((root/r['doc']).read_bytes())
    assert alias.name in hidden_documents(root)
    assert alias.name not in {c.doc for c in get_index(str(root)).chunks}


def test_article_catalog_and_reader_respect_deletion(tmp_path,monkeypatch):
    import certalpha._paths as paths
    from scripts import workspace_server as ws
    root=tmp_path/'shared';r=ingest_original(source(tmp_path),root)
    draft=save_machine_draft(root,r['doc'],'Unverified model conclusions','test')
    monkeypatch.setattr(paths,'NOTES_DIR',root)
    monkeypatch.setattr(ws,'_load_rag_summaries',lambda: {})
    monkeypatch.setattr(ws,'_load_groups',lambda: {})
    catalog={a['doc']:a for a in ws._rag_articles()}
    assert catalog[r['doc']]['documentRole']=='ORIGINAL_LITERATURE'
    assert catalog[r['doc']]['pageStoreValid'] is True
    assert catalog[r['doc']]['methodSpecReviewed'] is False
    assert catalog[draft]['reviewStatus']=='PENDING'
    assert catalog[draft]['date']==''
    ws._rag_reader_source(r['doc'])
    plan=deletion_preview(root,r['doc'],'pdf')
    removed=delete_item(root,r['doc'],'pdf',plan['token'])
    assert next(a for a in ws._rag_articles() if a['doc']==r['doc'])['pdfDeleted']
    with pytest.raises(ValueError):
        ws._rag_reader_source(r['doc'])
    restore_item(root,removed['id'])
    ws._rag_reader_source(r['doc'])
    plan=deletion_preview(root,draft)
    delete_item(root,draft,'article',plan['token'])
    assert draft not in {a['doc'] for a in ws._rag_articles()}
    assert ws._rag_article_detail(draft) is None


def test_isolated_chat_download_registers_shared_original(tmp_path,monkeypatch):
    import shutil
    from certalpha.research_chat import _Tools
    fixture=source(tmp_path)
    root=tmp_path/'shared'
    tool=_Tools(bridge=object(),notes_dir=str(root))
    tool.workflow_isolated=True
    tool.notes_dir=tmp_path/'workflow'
    tool.sources=[dict(n=1,id='openalex:fixture',title='Synthetic paper',
                       url='https://example.org/paper',pdf_url='https://example.org/paper.pdf',source_type='paper')]
    def download(_url):
        temp=tmp_path/'download.pdf'
        shutil.copyfile(tmp_path/'session'/'same-title.pdf',temp)
        return str(temp)
    monkeypatch.setattr(tool,'_download_pdf_temp',download)
    output=tool.download_paper_pdf(1)
    assert 'status=verified_local' in output
    assert tool.sources[0]['library_status']=='INGESTED'
    assert (root/tool.sources[0]['rag_doc']).exists()
    assert fixture['pdf_sha256']==tool.sources[0]['pdf_sha256']
