"""Continuation routing and source recovery without a live LLM/search service."""
import hashlib
import json
from pathlib import Path
import pytest
import pymupdf
from certalpha.chat_research_state import restore_sources, recover_legacy_sources, is_followup
from certalpha.knowledge_model import write_pdf_page_store
from certalpha.paper_miner import pdf_dir
from certalpha.research_chat import ChatSession, _Tools
from scripts import workspace_server as ws


class Bridge:
    def skills_prompt(self): return ''
    def run_script(self, *a): return 'No results found.\n'


class Client:
    def __init__(self, cmds): self.cmds = iter(cmds); self.prompts = []
    def chat(self, system, prompt):
        self.prompts.append(prompt)
        return json.dumps(next(self.cmds), ensure_ascii=False)


@pytest.fixture
def source(tmp_path):
    root = Path(pdf_dir(str(tmp_path))); root.mkdir(parents=True)
    pdf = root / 'paper.pdf'
    doc = pymupdf.open(); page = doc.new_page(); page.insert_text((72,72), 'A value factor paper with testable claims.')
    doc.save(pdf); doc.close()
    sidecar = root / 'paper.pdf.pages.json'
    store = write_pdf_page_store(pdf, sidecar)
    return {'id':'paper-id','url':'https://example.org/paper','title':'Value research',
            'source_type':'paper','pdf_name':pdf.name,'pdf_sha256':store['pdf_sha256'],
            'page_store_name':sidecar.name,'page_store_sha256':hashlib.sha256(sidecar.read_bytes()).hexdigest()}


def test_saved_source_reverified_not_blindly_trusted(tmp_path, source):
    good = restore_sources([source], tmp_path)[0]
    assert good['pdf_verified'] and good['restore_status'] == 'REVERIFIED_LOCAL_PDF'
    source['pdf_sha256'] = '0' * 64
    bad = restore_sources([source], tmp_path)[0]
    assert not bad['pdf_verified'] and not bad.get('page_store_path')


def test_source_path_escape_blocked(tmp_path, source):
    source['page_store_name'] = '../../outside.json'
    result = restore_sources([source], tmp_path)[0]
    assert not result['pdf_verified'] and '超出' in result['restore_error']


def test_prior_prose_cannot_mark_missing_pdf_verified(tmp_path):
    result = restore_sources([{'id':'x','url':'https://example.org','pdf_verified':True}], tmp_path)
    assert not result[0]['pdf_verified']


def test_source_state_survives_chat_manager_restart(tmp_path, source, monkeypatch):
    monkeypatch.setattr(ws,'CHAT_SESSIONS_FILE',tmp_path/'chat.json')
    manager = ws.ChatManager(); sess = manager._session('one')
    chat = ChatSession(Client([]), bridge=Bridge(), notes_dir=str(tmp_path), verbose=False)
    chat.tools.sources = [source]; sess['chat_session'] = chat
    with manager.lock: manager._persist_locked()
    restored = ws.ChatManager().sessions['one']['research_sources']
    assert restore_sources(restored,tmp_path)[0]['pdf_verified']


def test_followup_uses_history_and_registered_source_without_search(tmp_path, source):
    client = Client([{'action':'search_papers','query':'shell value'},
                     {'action':'reply','text':'前文价值假设需要账面权益与市值数据；不能用反转占位。'}])
    s = ChatSession(client, bridge=Bridge(), notes_dir=str(tmp_path), verbose=False)
    s.history = [{'role':'assistant','content':'前文假设：剔除最小市值组后检查价值效应。'}]
    s.tools.sources = [source]
    s.tools.search_papers = lambda *a: pytest.fail('followup must not search')
    out = s.send('重新给出因子表达式')
    assert '前文价值假设' in out
    assert 'Value research' in client.prompts[0] and '前文假设' in client.prompts[0]
    assert '本轮为前文追问' in client.prompts[0]


def test_repeated_search_attempts_stop_without_external_call(tmp_path):
    s = ChatSession(Client([{'action':'search_papers','query':'one'},
        {'action':'search_papers','query':'two'}]), bridge=Bridge(), notes_dir=str(tmp_path), verbose=False)
    s.history = [{'role':'assistant','content':'已有假设'}]
    s.tools.search_papers = lambda *a: pytest.fail('must not search')
    assert '停止重复检索' in s.send('重新给出因子表达式')


def test_explicit_new_search_is_not_blocked():
    history=[{'role':'assistant','content':'previous'}]
    assert not is_followup('继续搜索新的A股论文', history)
    assert not is_followup('重新寻找关于a股的论文', history)
    assert is_followup('根据前文重新给出公式', history)


def test_empty_arxiv_falls_back_to_openalex(tmp_path):
    t = _Tools(bridge=Bridge(), notes_dir=str(tmp_path)); calls=[]
    t._openalex_search = lambda *a: calls.append(a) or 'found a relevant source'
    assert t.search_papers('query') == 'found a relevant source'
    assert len(calls)==1


def test_empty_both_is_not_marked_success(tmp_path):
    s=ChatSession(Client([]),bridge=Bridge(),notes_dir=str(tmp_path),verbose=False)
    def empty(*a): raise LookupError('no results')
    s.tools._openalex_search=empty
    events=[]; s.on_event=events.append
    out=s._exec_once({'action':'search_papers','query':'query'})
    assert out.startswith('[检索无结果]') and events[-1]['ok'] is False


def test_legacy_recovery_requires_unique_exact_passage(tmp_path, source):
    quote='A value factor paper with testable claims.'
    text=f'# 自动摄入: {source["title"]}\n- **来源**: arxiv — {source["url"]}\n- **Source ID**: {source["id"]}\n'
    for k, field in [('pdf_name','PDF'),('pdf_sha256','PDF SHA256'),('page_store_name','页级原文侧车'),('page_store_sha256','页级侧车 SHA256')]:
        text+=f'- **{field}**: {source[k]}\n'
    text+='\n'+quote
    (tmp_path/'papermine_test_chat_one.md').write_text(text,encoding='utf-8')
    messages=[{'role':'assistant','text':f'原文：“{quote}”'}]
    assert len(recover_legacy_sources(messages,tmp_path))==1
    (tmp_path/'papermine_test_chat_two.md').write_text(text.replace('paper-id','second-id'),encoding='utf-8')
    assert recover_legacy_sources(messages,tmp_path)==[]


def test_plain_reply_not_cut_at_2000_chars(tmp_path):
    class Plain:
        def chat(self,*a): return '说明文字'*600+'TAIL_NOT_TRUNCATED'
    s=ChatSession(Plain(),bridge=Bridge(),notes_dir=str(tmp_path),verbose=False)
    assert s.send('说明情况').endswith('TAIL_NOT_TRUNCATED')


def test_recovery_reuses_only_proved_bytes_and_quote_identity(tmp_path, source, monkeypatch):
    from certalpha import knowledge_model
    original = knowledge_model.read_pdf_page_store
    calls = []
    def counted(page):
        calls.append(page)
        return original(page)
    monkeypatch.setattr(knowledge_model, "read_pdf_page_store", counted)
    first = restore_sources([source], tmp_path)[0]
    assert first["pdf_verified"]
    assert restore_sources([first], tmp_path)[0]["pdf_verified"]
    assert len(calls) == 1
    false_quote = dict(first, recovery_quotes=["missingquote"])
    assert not restore_sources([false_quote], tmp_path)[0]["pdf_verified"]
    page = Path(first["page_store_path"])
    pdf = page.with_name(first["pdf_name"])
    pdf_initial, page_initial = pdf.read_bytes(), page.read_bytes()
    pdf.write_bytes(pdf_initial[:-2] + b"XX")
    assert not restore_sources([first], tmp_path)[0]["pdf_verified"]
    pdf.write_bytes(pdf_initial)
    page.write_bytes(page_initial + b"\n")
    assert not restore_sources([first], tmp_path)[0]["pdf_verified"]
    page.write_bytes(page_initial)
    assert restore_sources([first], tmp_path)[0]["pdf_verified"]


def test_deep_workflow_paths_recover_pdf_and_method_without_redownload(tmp_path):
    from certalpha.paper_miner import (DocMeta, save_pdf_original, ensure_pdf_page_store,
                                        ensure_paper_method_spec)
    # Even when the PDF itself fits, the .method_spec.json suffix can cross
    # the Windows MAX_PATH boundary. Keep the same filenames on every reload.
    notes = tmp_path / ("深" * max(10, 199 - len(str(tmp_path))))
    path = tmp_path / "input.pdf"
    with pymupdf.open() as paper:
        page = paper.new_page()
        page.insert_text((40, 45), "Accounting and Stock Returns\n" +
                         "\n".join(f"Year {2000 + i}: accounting signal and forecast errors, rank {i*i}."
                                   for i in range(22)))
        paper.set_metadata({"title": "Accounting and Stock Returns"})
        paper.save(path)
    doc = DocMeta(title="Accounting and Stock Returns", source="local_pdf", source_url=str(path))
    name = save_pdf_original(doc, str(notes), strict=True, content_addressed=True)
    ensure_pdf_page_store(doc, str(notes), strict=True)
    method = ensure_paper_method_spec(doc, str(notes), strict=True)
    assert method == name + ".method_spec.json" and len(str(notes / "rag_pdfs" / method)) > 260
    row = {**vars(doc), "id": "fixture", "url": "https://example.org/fixture"}
    result = restore_sources([row], notes)[0]
    assert result["pdf_verified"] and result["restore_status"] == "REVERIFIED_LOCAL_PDF"
    assert Path(result["method_spec_path"]).read_bytes()
    assert Path(result["page_store_path"]).name == doc.page_store_name
    assert ensure_paper_method_spec(doc, str(notes), strict=True) == method
