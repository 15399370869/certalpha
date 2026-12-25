"""Verified original literature and reversible catalog deletion, never certification."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit
import uuid

from .task_control import file_lock

STATE_FILE = 'rag_library_state.json'


def _bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(',', ':')) + '\n').encode('utf-8')


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat()


def read_state(root):
    path = Path(root) / STATE_FILE
    if not path.exists():
        return {'schema': 'literature-library/v1', 'originals': {}, 'trash': []}
    state = json.loads(path.read_bytes())
    if (state.get('schema') != 'literature-library/v1' or
            not isinstance(state.get('originals'), dict) or not isinstance(state.get('trash'), list)):
        raise ValueError('文献库状态损坏，操作已阻止')
    return state


@contextmanager
def _locked(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with file_lock(root / STATE_FILE) as acquired:
        if not acquired:
            raise TimeoutError('文献库正忙，请重试')
        yield root


def _replace(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.library-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _publish(path, raw):
    """Never overwrite a different version, including concurrent writers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f'已有文献内容冲突：{path.name}')
        return
    fd, temp = tempfile.mkstemp(prefix='.library-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(raw)
        try:
            # Windows rename refuses to replace an existing destination and is
            # atomic; it does not need hard-link permissions in a sandbox.
            if os.name == 'nt':
                os.rename(temp, path)
            else:
                os.link(temp, path)
        except FileExistsError:
            if path.read_bytes() != raw:
                raise ValueError(f'并发文献内容冲突：{path.name}')
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _safe_file(root, name, suffix):
    if (not isinstance(name, str) or not name or name != Path(name).name
            or any(c in name for c in ('/', '\\', ':')) or not name.endswith(suffix)):
        raise ValueError('文献文件名非法')
    path = (Path(root) / name).resolve()
    if path.parent != Path(root).resolve():
        raise ValueError('文献路径越界')
    return path


def _field(text, label):
    m = re.search(rf'^- \*\*{re.escape(label)}\*\*:[ \t]*([^\r\n]*)', text, re.M)
    return m.group(1).strip() if m else ''


def hidden_documents(root, state=None, *, usage=None):
    state = read_state(root) if state is None else state
    active = [row for row in state['trash'] if row['active']]
    hidden = {doc for row in active for doc in row['hidden_docs']}
    removed_pdfs = {row['pdf'] for row in active if row['scope'] == 'pdf'}
    if removed_pdfs:
        from .rag_usage import Usage
        usage = usage or Usage(root)
        hidden.update(p.name for p in Path(root).glob('*.md')
                      if usage.allows(p.name) and _field(p.read_text(encoding='utf-8'), 'PDF') in removed_pdfs)
    return hidden


def deleted_articles(root, state=None):
    state = read_state(root) if state is None else state
    return {row['doc'] for row in state['trash'] if row['active'] and row['scope'] == 'article'}


def pdf_removed(root, name, state=None):
    state = read_state(root) if state is None else state
    active = [r for r in state['trash'] if r['active']]
    if any(r['scope'] == 'pdf' and r.get('pdf') == name for r in active):
        return True
    if not any(r.get('pdf') == name for r in active):
        return False
    hidden = deleted_articles(root, state)
    from .rag_usage import Usage
    usage = Usage(root)
    return not any(p.name not in hidden and usage.allows(p.name) and _field(p.read_text(encoding='utf-8'), 'PDF') == name
                   for p in Path(root).glob('*.md'))


def ingest_original(source, shared_root):
    """Reverify local originals; model summaries never enter the original card."""
    from .knowledge_model import read_pdf_page_store
    from .paper_method_spec import build_paper_method_spec, validate_paper_method_spec
    from .rag_usage import Usage
    usage = Usage(shared_root)
    if usage.managed and not usage.allows('papermine_original_'+str(source.get('pdf_sha256',''))+'.md'):
        raise ValueError('当前使用权限仅限元数据，未摄入原件')
    page_path = Path(str(source.get('page_store_path') or ''))
    if not page_path.is_file():
        raise ValueError('缺少已校验的分页正文')
    store = read_pdf_page_store(page_path)
    if (_sha(page_path.read_bytes()) != source.get('page_store_sha256') or
            store['pdf_sha256'] != source.get('pdf_sha256')):
        raise ValueError('来源账本与 PDF/分页正文哈希不一致')
    original_pdf = _safe_file(page_path.parent, store['pdf_name'], '.pdf')
    raw_pdf = original_pdf.read_bytes()
    sha = _sha(raw_pdf)
    if sha != store['pdf_sha256']:
        raise ValueError('原始 PDF 在摄入期间发生变化')
    if not any(p['text'].strip() for p in store['pages']):
        raise ValueError('PDF 无可检索正文，需要 OCR')
    url = str(source.get('url') or '').strip()
    if urlsplit(url).scheme not in ('http', 'https') or not urlsplit(url).netloc:
        raise ValueError('原始文献缺少有效来源 URL')
    title = ' '.join(str(source.get('title') or source.get('id') or '未命名论文').split())
    doc = f'papermine_original_{sha}.md'
    pdf_name = f'original_{sha}.pdf'
    pages_name, method_name = pdf_name + '.pages.json', pdf_name + '.method_spec.json'
    canonical = deepcopy(store)
    canonical['pdf_name'] = pdf_name
    pages_raw = _bytes(canonical)
    with _locked(shared_root) as root:
        state = read_state(root)
        existing = state['originals'].get(sha)
        if existing:
            # Never silently repair a corrupt catalog or restore a user deletion.
            for name, expected in existing['files'].items():
                path = root / name
                if not path.is_file() or _sha(path.read_bytes()) != expected:
                    raise ValueError(f'已摄入原件或卡片被修改：{name}')
            return {**existing, 'status': 'RECYCLED' if doc in hidden_documents(root, state) else 'EXISTING'}
        _publish(root / 'rag_pdfs' / pdf_name, raw_pdf)
        _publish(root / 'rag_pdfs' / pages_name, pages_raw)
        copied = read_pdf_page_store(root / 'rag_pdfs' / pages_name)
        method = build_paper_method_spec(copied, title=title, paper_id='pdf:' + sha)
        validation = validate_paper_method_spec(method, page_store=copied)
        if not validation['ok']:
            raise ValueError('机器方法草稿结构校验失败')
        method_raw = _bytes(method)
        _publish(root / 'rag_pdfs' / method_name, method_raw)
        # Metadata from the source ledger; no model-generated excerpt/abstract used.
        fields = {'来源': 'local_pdf — ' + url, 'Source ID': str(source.get('id') or ''),
                  'Paper ID': 'pdf:' + sha, '文档角色': 'ORIGINAL_LITERATURE',
                  '状态': '已校验原始文献；论文主张未核验',
                  '日期': str(source.get('published') or ''), 'PDF': pdf_name,
                  'PDF状态': 'verified_local', 'PDF SHA256': sha, 'PDF字节数': len(raw_pdf),
                  'PDF文本字符数': sum(len(p['text']) for p in copied['pages']),
                  '页级原文侧车': pages_name, '页级侧车 SHA256': _sha(pages_raw),
                  '论文方法规格': method_name, '方法规格 SHA256': _sha(method_raw),
                  '方法规格状态': '机器草稿／待核验（PENDING）'}
        lines = [f'# 原始文献: {title}', ''] + [f'- **{k}**: {str(v).replace(chr(10), " ").replace(chr(13), " ")}' for k, v in fields.items()]
        lines += ['', '文件核验只证明原件身份，不证明论文结论成立；AI 解读另存机器草稿。']
        for page in copied['pages']:
            lines += ['', f"## PDF 原文第 {page['page_number']} 页", '', page['text']]
        note_raw = ('\n'.join(lines) + '\n').encode('utf-8')
        # Register only this class of originals, never broaden arbitrary notes.
        registry_path = root / 'kb_corpus.json'
        with file_lock(registry_path) as acquired:
            if not acquired:
                raise TimeoutError('语料注册表正忙')
            registry = json.loads(registry_path.read_bytes()) if registry_path.exists() else {'dirs': []}
            if not isinstance(registry.get('dirs'), list):
                raise ValueError('语料注册表损坏')
            entry = {'dir': '.', 'include': ['papermine_original_*.md'], 'exclude': []}
            if entry not in registry['dirs']:
                registry['dirs'].append(entry)
                _replace(registry_path, _bytes(registry))
        _publish(root / doc, note_raw)
        record = dict(doc=doc, paper_id='pdf:' + sha, title=title, url=url, ingested_at=_now(),
                      pdf=pdf_name, page_store=pages_name, claim_status='NOT_CHECKED',
                      method_review_status='PENDING', files={doc: _sha(note_raw),
                      'rag_pdfs/' + pdf_name: sha, 'rag_pdfs/' + pages_name: _sha(pages_raw),
                      'rag_pdfs/' + method_name: _sha(method_raw)})
        state['originals'][sha] = record
        _replace(root / STATE_FILE, _bytes(state))
        return {**record, 'status': 'INGESTED'}


def deletion_preview(root, doc, scope='article'):
    root = Path(root).resolve()
    path = _safe_file(root, doc, '.md')
    if not doc.startswith(('papermine_', 'reading_notes_', 'learning_', 'kb_skill_anchors')):
        raise ValueError('仅允许删除文章库中的文档')
    if scope not in ('article', 'pdf'):
        raise ValueError('删除范围非法')
    from .rag_usage import Usage
    usage = Usage(root)
    if not usage.allows(doc):
        raise ValueError('当前使用权限不允许读取待删除文档正文')
    text = path.read_text(encoding='utf-8')
    pdf = _field(text, 'PDF')
    if scope == 'pdf' and not pdf:
        raise ValueError('此文档没有关联 PDF')
    files = [{'name': doc, 'sha256': _sha(path.read_bytes()), 'kind': 'document'}]
    for label, suffix in [('PDF', '.pdf'), ('页级原文侧车', '.json'), ('论文方法规格', '.json')]:
        name = _field(text, label)
        if name:
            asset = _safe_file(root / 'rag_pdfs', name, suffix)
            files.append(dict(name='rag_pdfs/' + name, sha256=_sha(asset.read_bytes()) if asset.exists() and usage.allows(asset.relative_to(root)) else None, kind=label))
    related = sorted(p.name for p in root.glob('*.md')
                     if pdf and usage.allows(p.name) and _field(p.read_text(encoding='utf-8'), 'PDF') == pdf)
    plan = dict(doc=doc, scope=scope, pdf=pdf, files=files,
                affected_docs=related if scope == 'pdf' else [doc],
                related_docs=related, storage_policy='SOFT_DELETE_KEEP_EVIDENCE',
                notice='从文章库和检索移除，原件保留用于历史证据与恢复；不释放磁盘空间。')
    plan['token'] = _sha(_bytes(plan))
    return plan


def delete_item(root, doc, scope, token):
    with _locked(root) as root:
        plan = deletion_preview(root, doc, scope)
        if not token or token != plan['token']:
            raise ValueError('文档已变化，请重新查看删除清单')
        state = read_state(root)
        previous = next((r for r in state['trash'] if r['active'] and r['token'] == token), None)
        if previous:
            return previous
        row = {**plan, 'id': uuid.uuid4().hex, 'deleted_at': _now(), 'active': True,
               'hidden_docs': plan['affected_docs']}
        state['trash'].append(row)
        _replace(root / STATE_FILE, _bytes(state))
        return row


def restore_item(root, item_id):
    with _locked(root) as root:
        state = read_state(root)
        row = next((r for r in state['trash'] if r['id'] == item_id), None)
        if row is None:
            raise ValueError('回收记录不存在')
        if row['active']:
            for item in row['files']:
                path = root / item['name']
                actual = _sha(path.read_bytes()) if path.exists() else None
                if actual != item['sha256']:
                    raise ValueError('回收后的文件已变化，恢复已阻止')
            row['active'] = False
            row['restored_at'] = _now()
            _replace(root / STATE_FILE, _bytes(state))
        return row


def save_machine_draft(root, paper_doc, text, origin):
    """Separate, excluded self-generated note; cannot overwrite original evidence."""
    original = _safe_file(root, paper_doc, '.md')
    if not original.is_file():
        raise ValueError('关联原始文献不存在')
    from .rag_usage import Usage
    if not Usage(root).allows(paper_doc):
        raise ValueError('当前使用权限不能读取原件')
    title = original.read_text(encoding='utf-8').splitlines()[0].lstrip('# ').removeprefix('原始文献: ')
    identity = _sha(_bytes([paper_doc, text, origin]))
    name = f'reading_notes_chat_draft_{identity}.md'
    raw = (f'# AI 精读机器草稿／待核验：{title}\n\n> 来源: 对话式研究助手\n\n'
           f'- **文档角色**: MACHINE_DRAFT\n- **核验状态**: PENDING\n'
           f'- **关联原始文献**: {paper_doc}\n- **会话来源**: {origin}\n\n'
           '以下内容由模型生成，不是论文原文；不得独立作为可信理论或实证证据。\n\n' + text + '\n').encode('utf-8')
    with _locked(root) as root:
        _publish(root / name, raw)
    return name
