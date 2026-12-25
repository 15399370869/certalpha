"""Paper excerpts should be useful immediately without conferring review status."""
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pymupdf
import pytest

from certalpha.chat_progress import begin_progress, public_tool_event, record_progress
from certalpha.knowledge_model import write_pdf_page_store
from certalpha.paper_miner import pdf_dir
from certalpha.research_chat import ChatSession

QUERY = 'asset growth ratio annually at time t-1 sorted deciles'
TARGET = 'We sorted stocks by asset growth ratio annually at time t-1 and constructed ten deciles.'
TITLE = 'Asset growth and portfolio returns'


def fixture_pdf(notes):
    root = Path(pdf_dir(str(notes)))
    root.mkdir(parents=True, exist_ok=True)
    pdf = root / 'article.pdf'
    with pymupdf.open() as doc:
        for i in range(7):
            doc.new_page().insert_text((40, 45), 'Summary at the end of a long period.')
        page = doc.new_page()
        page.insert_text((40, 45), 'Annual Asset Growth\nCAPM\n(2)\n1 / 1\n' +
                         'At the time, the market was volatile.\n' * 20 +
                         '\n' + TARGET + '\nWe also evaluated the weighted portfolios.', fontsize=10)
        doc.save(pdf)
    sidecar = root / 'article.pdf.pages.json'
    store = write_pdf_page_store(pdf, sidecar)
    digest = store['pdf_sha256']
    return {'n': 1, 'url': 'https://example.org/paper', 'title': TITLE, 'id':'fixture', 'source_type':'paper',
            'paper_id': 'pdf:' + digest, 'pdf_sha256': digest, 'pdf_name': pdf.name, 'pdf_verified': True,
            'page_store_path': str(sidecar), 'page_store_name': sidecar.name,
            'page_store_sha256': hashlib.sha256(sidecar.read_bytes()).hexdigest()},store


def legacy_record(src, query=QUERY, page=8):
    preview = '[页级引文候选·待人工复核]\n' + json.dumps([{
        "paper_id": src['paper_id'], "pdf_sha256": src['pdf_sha256'], "page_number":page,
        "section":"需人工确认页内章节", "quote":"No longer in the receipt"
    }], indent=2, ensure_ascii=False)
    return {'type':'tool','ok':True, 'action':'locate_paper_quotes', 'ts':'2026-12-01 00:00:10',
            'detail':query, 'preview': ' '.join(preview[:240].split()), 'dur_ms':17}


def make_chat(notes, src):
    client = Mock()
    bridge = Mock()
    bridge.skills_prompt.return_value = ''
    chat = ChatSession(client, bridge=bridge, notes_dir=str(notes), verbose=False)
    chat.tools.sources = [src]
    chat.tools._download_pdf_temp = Mock(side_effect=AssertionError('must reuse PDF'))
    chat.tools.search_papers = Mock(side_effect=AssertionError('must not search'))
    return chat


def test_visible_quote_uses_dense_passage_with_original_offsets(tmp_path):
    src, store = fixture_pdf(tmp_path)
    chat = make_chat(tmp_path,src)
    events = []
    chat.on_event = events.append
    raw = chat._exec({'action':'locate_paper_quotes','query':QUERY,'source':1})
    rows = json.loads(raw.split('\n',1)[1])
    hit = rows[0]
    assert hit['page_number']==8 and TARGET in hit['quote'] and 'CAPM' not in hit['quote']
    start,end = hit['quote_offsets']
    assert store['pages'][7]['text'][start:end]==hit['quote']
    assert hit['human_review_status']=='PENDING' and hit['entailment_label']=='NOT_CHECKED'
    tool = next(e for e in events if e['type']=='tool')
    visible = public_tool_event(tool)
    assert '未复核' in visible['preview'] and '第 8 页' in visible['preview'] and 'deciles' in visible['preview']
    assert 'pdf_sha256' not in visible['preview'] and 'paper_id' not in visible['preview']
    assert visible['quotes'][0]['quote_offsets']==[start,end]
    state={'status':'running','messages':[{'ts':'2026-12-01'}]}
    begin_progress(state)
    record_progress(state,visible)
    assert state['progress'][0]['events'][0]['quotes']==visible['quotes']
    assert public_tool_event(visible)==visible
    chat.tools._download_pdf_temp.assert_not_called()


def test_old_receipt_relocated_only_from_same_pdf_page_and_without_persistence(tmp_path,monkeypatch):
    from scripts import workspace_server as ws
    monkeypatch.setattr(ws,'WORKDIR',tmp_path/'app')
    monkeypatch.setattr(ws,'CHAT_SESSIONS_FILE',tmp_path/'history.json')
    monkeypatch.setattr(ws,'_notes_dir',lambda:tmp_path/'shared')
    cm=ws.ChatManager()
    session=cm._session("article")
    src,_=fixture_pdf(cm.workflow(session).notes_dir)
    original=legacy_record(src)
    session['research_sources']=[src]
    session['messages']=[{'role':'user','text':'请先给我原文','ts':'2026-12-01 00:00:00'},
                         {'role':'assistant','text':'原始回答','ts':'2026-12-01 00:00:12','refs':[original]}]
    session['status']='done'
    session['progress']=[{'id':'r','question_ts':'2026-12-01 00:00:00','status':'done',
                          'elapsed_ms':500,'events':[original]}]
    with cm.lock:
        cm._persist_locked(session)
    cm=ws.ChatManager()
    previous=copy.deepcopy(cm.sessions["article"]["progress"])
    checked=cm.snapshot("article")
    event=checked['progress'][0]['events'][0]
    assert event["quote_relocated"] and "第 8 页" in event['preview']
    assert event['quotes'][0]['page_number']==8 and TARGET in event['quotes'][0]['quote']
    assert "pdf_sha256" not in checked['messages'][-1]["refs"][0]["preview"]
    assert cm.sessions["article"]["progress"]==previous
    assert ws.ChatManager().sessions["article"]["progress"]==previous
    current=Path(src['page_store_path'])
    current.write_bytes(current.read_bytes()+b'\n')
    stale=cm.snapshot("article")['progress'][0]['events'][0]
    assert 'quotes' not in stale and '未能' in stale['preview']


@pytest.mark.parametrize("problem",["otherhash","wrongpage","missingquery","tampered","pit","strategy","running","noledger"])
def test_history_never_invents_quotes_or_skips_scope(tmp_path,problem):
    from certalpha.chat_paper_quotes import restore_receipts
    src,_=fixture_pdf(tmp_path)
    event=legacy_record(src)
    snap={"progress":[{"events":[event]}],"status":"done"}
    if problem=="otherhash": event["preview"]=event["preview"].replace(src["pdf_sha256"],"a"*64,1)
    if problem=="wrongpage": event["preview"]=event["preview"].replace('"page_number": 8','"page_number": 1')
    if problem=="missingquery": event.pop("detail")
    if problem=="pit": snap["pit_as_of"]="2019-01-01"
    if problem=="strategy": snap["strategyTask"]="s"
    if problem=="running": snap["status"]="running"
    if problem=="tampered": Path(src["page_store_path"]).with_name("article.pdf").write_bytes(b"changed")
    restore_receipts(snap, [] if problem=="noledger" else [src],tmp_path)
    assert "quotes" not in event and 'pdf_sha256' not in event["preview"]


def test_repeated_quotation_only_uses_server_matched_passage_and_resets_next_turn(tmp_path):
    src,_=fixture_pdf(tmp_path)
    chat=make_chat(tmp_path,src)
    chat.tools.sources=[src]
    first=chat._exec({'action':'locate_paper_quotes','source':1,'query':QUERY})
    assert '"quote_offsets"' in first
    leaked=first.replace('constructed ten deciles','HALLUCINATION')
    answer=chat._exec({'action':'reply','text':leaked})
    assert '未复核' in answer and TARGET in answer and '第 8 页' in answer
    assert all(key not in answer for key in ('HALLUCINATION','pdf_sha256','quote_offsets',src['pdf_sha256']))
    assert "未复核" in chat._exec({'action':'reply','text':'按资产增长率分组。'})
    chat.client.chat.side_effect=[json.dumps({'action':'reply','text':'这是另一轮普通回复。'})]
    assert chat.send('你好')=='这是另一轮普通回复。'


def test_quote_receipt_cannot_self_approve_or_leak_private_fields(tmp_path):
    from certalpha.chat_paper_quotes import locate
    _,store=fixture_pdf(tmp_path)
    item=locate(store,QUERY)[0]
    item.update(private_path='secret', reasoning_content='secret',human_review_status='HUMAN_APPROVED',
                entailment_label='ENTAILED',quote='Text API_KEY=secret https://example.org/a?token=secret')
    projected=public_tool_event({'type':'tool','action':'locate_paper_quotes','ok':True,
                                 'quotes':[item,{"page_number":3},None]})
    assert len(projected['quotes'])==1
    assert 'secret' not in str(projected) and 'HUMAN_APPROVED' not in str(projected)
    assert 'PENDING' in str(projected) and 'NOT_CHECKED' in str(projected)
    assert 'quotes' not in public_tool_event({'type':'tool','action':'fetch_url','ok':True,'quotes':[item]})


def test_chinese_phrase_crosses_lines_and_offsets_are_exact():
    from certalpha.chat_paper_quotes import locate
    page='摘要\n'+'其他文字。'*120+'按资产增长率\n分为十组。计算市值加权收益率。'
    rows=locate({'pages':[{'page_number':2,'text':page}],'pdf_sha256':'0'*64},'资产增长率 十组 市值加权')
    a,b=rows[0]['quote_offsets']
    assert rows[0]['quote']==page[a:b] and '市值加权' in rows[0]['quote']
    assert '摘要' not in rows[0]['quote']


def test_quote_revision_wakes_reader_once_without_duplicating_text():
    from certalpha.chat_stream import TurnStream

    stream = TurnStream("one")
    base, cursor = stream.read()
    assert "quoteRevision" not in base
    stream.append("正文")
    initial, cursor = stream.read(cursor, timeout=0)
    assert initial["text"] == "正文"
    stream.quotes_ready()
    event, cursor = stream.read(cursor, timeout=0)
    assert event["quoteRevision"] == 1 and event["text"] == ""
    assert stream.read(cursor, timeout=0)[0] is None
    stream.append("继续")
    next_event, cursor = stream.read(cursor, timeout=0)
    assert next_event["quoteRevision"] == 1 and next_event["text"] == "继续"
    reconnect, _ = stream.read()
    assert reconnect["quoteRevision"] == 1 and reconnect["text"] == "正文继续"
    stream.close("done")
    stream.quotes_ready()
    terminal, _ = stream.read(cursor, timeout=0)
    assert terminal["status"] == "done" and "quoteRevision" not in terminal


@pytest.mark.parametrize("page", [0, 8])
@pytest.mark.parametrize("matched", [True, False])
def test_draft_marks_each_pdf_or_web_passage_before_the_words(page, matched):
    from certalpha.paper_first import _reference

    text = "Stocks are sorted by annual asset growth into ten deciles."
    src = {"n": 1, "id": "example", "title": "Growth", "url": "https://example.org/article"}
    piece = {"page": page, "start": 90, "end": 90 + len(text), "text": text}
    result, found = _reference(src, [piece], text if matched else "invented words")
    assert found is matched
    assert result.index("未复核") < result.index(text)
    assert ("PDF 第 8 页" if page else "网页正文字符") in result
    assert "invented words" not in result


def test_fallback_labels_pdf_and_web_individually_without_inventing_an_excerpt():
    from certalpha.paper_online import reading_receipt

    tools = Mock()
    tools.active_sources.return_value = [
        {"n": 1, "title": "Local", "pdf_verified": True, "excerpt": "Local paragraph"},
        {"n": 2, "title": "Online", "web_url": "https://example.org/a"},
        {"n": 3, "title": "Missing", "pdf_verified": True, "excerpt": ""},
    ]
    tools._selected_papers = {1, 3}
    tools._web_pages = {2: "Online paragraph"}
    tools._current_web.side_effect = lambda row: row["n"] == 2
    result = reading_receipt(tools, "未能生成完整回复")
    assert result.count("未复核") == 2
    assert result.index("未复核") < result.index("Local paragraph")
    assert result.index("Local paragraph") < result.rindex("未复核") < result.index("Online paragraph")
