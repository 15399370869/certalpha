"""Incident replay for the daily A-share paper request. No network or paid model."""
import json
from unittest.mock import Mock
from urllib.error import HTTPError

import pymupdf
import pytest

from certalpha.paper_search_fallback import crossref_rows
from certalpha.paper_selection import paper_intent, request_for
from certalpha.research_chat import ChatSession, _Tools

ASK = "随便获取一篇a股日频论文，提出经济假设，给出因子表达式"
GOOD = "Daily stock returns in the Chinese A-share market"
SECOND = "Daily stock momentum on the Shanghai Stock Exchange"
FIGURES = [
    "Figure 4.16. Modal shares in urban China, 2050",
    "Figure 4.4. China: Shares of agriculture in GDP and employment, 1995-2007",
    "Export shares of services into China and Hong Kong (China), 2006 versus 2000",
]


def skill(*titles):
    return "\n".join(
        f"{i}. {title}\n   ID: 2403.1111{i}v1 | Published: 2024-03-01\n"
        "   Categories: q-fin.ST\n   Abstract: We examine the data.\n"
        for i, title in enumerate(titles, 1))


def cr(title, number, *, pdf=True, kind="journal-article"):
    return {"DOI": f"10.1234/test{number}", "type": kind, "title": [title],
            "link": [{"content-type": "application/pdf",
                      "URL": f"https://example.org/{number}.pdf"}] if pdf else []}


def crossref(monkeypatch, *items):
    fetch = Mock(return_value=json.dumps({"message": {"items": items}}).encode())
    monkeypatch.setattr("certalpha.free_sources.fetch", fetch)
    return fetch


def oa(monkeypatch, *items):
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.read.return_value = json.dumps({"results": list(items)}).encode()
    call = Mock(return_value=response)
    monkeypatch.setattr("certalpha.research_chat._urlreq.urlopen", call)
    return call


def make_pdf(path, title):
    with pymupdf.open() as pdf:
        p = pdf.new_page()
        p.insert_text((30, 48), title + "\n" + "\n".join(
            f"Observation {i}: daily stock returns of Shanghai A-shares, close to close."
            for i in range(24)), fontsize=10)
        pdf.save(path)
    return str(path)


@pytest.fixture
def session(tmp_path, monkeypatch):
    bridge = Mock()
    bridge.skills_prompt.return_value = ""
    bridge.run_script.return_value = "No results found."
    s = ChatSession(Mock(), bridge=bridge, notes_dir=str(tmp_path), verbose=False)
    s.tools.begin_paper_turn(ASK, True)
    oa(monkeypatch)
    crossref(monkeypatch)
    monkeypatch.setattr(_Tools, "_download_pdf_temp", lambda *a: pytest.fail("real download"))
    return s


@pytest.mark.parametrize("title", FIGURES + [
    "Daily exports and agricultural shares of China",
    "Intraday patterns of Chinese A-share prices",
    "Monthly returns of Shanghai Stock Exchange stocks",
    "Intraday patterns in Chinese A-share stocks and daily periodicity of bid-ask spreads",
    "Daily returns of a share of a US company",
    "Daily stock returns in Hong Kong",
])
def test_real_request_does_not_accept_shares_or_wrong_frequency(title):
    assert not request_for(ASK, "asset pricing").accepts({"title": title})


def test_daily_is_a_constraint_even_when_tool_omits_it():
    spec = request_for(ASK, "China A shares")
    assert "daily" in spec.arxiv_query().lower()
    assert "daily" in spec.query.lower()
    for row in ({"title": GOOD}, {"title": "沪深股票日收益率研究"},
                {"title": "Stock networks", "excerpt": "We use daily closing prices of SSE A-shares."}):
        assert spec.accepts(row)
    another = request_for(paper_intent("换一篇", [{"role": "user", "content": ASK}]), "")
    assert not another.accepts({"title": "Intraday A-share returns"})
    assert another.accepts({"title": GOOD})


def test_crossref_rejects_components_even_if_title_or_link_looks_good(monkeypatch):
    crossref(monkeypatch, cr(GOOD, 1, kind="component"), cr("Figure 1. " + GOOD, 2),
             cr(GOOD, 3, kind="dataset"), cr(SECOND, 4))
    assert [r["title"] for r in crossref_rows("Chinese stock market daily", 5)] == [SECOND]


@pytest.mark.parametrize("state", ["empty", "off_topic", "no_pdf"])
def test_exhaust_unusable_indexes_before_failing(session, monkeypatch, state):
    t = session.tools
    t.bridge.run_script.return_value = skill("Monthly Chinese stock returns")
    items = [] if state == "empty" else [
        {"id": "https://openalex.org/W7", "display_name": GOOD if state == "no_pdf" else "Bicycles"}]
    first = oa(monkeypatch, *items)
    last = crossref(monkeypatch, *(cr(title, i, pdf=False) for i, title in enumerate(FIGURES)), cr(SECOND, 9))
    result = t.random_paper()
    assert SECOND in result and "PDF" in result
    assert t.last_results[0]["pdf_url"] == "https://example.org/9.pdf"
    assert all(x["title"] not in FIGURES for x in t.sources)
    assert not t.has_verified_pdf()
    first.assert_called_once()
    last.assert_called_once()


def test_only_catalog_hits_are_not_reported_as_a_failed_download(session, monkeypatch):
    crossref(monkeypatch, cr(GOOD, 9, pdf=False))
    transcript = [{"action": "random_paper"}, {"action": "reply", "text": "已精读"},
                  {"action": "reply", "text": "已精读"}]
    session.client.chat.side_effect = [json.dumps(x) for x in transcript]
    out = session.send(ASK)
    assert "没有开放 PDF" in out and "未发起下载" in out
    assert "已精读" not in out and not session.tools.has_verified_pdf()


def test_chat_random_request_obtains_a_real_file_even_if_model_repeats_search(session, tmp_path):
    """Same tool sequence as the failed session, with the first PDF returning 403."""
    session.tools.bridge.run_script.return_value = skill(GOOD, SECOND)
    unavailable = HTTPError("url", 403, "forbidden", {}, None)
    session.tools._download_pdf_temp = Mock(side_effect=[unavailable, make_pdf(tmp_path / "two.pdf", SECOND)])
    events = []
    session.on_event = events.append
    transcript = [{"action": "random_paper"}, {"action": "search_papers", "query": "A股日频"},
                  {"action": "reply", "text": "还需要核对方法。"},
                  {"action": "reply", "text": "还需要核对方法。"}]
    session.client.chat.side_effect = [json.dumps(x, ensure_ascii=False) for x in transcript]
    out = session.send(ASK)
    assert session._turn_pdf_requirement_satisfied and session.tools.has_verified_pdf()
    assert "系统已阻止用摘要" not in out
    assert session.tools._paper_source(2)["pdf_verified"]
    assert not session.tools._paper_source(1)["pdf_verified"]
    assert session.tools._download_pdf_temp.call_count == 2
    assert [e["ok"] for e in events if e["type"] == "tool" and
            e["action"] == "download_paper_pdf"] == [False, True]
    assert "正文抽取" in session.client.chat.call_args_list[1].args[-1]
    assert session.tools.bridge.run_script.call_count == 1


def test_equivalent_retry_reuses_results_but_new_financial_topic_can_recover(session):
    t = session.tools
    t.bridge.run_script.side_effect = ["No results found.", skill(SECOND)]
    session._exec({"action": "random_paper"})
    session._exec({"action": "search_papers", "query": "A股 日频"})
    assert t.bridge.run_script.call_count == 1
    result = session._exec({"action": "search_papers", "query": "daily momentum in Chinese A-shares"})
    assert t.bridge.run_script.call_count == 2
    assert "momentum" in t.bridge.run_script.call_args.args[-1][0].lower()
    assert SECOND in result


@pytest.mark.parametrize("query", [
    "只列出一篇A股日频论文，不要下载",
    "随机给我一篇A股日频论文的标题和链接，不要下载",
])
def test_no_automatic_download_if_user_did_not_request_it(session, query):
    session.tools.bridge.run_script.return_value = skill(GOOD)
    session.client.chat.return_value = json.dumps({"action": "reply", "text": "候选"})
    session.client.chat.side_effect = [json.dumps(x) for x in (
        {"action": "random_paper"}, {"action": "reply", "text": "候选"},
        {"action": "reply", "text": "候选"})]
    session.send(query)
    assert not session.tools.has_verified_pdf()
