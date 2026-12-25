"""Replay paper search, selection and retrieval without external APIs or a paid model."""
import hashlib
import json
from unittest.mock import Mock
from urllib.error import HTTPError

import pymupdf
import pytest

from certalpha.chat_research_state import is_followup
from certalpha.paper_selection import paper_intent, request_for, same_work
from certalpha.research_chat import ChatSession, _Tools

VOL = ("2001.02404", "Nonparametric Pricing and Hedging of Volatility Swaps")
CN = ("2305.04838", "An Empirical Study of Stock Momentum in Chinese A-shares")
ETH = ("2611.27989", "Ethereum as a Relative Asset-Pricing Problem Across Numeraires")
FUND = ("2401.12001", "Fundamental Analysis of Financial Statements and Stock Returns")
FUND2 = ("2402.12002", "Accounting Fundamentals and Equity Returns")


def results(*papers):
    return "Found results\n\n" + "\n\n".join(
        f"{i}. {title}\n   ID: {aid} | Published: 2024-01-01 | Updated: 2024-02-01\n"
        f"   Authors: A. Author\n   Categories: q-fin.PM\n"
        f"   Abstract: We study {title}.\n   Links: https://arxiv.org/abs/{aid}"
        for i, (aid, title) in enumerate(papers, 1))


@pytest.fixture
def tools(tmp_path, monkeypatch):
    # Never fall through to a real provider.
    monkeypatch.setattr("certalpha.research_chat._urlreq.urlopen",
                        lambda *a, **kw: pytest.fail("unexpected network"))
    monkeypatch.setattr("certalpha.free_sources.fetch", Mock(side_effect=TimeoutError))
    t = _Tools(bridge=Mock(), notes_dir=str(tmp_path))
    t._openalex_search = Mock(side_effect=LookupError("empty"))
    return t


def test_second_search_exposes_ledger_number_and_blocks_stale_choice(tools):
    tools.bridge.run_script.side_effect = [results(VOL), results(CN), "No results found."]
    tools.search_papers("volatility swaps")
    out = tools.search_papers("stock momentum China")
    assert "[来源 2]" in out and "1. " + CN[1] not in out
    assert tools._paper_source(2)["id"] == CN[0]
    assert tools._paper_source("")["id"] == CN[0]
    with pytest.raises(ValueError):
        tools._paper_source(1)
    assert tools.search_papers("dividends").startswith("[检索无结果]")
    assert not tools.last_results
    for stale in ("", 1, 2, CN[0]):
        with pytest.raises(ValueError):
            tools._paper_source(stale)


def test_filters_before_limit_and_deduplicates_versions(tools):
    tools.bridge.run_script.return_value = results(
        ETH, VOL, (CN[0] + "v2", CN[1]), (CN[0] + "v1", CN[1]))
    out = tools.search_papers("A股动量因子", 2)
    assert CN[1] in out and VOL[1] not in out and ETH[1] not in out
    assert len(tools.last_results) == len(tools.sources) == 1
    assert tools._paper_source("https://arxiv.org/abs/" + CN[0])["n"] == 1
    assert tools.sources[0]["excerpt"].endswith(".")
    assert "Links:" not in tools.sources[0]["excerpt"]


def test_user_request_wins_over_wrong_model_query_and_random_category(tmp_path):
    bridge = Mock()
    bridge.skills_prompt.return_value = ""
    bridge.run_script.return_value = results(ETH, VOL, FUND)
    client = Mock()
    client.chat.side_effect = [
        json.dumps({"action": "random_paper", "topic": "asset pricing"}),
        json.dumps({"action": "reply", "text": "done"}),
        json.dumps({"action": "reply", "text": "done"})]
    chat = ChatSession(client, bridge=bridge, notes_dir=str(tmp_path), verbose=False)
    chat.history = [{"role": "user", "content": "找一篇波动率论文，给出经济假设"}]
    chat.send("从arivx获取一篇关于基本面论文，然后给出经济假设，提出因子表达式")
    assert [s["id"] for s in chat.tools.sources] == [FUND[0]]
    assert "fundamental" in bridge.run_script.call_args.args[2][0].casefold()


@pytest.mark.parametrize("text", [
    "从arivx获取一篇关于基本面论文，然后给出经济假设，提出因子表达式",
    "再来一篇", "换一篇", "帮我找一篇关于A股的论文", "再获取另一篇文献"])
def test_explicit_acquisition_is_not_an_old_paper_followup(text):
    assert not is_followup(text, [{"role": "user", "content": "上一篇论文提出的因子表达式"}])


def test_repeated_request_skips_prior_download_but_allows_explicit_reread(tools):
    tools._register_source(VOL[0], "https://arxiv.org/abs/" + VOL[0], VOL[1],
                           source_type="paper")
    tools.sources[0].update(pdf_sha256="a" * 64, paper_id="pdf:" + "a" * 64,
                            pdf_verified=True, pdf_text_chars=1350)
    tools.bridge.run_script.return_value = results(
        (VOL[0] + "v2", VOL[1]), ("2408.12345", "Stock Volatility and Market Returns"))
    out = tools.random_paper("volatility")
    assert VOL[1] not in out and "2408.12345" in out
    with pytest.raises(ValueError):
        tools._paper_source(VOL[0])


def test_failed_request_does_not_download_any_other_paper(tools):
    for aid, title in (FUND, FUND2):
        tools._register_source("openalex:" + aid, "https://example.org/" + aid, title,
                               source_type="paper", pdf_url="https://example.org/" + aid + ".pdf")
    tools._download_pdf_temp = Mock(side_effect=HTTPError("url", 403, "", {}, None))
    with pytest.raises(RuntimeError, match="403"):
        tools.download_paper_pdf(1)
    tools._download_pdf_temp.assert_called_once_with("https://example.org/" + FUND[0] + ".pdf")
    assert not tools.has_verified_pdf()


def make_pdf(path, title, marker=""):
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((35, 55), title + "\n" + marker + "\n" +
                     "Stock prices, factor estimates and sample results.\n" * 16, fontsize=10)
    pdf.set_metadata({"title": title})
    pdf.save(path)
    pdf.close()
    return str(path)


def test_shared_original_is_not_a_new_work_and_reread_never_redownloads(tmp_path, monkeypatch):
    monkeypatch.setattr("certalpha.research_chat._urlreq.urlopen",
                        lambda *a, **kw: pytest.fail("unexpected network"))
    shared = tmp_path / "shared"

    def session(name):
        t = _Tools(bridge=Mock(), notes_dir=str(shared))
        t.notes_dir = tmp_path / name
        t.workflow_isolated = True
        t.enqueue_ingestion_note = Mock()
        t.bridge.run_script.return_value = results(FUND, FUND2)
        return t

    first = session("one")
    first.search_papers("fundamental analysis")
    first._download_pdf_temp = Mock(side_effect=lambda url: make_pdf(tmp_path / "a.pdf", FUND[1]))
    assert "verified_local" in first.download_paper_pdf(1)
    digest = first.sources[0]["pdf_sha256"]
    first.enqueue_ingestion_note.assert_called_once()
    first._download_pdf_temp = Mock(side_effect=AssertionError("network"))
    assert "verified_local" in first.download_paper_pdf(1)
    first._download_pdf_temp.assert_not_called()
    first.enqueue_ingestion_note.assert_called_once()

    second = session("two")
    out = second.random_paper("基本面")
    assert FUND[1] not in out and FUND2[1] in out
    second._download_pdf_temp = Mock(side_effect=AssertionError("network"))
    out = second.search_papers("arXiv:" + FUND[0])
    assert FUND[1] in out and FUND2[1] not in out
    assert "verified_local" in second.download_paper_pdf(FUND[0])
    second._download_pdf_temp.assert_not_called()
    second.enqueue_ingestion_note.assert_not_called()
    row = second._paper_source(FUND[0])
    assert row["pdf_sha256"] == digest and row["pdf_verified"]
    assert hashlib.sha256((second.notes_dir / "rag_pdfs" / row["pdf_name"]).read_bytes()).hexdigest() == digest


def test_unrelated_pdf_is_not_admitted(tools, tmp_path):
    tools.bridge.run_script.return_value = results(FUND)
    tools.search_papers("fundamental analysis")
    tools._download_pdf_temp = Mock(side_effect=lambda url: make_pdf(
        tmp_path / "wrong.pdf", ETH[1], "arXiv:2611.27989v1 [q-fin.PM]"))
    with pytest.raises((RuntimeError, ValueError), match="不符|不一致"):
        tools.download_paper_pdf(1)
    assert not tools.has_verified_pdf()
    assert not list(tmp_path.glob("papermine_*.md"))


@pytest.mark.parametrize("text", [
    "基于刚才获取的论文继续分析", "请解释你找到的这篇论文", "不要重新搜索论文，继续读这篇",
    "接着读后面的章节", "继续刚才那篇论文的因子推导"])
def test_do_not_refresh_followups(text):
    assert is_followup(text, [{"role": "user", "content": "给我一篇波动率论文"}])


def test_another_inherits_user_topic_not_assistant_guess():
    previous = [{"role": "user", "content": "从arXiv获取一篇关于基本面的论文，然后给出假设"},
                {"role": "assistant", "content": "我选择以太坊论文"}]
    request = request_for(paper_intent("再换一篇", previous), "asset pricing")
    assert request.arxiv_only and "fundamental analysis" in request.required
    assert not request.accepts(dict(id=ETH[0], title=ETH[1]))
    assert request.accepts(dict(id=FUND[0], title=FUND[1]))
    assert not request.accepts(dict(id="openalex:W5", title=FUND[1]))


def test_another_with_exclusion_or_market_change_preserves_user_topic():
    history = [{"role": "user", "content": "帮我从arxiv找一篇A股动量论文，然后给出假设"}]
    more = "换一篇，不要加密货币"
    spec = request_for(paper_intent(more, history), "bitcoin")
    assert spec.arxiv_only and spec.another
    assert spec.accepts(dict(id=CN[0], title=CN[1]))
    assert not spec.accepts(dict(id=ETH[0], title="Momentum in US Stocks"))
    assert not spec.accepts(dict(id=ETH[0], title="Chinese A-shares and Bitcoin Momentum"))
    assert not spec.accepts(dict(id=FUND[0], title=FUND[1]))
    history += [{"role": "user", "content": more}, {"role": "user", "content": "给出 LSTM 表达式"}]
    us = request_for(paper_intent("再来一篇，这次看美股", history), "asset pricing")
    assert us.required == {"US stocks", "momentum"} and "cryptocurrency" in us.excluded
    assert us.accepts(dict(id="2009.12345", title="Momentum in US Stocks"))
    assert not us.accepts(dict(id=CN[0], title=CN[1]))


def test_another_carries_freeform_subject_and_respects_explicit_replacement():
    previous = [{"role": "user", "content": "请从arXiv找一篇关于波动率的论文"}]
    new_topic = "换一篇关于利率期限结构的"
    for message, history in ((new_topic, previous), ("再换一篇", previous + [
            {"role": "user", "content": new_topic},
            {"role": "assistant", "content": "我推荐以太坊论文"}])):
        spec = request_for(paper_intent(message, history), "bitcoin")
        assert spec.accepts(dict(id="2201.11111", title="我国利率期限结构的变化"))
        assert not spec.accepts(dict(id=VOL[0], title=VOL[1]))
        assert not spec.accepts(dict(id=ETH[0], title=ETH[1]))


@pytest.mark.parametrize("old", [
    "请从arXiv下载《" + FUND[1] + "》",
    "阅读 arXiv:" + FUND[0] + "v1 的基本面论文",
    "请找题为“" + FUND[1] + "”的论文",
    "获取 DOI:10.1000/abc 这篇基本面论文",
])
def test_another_after_pinned_read_does_not_repin_that_work(tools, old):
    tools._register_source(FUND[0], "https://arxiv.org/abs/" + FUND[0], FUND[1],
                           source_type="paper")
    tools.sources[0].update(pdf_sha256="a" * 64, pdf_verified=True)
    tools.bridge.run_script.return_value = results(FUND, FUND2, ETH)
    tools.begin_paper_turn(paper_intent("再换一篇", [{"role": "user", "content": old}]), True)
    tools.random_paper("bitcoin")
    assert not tools._paper_query.pinned
    assert [s["id"] for s in tools.last_results] == [FUND2[0]]


def test_another_does_not_inherit_superseded_year_or_followup_details():
    history = [{"role": "user", "content": "从 arXiv 获取一篇2021年的波动率论文"},
               {"role": "user", "content": "继续读这篇论文里关于LSTM的段落"}]
    spec = request_for(paper_intent("换一篇2024年的", history), "bitcoin")
    assert spec.required == {"volatility"} and spec.arxiv_only
    assert spec.start == spec.end == 2024
    assert spec.accepts(dict(id=VOL[0], title=VOL[1], published="2024-01-01"))
    assert not spec.accepts(dict(id=VOL[0], title=VOL[1], published="2021-01-01"))


def test_random_with_no_tool_topic_uses_users_literal_instead_of_random_category(tools):
    tools.begin_paper_turn("找一篇关于金融科技监管的论文", True)
    tools.bridge.run_script.return_value = results(ETH, ("2402.11111", "金融科技监管的跨市场研究"))
    tools.random_paper()
    assert tools.bridge.run_script.call_args.args[2][0] == "金融科技监管"
    assert [s["id"] for s in tools.last_results] == ["2402.11111"]


@pytest.mark.parametrize("text", ["请读来源 1", "请继续读 arXiv:" + FUND[0],
                                  "继续读《" + FUND[1] + "》", "继续读 DOI:10.1000/abc"])
def test_explicit_followup_does_not_allow_another_registered_work(tools, text):
    assert is_followup(text, [{"role": "user", "content": "先找波动率论文"}])
    for aid, title in (FUND, VOL):
        tools._register_source(aid, "https://arxiv.org/abs/" + aid, title, source_type="paper")
    tools.sources[0].update(doi="10.1000/ABC", last_read=False)
    tools.sources[1].update(last_read=True)
    tools.begin_paper_turn(text, False, followup=True)
    assert tools._paper_source(1)["id"] == FUND[0]
    with pytest.raises(ValueError):
        tools._paper_source(2)
    tools.begin_paper_turn("对比来源 1 和来源 2", False, followup=True)
    assert len(tools.active_sources()) == 2


@pytest.mark.parametrize("text", ["下载《" + FUND[1] + "》", "请获取 DOI:10.1000/abc",
                                  "继续读来源 9", "继续读 arXiv:" + FUND[0]])
def test_direct_pin_without_paper_keyword_does_not_bypass_pdf_check(tmp_path, text):
    client, bridge = Mock(), Mock()
    bridge.skills_prompt.return_value = ""
    client.chat.return_value = json.dumps({"action": "reply", "text": "已读到指定原文"})
    chat = ChatSession(client, bridge=bridge, notes_dir=str(tmp_path), verbose=False)
    chat.history = [{"role": "user", "content": "先看波动率论文"}]
    chat.tools._register_source(VOL[0], "https://arxiv.org/abs/" + VOL[0], VOL[1],
                                source_type="paper")
    out = chat.send(text)
    assert "已读到指定原文" not in out
    assert chat._turn_requires_pdf and not chat._turn_pdf_requirement_satisfied
    assert not chat.tools.active_sources()
    bridge.run_script.assert_not_called()


@pytest.mark.parametrize("intent,query,wrong,correct", [
    ("从arxiv获取一篇基本面论文", "factor",
     "The Fundamental Theorem of Asset Pricing", FUND[1]),
    ("给我一篇关于A股动量的论文", "momentum",
     "Stock Momentum on the New York Stock Exchange", CN[1]),
    ("找低波动率因子的论文", "volatility",
     VOL[1], "The Low-Volatility Anomaly in Equity Returns"),
    ("找一篇关于量价的论文，非加密货币", "crypto",
     "Price and Volume in the Bitcoin Market", "Price and Volume Effects in Equity Markets"),
    ("从arXiv搜一下流动性，不要加密资产", "bitcoin",
     "Liquidity of the Bitcoin Market", "Liquidity of Stock Markets"),
    ("找一篇关于高频交易的论文", "stock returns",
     "Daily Stock Returns", "High Frequency Trading in US Equity Markets"),
    ("帮我找一篇关于并购重组的论文", "asset pricing",
     ETH[1], "Mergers and Acquisitions in Listed Companies"),
    ("找一篇关于金融科技监管的论文", "asset pricing",
     ETH[1], "金融科技监管与银行创新"),
    ("帮我获取一篇关于HMM-LSTM的论文", "LSTM",
     "An LSTM for Stock Price Forecasts", "HMM-LSTM Forecasting for Financial Markets"),
])
def test_original_constraints_survive_query_drift(intent, query, wrong, correct):
    request = request_for(intent, query)
    assert not request.accepts(dict(id="2301.10000", title=wrong))
    assert request.accepts(dict(id="2301.10001", title=correct))


def test_pinned_id_title_date_and_negative_terms():
    dated = request_for("找一篇2023至2024年的波动率论文，排除加密货币", "volatility")
    for published in ("2020", "", "2025"):
        assert not dated.accepts(dict(id=VOL[0], title=VOL[1], published=published))
    assert dated.accepts(dict(id=VOL[0], title=VOL[1], published="2023-01-01"))
    assert not dated.accepts(dict(id=VOL[0], title=VOL[1], excerpt="Bitcoin returns", published="2024"))
    pin = request_for("请下载 https://arxiv.org/pdf/2001.02404v2.pdf", "fundamental")
    assert pin.accepts(dict(id=VOL[0] + "v2", title=VOL[1]))
    assert not pin.accepts(dict(id=VOL[0] + "v3", title=VOL[1]))
    named = request_for("请找《" + FUND[1] + "》", "anything")
    assert named.accepts(dict(id=FUND[0], title=FUND[1]))
    assert not named.accepts(dict(id=FUND2[0], title=FUND2[1]))


def test_aliases_dedupe_but_do_not_merge_conflicting_stable_ids():
    assert same_work({"id": "crossref:10.1000/ABC"}, {"id": "openalex:W1", "doi": "https://doi.org/10.1000/abc"})
    assert same_work({"id": "openalex:W1", "pdf_url": "https://arxiv.org/pdf/2301.10001v3.pdf"},
                     {"id": "arxiv:2301.10001"})
    assert same_work({"id": "openalex:W2", "title": FUND[1].upper()}, {"id": FUND[0], "title": FUND[1]})
    assert not same_work(dict(id="crossref:10.1000/abc", title=FUND[1]),
                         dict(id="crossref:10.1000/xyz", title=FUND[1]))
    assert not same_work(dict(id=FUND[0], title=FUND[1]), dict(id=FUND2[0], title=FUND[1]))


def test_no_out_of_scope_index_when_arxiv_requested(tools):
    tools.bridge.run_script.side_effect = TimeoutError()
    tools.begin_paper_turn("从arivx获取一篇关于基本面论文", True)
    with pytest.raises(RuntimeError, match="arXiv"):
        tools.random_paper("stock returns")
    tools._openalex_search.assert_not_called()
    assert not tools.last_results and not tools.sources


def test_new_paper_request_no_stale_source_in_replies_or_reads(tools):
    tools.bridge.run_script.side_effect = [results(FUND), results(ETH)]
    tools.search_papers("基本面")
    tools.begin_paper_turn("请从arxiv找一篇关于波动率的新论文", True)
    assert tools.search_papers("asset pricing").startswith("[检索无结果]")
    assert not tools.last_results and not tools.active_sources()
    assert len(tools.sources) == 1
    with pytest.raises(ValueError):
        tools.download_paper_pdf(1)
    assert "失败" in tools.locate_paper_quotes(1, "anything")
    tools.begin_paper_turn("重新读之前的第一篇论文", False)
    assert tools._paper_source(1)["id"] == FUND[0]


def test_equivalent_model_retries_dont_repeat_the_same_search(tmp_path):
    bridge = Mock()
    bridge.skills_prompt.return_value = ""
    bridge.run_script.return_value = results(FUND, FUND2)
    client = Mock()
    client.chat.side_effect = [json.dumps(x) for x in (
        {"action": "search_papers", "query": "fundamental analysis"},
        {"action": "random_paper", "topic": "基本面"},
        {"action": "search_papers", "query": "Stock fundamentals", "max": 5},
        {"action": "reply", "text": "未下载"},
        {"action": "reply", "text": "未下载"})]
    chat = ChatSession(client, bridge=bridge, notes_dir=str(tmp_path), verbose=False)
    reply = chat.send("从arxiv获取一篇基本面论文")
    # 论文门禁连续拒绝后走诚实收尾：可以只报“未下载/未核验”，但不得声称已验证。
    assert ("尚未" in reply) or ("未下载" in reply)
    assert "已验证" not in reply
    bridge.run_script.assert_called_once()


def test_cannot_use_old_pdf_to_pass_gate_or_publish_a_draft(tmp_path):
    from certalpha.chat_workflow import ChatWorkflow
    flow = ChatWorkflow(tmp_path / "chat_workflows", "s", strategies_dir=tmp_path / "drafts")
    bridge = Mock()
    bridge.skills_prompt.return_value = ""
    bridge.run_script.return_value = results(ETH)
    client = Mock()
    client.chat.side_effect = [json.dumps(x) for x in (
        {"action": "search_papers", "query": "asset pricing"},
        {"action": "download_paper_pdf", "source": 1},
        {"action": "reply", "text": "论文已验证"},
        {"action": "reply", "text": "论文已验证"})]
    chat = ChatSession(client, bridge=bridge, notes_dir=str(tmp_path / "shared"), workflow=flow, verbose=False)
    t = chat.tools
    t._register_source(ETH[0], "https://arxiv.org/abs/" + ETH[0], ETH[1], source_type="paper")
    t._download_pdf_temp = Mock(side_effect=lambda url: make_pdf(tmp_path / "old.pdf", ETH[1]))
    assert "verified_local" in t.download_paper_pdf(1)
    reply = chat.send("请帮我从arXiv获取一篇关于基本面的论文")
    assert "不符" in reply and "论文已验证" not in reply
    assert not chat._turn_pdf_requirement_satisfied
    assert not list((tmp_path / "shared").glob("reading_notes_chat_draft_*.md"))
    assert len(t.sources) == 1 and not t.active_sources()


def test_paper_selection_survives_workspace_restart_and_short_followups(tmp_path, monkeypatch):
    """Exercise the workspace runner, serialized sources, fresh topic, and a follow-up."""
    from scripts import workspace_server as ws
    from certalpha.hermes_bridge import HermesBridge

    monkeypatch.setattr(ws, "WORKDIR", tmp_path / "ws")
    monkeypatch.setattr(ws, "CHAT_SESSIONS_FILE", tmp_path / "ws" / "history.json")
    monkeypatch.setattr(ws, "_notes_dir", lambda: tmp_path / "shared")
    monkeypatch.setattr(ws, "_start_ingestion_note", Mock())
    bridge = Mock()
    bridge.skills_prompt.return_value = ""
    bridge.run_script.return_value = results(FUND, FUND2, ETH)
    monkeypatch.setattr(HermesBridge, "load", lambda self: bridge)
    downloads = []

    def download(self, url):
        downloads.append(url)
        paper = FUND if url.endswith(FUND[0]) else FUND2
        return make_pdf(tmp_path / "new.pdf", paper[1])

    monkeypatch.setattr(_Tools, "_download_pdf_temp", download)
    client = Mock(current_model="test")
    monkeypatch.setattr(ws, "task_client", lambda *a, **kw: client)
    first = ws.ChatManager()
    first._session("papers")

    def turn(message, *commands):
        # New manager on every invocation, same on-disk history and workflow.
        manager = ws.ChatManager()
        session = manager.sessions["papers"]
        session["messages"].append({"role": "user", "text": message})
        client.chat.side_effect = [json.dumps(cmd) for cmd in (*commands, {"action": "reply", "text": "已读原文"})]
        manager._run_turn(session, message, {"models": ["test-model"]})
        assert session["status"] == "done", session["messages"][-1]["text"][:150]
        assert session["messages"][-1]["text"] == "已读原文"
        return session["chat_session"].tools

    t = turn("从arXiv获取一篇基本面论文", {"action": "random_paper", "topic": "asset pricing"},
             {"action": "download_paper_pdf", "source": 1})
    assert t.sources[0]["pdf_verified"] and len(downloads) == 1
    t = turn("再来一篇", {"action": "random_paper", "topic": "bitcoin"},
             {"action": "download_paper_pdf", "source": 1},  # stale
             {"action": "download_paper_pdf", "source": 2})
    assert [s["id"] for s in t.active_sources()] == [FUND2[0]]
    assert [s["id"] for s in t.sources] == [FUND[0], FUND2[0]]
    t = turn("继续读刚才这篇论文", {"action": "read_paper_section", "source": 2})
    assert [s["id"] for s in t.active_sources()] == [FUND2[0]]
    assert t.sources[1]["pdf_verified"] and len(downloads) == 2
    t = turn("继续读来源 1", {"action": "read_paper_section", "source": 2},
             {"action": "read_paper_section", "source": 1})
    assert [s["id"] for s in t.active_sources()] == [FUND[0]]
    t = turn("继续读这篇", {"action": "read_paper_section", "source": 1})
    assert [s["id"] for s in t.active_sources()] == [FUND[0]]
    assert len(downloads) == 2
    assert ws._start_ingestion_note.call_count == 2 and bridge.run_script.call_count == 2


def test_cached_query_restores_its_own_number_bindings(tmp_path):
    bridge = Mock()
    bridge.run_script.side_effect = [results(VOL), results(FUND)]
    chat = ChatSession(None, bridge=bridge, notes_dir=str(tmp_path), verbose=False)
    a = {"action": "search_papers", "query": "volatility swaps"}
    b = {"action": "search_papers", "query": "fundamentals"}
    chat._exec(a)
    chat._exec(b)
    assert chat.tools._paper_source("")["id"] == FUND[0]
    assert VOL[1] in chat._exec(a)
    assert chat.tools._paper_source("")["id"] == VOL[0]
    assert bridge.run_script.call_count == 2


def test_long_common_title_prefix_cannot_reuse_another_pdf(tools, tmp_path):
    prefix = "Financial Statements for Fundamental Analysis of Publicly Listed Companies in "
    for index, market in enumerate(("China", "Canada"), 1):
        title = prefix + market
        tools._register_source("openalex:W" + str(index), f"https://example.org/{index}", title,
                               source_type="paper", pdf_url=f"https://example.org/{index}.pdf")
        tools._download_pdf_temp = lambda url: make_pdf(tmp_path / "tmp.pdf", title)
        assert "verified_local" in tools.download_paper_pdf(index)
    a, b = tools.sources
    assert a["pdf_sha256"] != b["pdf_sha256"] and a["pdf_name"] != b["pdf_name"]


def test_another_also_skips_a_previously_offered_work_without_pdf(tools):
    tools.bridge.run_script.return_value = results(FUND, FUND2)
    tools.search_papers("fundamentals", 1)
    assert tools.last_results[0]["id"] == FUND[0]
    tools.begin_paper_turn("再换一篇基本面论文", True)
    tools.search_papers("fundamentals", 3)
    assert [s["id"] for s in tools.last_results] == [FUND2[0]]


def test_openalex_filters_full_pool_before_preferring_pdf(monkeypatch, tmp_path):
    from certalpha import research_chat
    bridge = Mock()
    bridge.run_script.side_effect = HTTPError("url", 429, "", {}, None)
    t = _Tools(bridge=bridge, notes_dir=str(tmp_path))
    payload = {"results": [
        {"id": "https://openalex.org/W1", "display_name": ETH[1],
         "best_oa_location": {"pdf_url": "https://arxiv.org/pdf/" + ETH[0]}},
        {"id": "https://openalex.org/W2", "display_name": FUND[1], "doi": "https://doi.org/10.1000/abc",
         "best_oa_location": {"pdf_url": "https://example.org/paper.pdf"}},
        {"id": "https://openalex.org/W3", "display_name": FUND2[1], "doi": "https://doi.org/10.1000/ABC"},
    ]}
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.read.return_value = json.dumps(payload).encode()
    monkeypatch.setattr(research_chat._urlreq, "urlopen", Mock(return_value=response))
    assert FUND[1] in t.search_papers("基本面因子", 1)
    assert [s["id"] for s in t.sources] == ["openalex:W2"]
    t.search_papers("基本面因子", 3)
    assert [s["id"] for s in t.last_results] == ["openalex:W2"]
    assert t._paper_source("doi:10.1000/abc")["n"] == 1


def test_locked_reread_checks_hash_again_and_does_not_overwrite(tools, tmp_path):
    tools.bridge.run_script.return_value = results(FUND)
    tools.search_papers("基本面")
    tools._download_pdf_temp = Mock(side_effect=lambda url: make_pdf(tmp_path / "f.pdf", FUND[1]))
    assert "verified_local" in tools.download_paper_pdf(1)
    path = tmp_path / "rag_pdfs" / tools.sources[0]["pdf_name"]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="复核"):
        tools.download_paper_pdf(1)
    assert not tools.has_verified_pdf() and path.read_bytes() == b"changed"
    assert tools._download_pdf_temp.call_count == 1


def test_direct_atom_filter_and_arxiv_version_pin(monkeypatch, tmp_path):
    from certalpha import research_chat
    bridge = Mock()
    bridge.run_script.side_effect = FileNotFoundError()
    t = _Tools(bridge=bridge, notes_dir=str(tmp_path))
    atom = '<feed xmlns="http://www.w3.org/2005/Atom">' + "".join(
        f'<entry><title>{title}</title><id>http://arxiv.org/abs/{aid}</id></entry>'
        for aid,title in (ETH, (VOL[0]+"v1", VOL[1]), (VOL[0]+"v2", VOL[1]))) + '</feed>'
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.read.return_value = atom.encode()
    call = Mock(return_value=response)
    monkeypatch.setattr(research_chat._urlreq, "urlopen", call)
    t.begin_paper_turn("请找 arXiv:2001.02404v2", True)
    out = t.search_papers("anything", 1)
    assert "id_list=2001.02404v2" in call.call_args.args[0].full_url
    assert VOL[1] in out and ETH[1] not in out
    assert t._paper_source(1)["pdf_url"] == "https://arxiv.org/pdf/2001.02404v2"
