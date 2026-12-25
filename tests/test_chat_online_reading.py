"""Read public article text without confusing a web page with a local PDF."""
import json
from unittest.mock import Mock
import pytest
from certalpha import research_chat as rc

AID = "2403.11111v1"
TITLE = "Daily stock returns in the Chinese A-share market"
HTML = "https://arxiv.org/html/" + AID
ASK = "随便阅读一篇A股日频论文，解释研究方法"
BODY = TITLE + "\n1 Introduction\n" + "".join(
    f"Observation {i}. We compare returns for listed firms in Shanghai over the sample period. "
    for i in range(220)) + "\n2 Methods\nMeasure the value-weighted return after the close."
ABSTRACT = "Abstract\nThis research summary describes returns. " * 130


@pytest.fixture
def chat(tmp_path, monkeypatch):
    bridge = Mock()
    bridge.skills_prompt.return_value = ""
    bridge.run_script.return_value = (f"1. {TITLE}\n   ID: {AID} | Published: 2024-03-01\n"
                                      "   Categories: q-fin.ST\n   Abstract: We examine returns.\n")
    s = rc.ChatSession(Mock(), bridge=bridge, notes_dir=str(tmp_path), verbose=False)
    s.tools._download_pdf_temp = Mock(side_effect=AssertionError("unexpected PDF"))
    s.calls = Mock(return_value=BODY)
    monkeypatch.setattr(rc, "fetch_url_text", s.calls)
    s.events = []
    s.on_event = s.events.append
    return s


def send(s, prompt, *tools):
    reply = {"action": "reply", "text": "读到了收益率的计算方法。"}
    s.client.chat.side_effect = [json.dumps(c, ensure_ascii=False) for c in (*tools, reply, reply, reply)]
    return s.send(prompt)


SEARCH = {"action": "search_papers", "query": "daily A-share returns"}


@pytest.mark.parametrize("request_text", [ASK + "，禁止下载", "读一下 arXiv:2403.11111v1，不要下载", "阅读一篇A股日频论文，不要下载"])
def test_search_auto_reads_same_html_when_web_only(chat, request_text):
    out = send(chat, request_text, SEARCH)
    assert [c.args[0] for c in chat.calls.call_args_list] == [HTML]
    assert "读到了收益率" in out and "在线" in out
    chat.tools._download_pdf_temp.assert_not_called()
    assert chat.tools.has_readable_paper_text() and not chat.tools.has_verified_pdf()
    assert len(chat.tools.sources) == 1 and chat.tools.sources[0]["web_url"] == HTML
    ev = [e for e in chat.events if e["type"] == "sources"][-1]["items"][0]
    assert ev["web_read"] and not ev["pdf_verified"] and ev["n"] == 1
    assert "Observation 219" not in json.dumps(chat.tools.sources, ensure_ascii=False)


def test_long_abstract_does_not_unlock_answer(chat):
    chat.calls.return_value = ABSTRACT
    out = send(chat, "读这篇论文 https://arxiv.org/abs/" + AID + "，不要下载",
               {"action": "fetch_url", "url": "https://arxiv.org/abs/" + AID})
    assert "读到了收益率" not in out and "摘要" in out
    assert not chat.tools.has_readable_paper_text()
    chat.tools._download_pdf_temp.assert_not_called()


@pytest.mark.parametrize("aid", ["2403.11112v1", "2403.11111v2"])
def test_wrong_work_or_version_cannot_answer_pinned_request(chat, aid):
    out = send(chat, "读 arXiv:2403.11111v1 这篇论文的方法，禁止下载",
               {"action": "fetch_url", "url": "https://arxiv.org/html/" + aid})
    assert "读到了收益率" not in out
    assert not chat.tools.has_readable_paper_text()


def test_explicit_download_cannot_be_fulfilled_by_web(chat):
    out = send(chat, "请下载 arXiv:2403.11111v1 的 PDF 并校验", {"action": "fetch_url", "url": HTML})
    assert "读到了收益率" not in out and "PDF" in out
    assert not chat._turn_pdf_requirement_satisfied


def test_no_download_even_when_model_asks_for_pdf(chat):
    chat.calls.return_value = ABSTRACT
    send(chat, "读 arXiv:2403.11111v1，禁止下载", SEARCH, {"action": "download_paper_pdf", "source": 1})
    chat.tools._download_pdf_temp.assert_not_called()


def test_web_read_is_deduplicated_but_allows_explicit_followup(chat):
    send(chat, ASK + "，不要下载", SEARCH)
    row = chat.tools.sources[0]
    assert row["last_read"]
    assert "Observation 219" in chat._exec({"action": "read_paper_section", "source": 1,
                                          "page_number": 1, "offset": 14000})
    assert chat.calls.call_count == 1
    send(chat, "继续读来源 1", {"action": "read_paper_section", "source": 1})
    assert chat.calls.call_count == 2
    assert chat.tools.has_readable_paper_text() and len(chat.tools.sources) == 1
    chat.tools.begin_paper_turn(ASK, True)
    chat.tools._start_search("daily A-share returns", 1)
    result = chat.tools._register_skill_results(chat.tools.bridge.run_script.return_value)
    assert result.startswith("[检索无结果]") and "1 条重复" in result
    assert not chat.tools.last_results and not chat.tools.has_readable_paper_text()


def test_user_supplied_non_pdf_article(chat):
    link = "https://example.org/articles/factor-returns"
    out = send(chat, "请阅读这篇文章的原文 " + link, {"action": "fetch_url", "url": link})
    assert "读到了收益率" in out and chat.tools.has_readable_paper_text()
    assert not chat.tools.has_verified_pdf()
    chat.tools._download_pdf_temp.assert_not_called()


@pytest.mark.parametrize("prompt", [
    ASK, "阅读一篇A股日频论文，不一定要下载",
    "读一篇A股日频论文，可以下载就下载，不下载直接读原文也行",
    "下载一篇A股日频论文，下载不了就读原文",
])
def test_pdf_preferred_when_available(chat, tmp_path, prompt):
    import pymupdf
    path = tmp_path / "mock.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 60), TITLE + "\n" + "\n".join(
            f"Sample {i}: daily Shanghai stock returns measured close to close." for i in range(22)))
        # The bare fixture varies between 995 and 1000 bytes with the PDF
        # trailer ID. Keep it safely above the real 1000-byte admission check.
        doc.set_metadata({"title": TITLE, "author": "Offline paper reading fixture"})
        doc.save(path)
        assert path.stat().st_size >= 1000
    chat.tools._download_pdf_temp = Mock(return_value=str(path))
    out = send(chat, prompt, SEARCH)
    assert chat.tools.has_verified_pdf() and "读到了收益率" in out
    chat.tools._download_pdf_temp.assert_called_once_with("https://arxiv.org/pdf/" + AID)
    chat.calls.assert_not_called()


@pytest.mark.parametrize("prompt", [ASK, "读一篇A股日频论文，可以下载就下载，不下载直接读原文也行"])
def test_pdf_failure_automatically_opens_same_web_article(chat, prompt):
    calls = []
    def blocked(url):
        calls.append(url)
        raise TimeoutError()
    chat.tools._download_pdf_temp = Mock(side_effect=blocked)
    chat.calls.side_effect = lambda url, **kwargs: calls.append(url) or BODY
    out = send(chat, prompt, SEARCH)
    assert calls == ["https://arxiv.org/pdf/" + AID, HTML]
    assert "读到了收益率" in out and "在线" in out and not chat.tools.has_verified_pdf()
    assert chat.tools.has_readable_paper_text() and len(chat.tools.sources) == 1
    receipts = [e for e in chat.events if e["type"] == "tool"]
    assert [(r["action"],r["ok"]) for r in receipts[:3]] == [
        ("search_papers",True),("download_paper_pdf",False),("fetch_url",True)]
    assert "改用在线原文" in str(receipts[2]["steps"])

def test_unavailable_candidate_advances_only_after_both_paths_fail(chat):
    chat.tools.bridge.run_script.return_value += (
        "2. Daily equity returns on the Shanghai Stock Exchange\n"
        "   ID: 2403.11112v1 | Published: 2024-03-03\n"
        "   Categories: q-fin.ST\n   Abstract: Daily Shanghai stock returns.\n"
    )
    attempts = []

    def fail_pdf(url):
        attempts.append(url)
        raise TimeoutError()

    def open_web(url, **kwargs):
        attempts.append(url)
        if url == HTML:
            raise TimeoutError()
        return BODY

    chat.tools._download_pdf_temp.side_effect = fail_pdf
    chat.calls.side_effect = open_web
    out = send(chat, "阅读一篇A股日频论文，解释方法", SEARCH)
    assert "读到了收益率" in out
    assert attempts == [
        "https://arxiv.org/pdf/" + AID, HTML,
        "https://arxiv.org/pdf/2403.11112v1", "https://arxiv.org/html/2403.11112v1",
    ]
    assert "[2] 已在线读取" in out and "[1] 已在线读取" not in out


def test_pinned_paper_keeps_same_identity_after_failures(chat):
    chat.tools.bridge.run_script.return_value += (
        "2. Daily equity returns on the Shanghai Stock Exchange\n"
        "   ID: 2403.11112v1 | Published: 2024-03-03\n"
        "   Categories: q-fin.ST\n"
    )
    chat.tools._download_pdf_temp.side_effect = TimeoutError()
    chat.calls.side_effect = TimeoutError()
    out = send(chat, "读一下 arXiv:2403.11111v1", SEARCH)
    assert "读到了收益率" not in out
    chat.tools._download_pdf_temp.assert_called_once_with("https://arxiv.org/pdf/" + AID)
    chat.calls.assert_called_once_with(HTML, timeout=10)


def test_local_pdf_is_reopened_without_downloading(chat, tmp_path):
    import pymupdf
    path = tmp_path / "original.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((35, 50), TITLE + "\n" + "\n".join(
            f"Sample {i}: daily Shanghai stock returns measured close to close." for i in range(23)))
        # The bare fixture varies between 995 and 1000 bytes with the PDF
        # trailer ID. Keep it safely above the real 1000-byte admission check.
        doc.set_metadata({"title": TITLE, "author": "Offline paper reading fixture"})
        doc.save(path)
        assert path.stat().st_size >= 1000
    chat.tools._download_pdf_temp = Mock(return_value=str(path))
    send(chat, ASK, SEARCH)
    out = send(chat, "从本地重读来源 1，明确不要下载", {"action": "read_paper_section", "source": 1})
    assert "读到了收益率" in out and chat.tools.has_verified_pdf()
    chat.tools._download_pdf_temp.assert_called_once()
    chat.calls.assert_not_called()
