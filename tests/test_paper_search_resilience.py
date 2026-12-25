"""Offline regressions for chat search when paper providers fail."""
import json
from unittest.mock import Mock
from urllib.error import HTTPError, URLError

import pytest

from certalpha.research_chat import ChatSession


@pytest.fixture
def session(tmp_path, monkeypatch):
    bridge = Mock()
    bridge.run_script.side_effect = RuntimeError(
        '技能脚本退出码 1: req,\n File "C:\\Users\\private\\request.py", line 1347\n'
        'urllib.error.URLError: <urlopen error [WinError 10054] reset>')
    s = ChatSession(None, bridge=bridge, notes_dir=str(tmp_path), verbose=False)
    s.tools._arxiv_direct = Mock(side_effect=URLError("reset"))
    s.tools._openalex_search = Mock(side_effect=HTTPError("url", 429, "limited", {}, None))
    monkeypatch.setattr("certalpha.free_sources.fetch", Mock(side_effect=TimeoutError()))
    return s


def test_outage_preview_and_cooldown(session):
    events = []
    session.on_event = events.append
    out = session._exec_once({"action": "search_papers", "query": "momentum"})
    assert not events[-1]["ok"] and not session.tools.sources
    assert "private" not in out and "request.py" not in out
    for diagnosis in ("10054", "OpenAlex", "429", "Crossref", "超时"):
        assert diagnosis in events[-1]["preview"]
    session.tools._arxiv_direct.assert_not_called()
    session._exec_once({"action": "search_papers", "query": "volatility"})
    session.tools._openalex_search.assert_called_once()


def test_crossref_after_network_error(session, monkeypatch):
    rows = [{"title": ["Invalid"], "DOI": "broken"},
            {"title": ["Stock Momentum"], "DOI": "10.1234/test",
             "abstract": "<jats:p>Stock momentum.</jats:p>",
             "link": [{"content-type": "application/pdf", "URL": "https://example.org/file.pdf"}]}]
    monkeypatch.setattr("certalpha.free_sources.fetch",
                        lambda *a, **k: json.dumps({"message": {"items": rows}}).encode())
    t = session.tools
    out = t.search_papers("momentum", 1)
    assert "Crossref" in out and "Stock Momentum" in out and "jats" not in out
    assert len(t.sources) == 1 and not t.sources[0]["pdf_verified"]
    assert t._paper_source(1)["url"] == "https://doi.org/10.1234/test"
    assert t.last_results[0]["pdf_url"] == "https://example.org/file.pdf"
    t._download_pdf_temp = Mock(side_effect=ValueError("bad pdf"))
    with pytest.raises(RuntimeError):
        t.download_paper_pdf(1)
    t._download_pdf_temp.assert_called_once_with("https://example.org/file.pdf")


def test_offline_only_visible_matching_paper(session, tmp_path):
    for i in range(3):
        (tmp_path / f"papermine_{i}.md").write_text(
            f"# 自动摄入: Factor Momentum {i}\n\n- **来源**: arxiv — https://arxiv.org/abs/2009.0482{i}\n",
            encoding="utf-8")
    (tmp_path / "rag_library_state.json").write_text(json.dumps({
        "schema": "literature-library/v1", "originals": {},
        "trash": [{"active": True, "scope": "article", "hidden_docs": ["papermine_0.md"]}]}))
    (tmp_path / "kb_corpus.json").write_text(json.dumps({"usage": {
        "schema": "rag-usage/v1", "documents": {"papermine_0.md": "model_excerpt",
                                              "papermine_1.md": "model_excerpt"}}}))
    t = session.tools
    assert "本地" in t.search_papers("动量因子")
    assert [s["id"] for s in t.sources] == ["2009.04821"]
    assert not t.sources[0]["pdf_verified"]
    with pytest.raises(RuntimeError):
        t.search_papers("unrelated topic")
    assert len(t.sources) == 1


def test_script_failure_or_unparseable_output_uses_direct(session):
    t = session.tools
    t._arxiv_direct = Mock(return_value="direct paper")
    t.bridge.run_script.side_effect = [FileNotFoundError(), "<html>gateway error</html>"]
    assert t.search_papers("first") == "direct paper"
    assert t.search_papers("second") == "direct paper"
    assert not t.sources


def test_offline_rejects_generic_title_matches(session, tmp_path):
    for i, title in enumerate(["Momentum method for signal processing",
                               "Stock returns in the cross-section"]):
        (tmp_path / f"papermine_{i}.md").write_text(
            f"# 自动摄入: {title}\n\n- **来源**: arxiv — https://arxiv.org/abs/2009.0482{i}\n",
            encoding="utf-8")
    for query in ("动量因子", "volatility anomaly stock returns cross-section"):
        with pytest.raises(RuntimeError, match="本地论文库: 无匹配"):
            session.tools.search_papers(query)
    assert not session.tools.sources


def test_random_paper_respects_arxiv_cooldown(session):
    t = session.tools
    t._mark_arxiv_failure(HTTPError("url", 429, "limited", {}, None))
    t._openalex_search = Mock(return_value="other provider")
    assert t.random_paper() == "other provider"
    t.bridge.run_script.assert_not_called()
