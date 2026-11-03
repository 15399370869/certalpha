"""论文检索 429 降级链的确定性回归测试（不访问网络）。"""
from __future__ import annotations

import io
import json
from urllib.error import HTTPError

from certalpha import research_chat
from certalpha.research_chat import _Tools


class _RateLimitedBridge:
    def __init__(self):
        self.calls = 0

    def run_script(self, *_args, **_kwargs):
        self.calls += 1
        raise HTTPError("https://export.arxiv.org/api/query", 429,
                        "Too Many Requests", {}, io.BytesIO())


class _Response:
    def __init__(self, payload: dict):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, *_args):
        return self.payload


def _openalex_payload() -> dict:
    return {
        "results": [{
            "id": "https://openalex.org/W123",
            "display_name": "Momentum and Expected Returns",
            "doi": "https://doi.org/10.0000/example",
            "abstract_inverted_index": {
                "Momentum": [0], "predicts": [1], "returns": [2]
            },
            "primary_location": {
                "landing_page_url": "https://example.org/paper",
                "pdf_url": None,
            },
            "best_oa_location": {
                "pdf_url": "https://example.org/paper.pdf",
            },
            "locations": [],
        }]
    }


def test_arxiv_429_skips_same_provider_retry_and_uses_openalex(monkeypatch, tmp_path):
    bridge = _RateLimitedBridge()
    tools = _Tools(bridge=bridge, notes_dir=str(tmp_path))
    direct_calls = []
    monkeypatch.setattr(tools, "_arxiv_direct",
                        lambda *_args: direct_calls.append(True) or "unexpected")
    openalex_calls = []

    def fake_urlopen(req, timeout=0):
        openalex_calls.append((req.full_url, timeout))
        return _Response(_openalex_payload())

    monkeypatch.setattr(research_chat._urlreq, "urlopen", fake_urlopen)

    out = tools.search_papers("momentum factor", 3)
    assert "已切换 OpenAlex" in out
    assert "Momentum and Expected Returns" in out
    assert bridge.calls == 1
    assert direct_calls == []  # 429 后不能立即再撞 export.arxiv.org
    assert len(openalex_calls) == 1
    assert tools.sources[0]["id"] == "openalex:W123"
    assert tools.sources[0]["pdf_url"] == "https://example.org/paper.pdf"
    assert tools.sources[0]["excerpt"] == "Momentum predicts returns"
    assert "未完成原文核验" in tools.sources[0]["evidence_level"]

    # 冷却期间的下一次请求也应直接走独立来源，不再调用 arXiv。
    out2 = tools.search_papers("reversal factor", 1)
    assert "已切换 OpenAlex" in out2
    assert bridge.calls == 1
    assert direct_calls == []
    assert len(openalex_calls) == 2


def test_openalex_abstract_reconstruction_is_position_ordered():
    inv = {"third": [2], "first": [0], "second": [1]}
    assert _Tools._openalex_abstract(inv) == "first second third"


def test_pdf_403_tries_other_registered_paper_transparently(monkeypatch, tmp_path):
    tools = _Tools(bridge=_RateLimitedBridge(), notes_dir=str(tmp_path))
    tools._register_source(
        "openalex:W_BLOCKED", "https://example.org/blocked", "Blocked paper",
        source_type="paper", pdf_url="https://blocked.example/paper.pdf")
    tools._register_source(
        "openalex:W_OK", "https://example.org/ok", "Downloadable paper",
        source_type="paper", pdf_url="https://ok.example/paper.pdf")

    def fake_download(url: str) -> str:
        if "blocked.example" in url:
            raise HTTPError(url, 403, "Forbidden", {}, io.BytesIO())
        path = tmp_path / "download.pdf"
        path.write_bytes(b"%PDF-" + b"x" * 2048)
        return str(path)

    monkeypatch.setattr(tools, "_download_pdf_temp", fake_download)
    import certalpha.paper_miner as paper_miner
    monkeypatch.setattr(paper_miner, "_extract_pdf_text",
                        lambda _path: "verified body " * 1000)
    monkeypatch.setattr(paper_miner, "ensure_pdf_page_store",
                        lambda *_args, **_kwargs: "mock.pages.json")
    # 第9项新增强制结构化方法规格；该测试只验证 403 来源降级，
    # 因此把新摄入阶段与既有页级侧车一样隔离。
    monkeypatch.setattr(paper_miner, "ensure_paper_method_spec",
                        lambda *_args, **_kwargs: "mock.method_spec.json")
    rag_path = tmp_path / "reading_note.md"
    monkeypatch.setattr(paper_miner, "ingest_paper_card",
                        lambda *_args, **_kwargs: [str(rag_path)])

    out = tools.download_paper_pdf(1)
    assert "status=verified_local" in out
    assert "[下载降级]" in out
    assert "Blocked paper" in out and "Downloadable paper" in out
    assert tools.sources[0]["pdf_verified"] is False
    assert tools.sources[1]["pdf_verified"] is True
    assert tools.sources[1]["pdf_sha256"]
    assert tools.sources[1]["source_id"] == "openalex:W_OK"
    assert tools.sources[1]["paper_id"] == (
        f"pdf:{tools.sources[1]['pdf_sha256']}")
    assert not (tmp_path / "download.pdf").exists()
    assert (tmp_path / "rag_pdfs" / tools.sources[1]["pdf_name"]).exists()

if __name__ == "__main__":
    # run_all 直跑入口: pytest 执行 + 末行 JSON 汇总 {passed,total,status}
    import json as _json
    import sys as _sys

    import pytest as _pytest

    class _Counter:
        def __init__(self):
            self.total = 0
            self.passed = 0

        def pytest_collection_finish(self, session):
            self.total = len(session.items)

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed:
                self.passed += 1

    _c = _Counter()
    _rc = _pytest.main(
        [__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
        plugins=[_c],
    )
    _ok = int(_rc) == 0 and _c.total > 0 and _c.passed == _c.total
    print(_json.dumps({"passed": _c.passed, "total": _c.total,
                       "status": "pass" if _ok else "fail"}))
    _sys.exit(0 if _ok else 1)


