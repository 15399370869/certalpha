"""Retrieval logging is opt-in, metadata-only and non-fatal."""
import json

from certalpha.rag_log import analyze_logs, log_packet


def _packet():
    return {
        "schema": "rag-evidence/v1",
        "policy_version": "exploration-literature/v1",
        "query": "动量因子 反转",
        "corpus_version": "abc",
        "dedupe_stats": {"duplicate_texts": 2},
        "entries": [{
            "doc": "ht_kb/a.md", "chunk_id": "c1", "score": 3.2,
            "retrieval_confidence": "strong", "retrieval_variant": "动量因子 反转",
            "fusion_score": 0.016, "page_number": 3,
        }],
        "retrieved_docs": ["ht_kb/a.md"],
    }


def test_logging_is_disabled_without_env(monkeypatch, tmp_path):
    monkeypatch.delenv("CERTALPHA_RAG_LOG", raising=False)
    assert log_packet(_packet(), elapsed_ms=12.5) is None
    assert list(tmp_path.iterdir()) == []


def test_logging_writes_metadata_not_raw_query_by_default(monkeypatch, tmp_path):
    path = tmp_path / "logs" / "retrieval.jsonl"
    monkeypatch.setenv("CERTALPHA_RAG_LOG", str(path))
    monkeypatch.delenv("CERTALPHA_RAG_LOG_QUERY", raising=False)
    assert log_packet(_packet(), elapsed_ms=12.5, source="test") == str(path)
    row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert row["schema"] == "rag-retrieval-log/v1"
    assert row["source"] == "test"
    assert "query" not in row
    assert row["query_sha256"] and row["entry_count"] == 1
    assert row["entries"][0]["doc"] == "ht_kb/a.md"
    assert "excerpt" not in row["entries"][0]


def test_raw_query_requires_explicit_flag(monkeypatch, tmp_path):
    path = tmp_path / "retrieval.jsonl"
    monkeypatch.setenv("CERTALPHA_RAG_LOG", str(path))
    monkeypatch.setenv("CERTALPHA_RAG_LOG_QUERY", "1")
    log_packet(_packet(), elapsed_ms=1.0)
    row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert row["query"] == "动量因子 反转"


def test_analyze_logs_summarises_latency_zero_results_and_top_docs(tmp_path):
    path = tmp_path / "retrieval.jsonl"
    rows = [
        {"logged_at": "2026-12-02T00:00:00+00:00", "query_sha256": "a" * 64,
         "elapsed_ms": 10, "entry_count": 1, "retrieved_docs": ["ht_kb/a.md"]},
        {"logged_at": "2026-12-02T00:01:00+00:00", "query_sha256": "b" * 64,
         "elapsed_ms": 30, "entry_count": 0, "retrieved_docs": []},
        {"logged_at": "2026-12-02T00:02:00+00:00", "query_sha256": "c" * 64,
         "elapsed_ms": 20, "entry_count": 2,
         "retrieved_docs": ["ht_kb/a.md", "ht_kb/b.md"]},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    report = analyze_logs(path)
    assert report["records"] == 3
    assert report["zero_result_records"] == 1
    assert report["zero_result_rate"] == 0.3333
    assert report["elapsed_ms"]["p50"] == 20
    assert report["elapsed_ms"]["p95"] == 30
    assert report["top_docs"][0] == {"doc": "ht_kb/a.md", "count": 2}
    assert analyze_logs(tmp_path / "missing.jsonl")["exists"] is False
