"""The operations report is read-only and composes existing components."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rag_ops_report import build_report  # noqa: E402


def test_ops_report_on_tiny_corpus(tmp_path):
    (tmp_path / "kb_corpus.json").write_text(json.dumps({"dirs":[{"dir":"ht_kb"}]}), encoding="utf8")
    doc = tmp_path / "ht_kb" / "a.md"
    doc.parent.mkdir(parents=True)
    doc.write_text("# 动量研究\n结论: 动量因子在样本区间内出现反转。\n" * 5,
                   encoding="utf-8")
    log = tmp_path / "retrieval.jsonl"
    log.write_text(json.dumps({
        "logged_at": "2026-12-02T00:00:00+00:00",
        "query_sha256": "a" * 64, "elapsed_ms": 8.5, "entry_count": 1,
        "retrieved_docs": ["ht_kb/a.md"],
    }) + "\n", encoding="utf-8")

    report = build_report(str(tmp_path), log_path=str(log))
    assert report["schema"] == "rag-ops-report/v1"
    assert report["index"]["documents"] == 1
    assert report["index"]["summary_stats"]["documents"] == 1
    assert report["near_duplicates"]["documents"] == 1
    assert report["near_duplicates"]["pair_count"] == 0
    assert report["retrieval_log"]["records"] == 1
    assert report["corpus"]["pdf"]["pdf_count"] == 0
