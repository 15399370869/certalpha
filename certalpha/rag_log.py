"""Opt-in retrieval logs for tuning, never for formal evidence.

Logging is disabled unless ``CERTALPHA_RAG_LOG`` points at a JSONL file.  The
default record stores a query hash and retrieval metadata, not excerpts or full
document text.  Set ``CERTALPHA_RAG_LOG_QUERY=1`` only in a trusted local
workspace when raw queries are needed for manual labelling.

Failures to write a log must never change retrieval results.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "rag-retrieval-log/v1"


def _flag(name: str) -> bool:
    return str(os.environ.get(name, "")).strip().lower() in {"1", "true", "yes", "on"}


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * fraction))))
    return round(ordered[index], 2)


def log_packet(packet: dict, *, elapsed_ms: float, source: str = "",
               log_path: str | Path | None = None) -> str | None:
    """Append one metadata-only record.  Returns the path, or None if disabled."""
    target = log_path or os.environ.get("CERTALPHA_RAG_LOG")
    if not target:
        return None
    query = str(packet.get("query", ""))
    record = {
        "schema": SCHEMA,
        "logged_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
        "query_length": len(query),
        "corpus_version": packet.get("corpus_version", ""),
        "policy_version": packet.get("policy_version", ""),
        "elapsed_ms": round(float(elapsed_ms), 2),
        "entry_count": len(packet.get("entries", [])),
        "retrieved_docs": list(packet.get("retrieved_docs", [])),
        "dedupe_stats": packet.get("dedupe_stats", {}),
        "entries": [
            {
                "doc": item.get("doc", ""),
                "chunk_id": item.get("chunk_id", ""),
                "score": item.get("score"),
                "retrieval_confidence": item.get("retrieval_confidence"),
                "retrieval_variant": item.get("retrieval_variant"),
                "fusion_score": item.get("fusion_score"),
                "page_number": item.get("page_number"),
            }
            for item in packet.get("entries", [])
        ],
    }
    if _flag("CERTALPHA_RAG_LOG_QUERY"):
        record["query"] = query
    path = Path(target)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    except (OSError, TypeError, ValueError):
        return None
    return str(path)


def analyze_logs(log_path: str | Path, *, top_n: int = 20) -> dict:
    """Offline summary of a retrieval log; never triggers retrieval itself."""
    path = Path(log_path)
    if not path.exists():
        return {"schema": "rag-log-analysis/v1", "exists": False,
                "path": str(path), "records": 0}
    records, bad_lines = [], 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            bad_lines += 1
            continue
        if isinstance(row, dict):
            records.append(row)
        else:
            bad_lines += 1

    elapsed = [float(r.get("elapsed_ms", 0) or 0) for r in records]
    docs, versions, zero_queries = Counter(), Counter(), Counter()
    zero_count = 0
    for row in records:
        for doc in row.get("retrieved_docs", []) or []:
            docs[str(doc)] += 1
        versions[str(row.get("query_sha256", ""))[:16]] += 1
        if not row.get("retrieved_docs"):
            zero_count += 1
            zero_queries[str(row.get("query_sha256", ""))[:16]] += 1

    timestamps = sorted(str(r.get("logged_at", "")) for r in records
                        if r.get("logged_at"))
    return {
        "schema": "rag-log-analysis/v1",
        "exists": True,
        "path": str(path),
        "records": len(records),
        "bad_lines": bad_lines,
        "unique_query_hashes": len(versions),
        "zero_result_records": zero_count,
        "zero_result_rate": round(zero_count / len(records), 4) if records else None,
        "elapsed_ms": {
            "mean": round(sum(elapsed) / len(elapsed), 2) if elapsed else None,
            "p50": _percentile(elapsed, 0.50),
            "p95": _percentile(elapsed, 0.95),
            "max": round(max(elapsed), 2) if elapsed else None,
        },
        "entry_count_mean": (round(sum(int(r.get("entry_count", 0) or 0)
                                       for r in records) / len(records), 2)
                             if records else None),
        "top_docs": [{"doc": doc, "count": count}
                     for doc, count in docs.most_common(top_n)],
        "top_zero_result_queries": [{"query_sha256_prefix": key, "count": count}
                                   for key, count in zero_queries.most_common(top_n)],
        "first_logged_at": timestamps[0] if timestamps else None,
        "last_logged_at": timestamps[-1] if timestamps else None,
    }
