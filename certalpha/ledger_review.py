"""Read-only leads for orphaned historical observations. Never repairs trial membership."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path


_REVIEW_FIELDS = ("factor_id", "ast_hash", "protocol_hash", "campaign_id",
                  "code_manifest_hash", "data_manifest_hash", "seed", "family_id")


def _present(value):
    return value is not None and value != ""


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def trace_observations(journal):
    """Expose only scoped fields. The input journal is locked by the caller."""
    targets = {row["line"] for row in journal.unresolved}
    factors = {row["factor_id"] for row in journal.unresolved if row["factor_id"]}
    index = defaultdict(list)
    for line, event in zip(journal.lines, journal.events):
        if event.get("factor_id") in factors and event["event_type"] == "process_entry":
            index[event["factor_id"]].append((line, event))

    result = []
    for line, event in zip(journal.lines, journal.events):
        if line not in targets:
            continue
        candidates = []
        for number, parent in index.get(event.get("factor_id"), ()):
            if number >= line:
                continue
            missing = [k for k in _REVIEW_FIELDS if not (_present(parent.get(k)) and _present(event.get(k)))]
            different = [k for k in _REVIEW_FIELDS if k not in missing and parent[k] != event[k]]
            if different or "ast_hash" in missing or "protocol_hash" in missing:
                continue
            candidates.append(dict(line=number, trial_id=parent["trial_id"], missing=missing,
                                   occupied=parent["trial_key"] in journal.observed))
        available = [p for p in candidates if not p["occupied"]]
        if not candidates:
            reason = "no_candidate"
        elif not available:
            reason = "already_observed"
        elif len(candidates) > 1:
            reason = "multiple_candidates"
        else:
            reason = "single_candidate"
        score = event.get("icir")
        result.append(dict(line=line, trial_id=event["trial_id"], ts=event.get("ts"),
                           factor_id=event.get("factor_id"), ast_hash=event.get("ast_hash"),
                           protocol_hash=event.get("protocol_hash"), campaign_id=event.get("campaign_id"),
                           code_manifest_hash=event.get("code_manifest_hash"),
                           data_manifest_hash=event.get("data_manifest_hash"),
                           icir=score if _finite(score) else None, reason=reason,
                           candidates=candidates, binding_status="unresolved"))
    return result


def review_summary(traces, limit=50):
    """Keep the workspace response bounded and free of metrics and private model data."""
    rows = []
    for t in traces[:limit]:
        rows.append({k: t[k] for k in ("line", "trial_id", "factor_id", "reason")} | {
            "candidate_count": len(t["candidates"]),
            "candidates": t["candidates"][:8]})
    return dict(reasons=dict(Counter(t["reason"] for t in traces)), rows=rows)


def attach_evidence(traces, paths):
    """Cross-check explicitly supplied run outputs. A score match cannot bind an ID."""
    targets = defaultdict(list)
    for t in traces:
        t["evidence"] = []
        if t["factor_id"] and _finite(t["icir"]):
            targets[t["factor_id"]].append(t)
    sources = []
    for path in dict.fromkeys(Path(p).resolve() for p in paths):
        if path.suffix.lower() not in (".jsonl", ".json"):
            raise ValueError(f"Unsupported audit file: {path.name}")
        data = path.read_bytes()
        sources.append({"path": str(path), "sha256": sha256(data).hexdigest()})
        lines = data.splitlines() if path.suffix.lower() == ".jsonl" else [data]
        for line, raw in enumerate(lines, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f"Expected record at {path.name} line {line}")
            # Ignore journal rows, including copies of the observation itself.
            if "event_type" in row or row.get("demo"):
                continue
            metrics = row.get("metrics") or (row.get("stages") or {}).get("prescreen") or {}
            score = metrics.get("icir")
            if not _finite(score):
                continue
            ids = {row.get("factor_id"), row.get("runId"), (row.get("factor") or {}).get("id")}
            for fid in ids:
                for t in targets.get(fid, ()):
                    if t["icir"] != score:
                        continue
                    fields = ("ast_hash", "protocol_hash", "campaign_id", "code_manifest_hash", "data_manifest_hash")
                    compared = [k for k in fields if _present(t.get(k)) and _present(row.get(k))]
                    if any(t[k] != row[k] for k in compared):
                        continue
                    t["evidence"].append(dict(source=len(sources)-1, line=line, matched=compared,
                                              trial_id=row.get("trial_id"), run_id=row.get("runId")))
    return sources
