"""Project the evidence stream without leaking request bodies or provider configuration."""
from datetime import datetime
import json
import re


def label(value):
    if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.:/-]{1,100}", value):
        if "://" not in value and not value.startswith(("sk-", "Bearer", "/", ".")):
            return value
    return None


def interval(start, end):
    try:
        ms = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() * 1000
    except (TypeError, ValueError):
        return None
    return round(ms, 1) if ms >= 0 else None


def protocol_view(protocol):
    source = protocol.get("source") or {}
    gate = protocol.get("gate") or {}
    return dict(panel=label(source.get("panel")), files=len(source.get("files") or {}),
                holding=source.get("holding"), top=source.get("top"), warmup=source.get("warmup_days"),
                timing=label(source.get("timing")), buy=source.get("buy"), sell=source.get("sell"),
                gate={k:gate[k] for k in ("min_pairs", "min_coverage", "min_net_gain", "max_ic_loss")
                      if type(gate.get(k)) in (float, int)})


def annotate(row, kind, at, payload, observation=None):
    trace = row.setdefault("trace", {})
    observation = observation or {}
    if kind == "ATTEMPT":
        if "eligible_edits" in observation:
            trace["eligible_edits"] = observation["eligible_edits"]
        trace.update(attempt=at, requested=payload.get("model_request"),
                     available=payload.get("available"), reserve=payload.get("reserve_edit"),
                     diagnostic_digest=label(payload.get("diagnostic_digest")),
                     menu_digest=label(payload.get("plans_digest")))
    elif kind == "PROPOSAL":
        trace.update(proposal=at, proposal_ms=interval(trace.get("attempt"), at),
                     invalid=label(payload.get("invalid")))
    elif kind == "RESULT":
        for field in ("queue_ms", "evaluation_ms"):
            if type(observation.get(field)) in (float, int):
                trace[field] = observation[field]
        trace.update(result=at, status=label(payload.get("status")),
                     phase=label(payload.get("phase")), error=label(payload.get("error")),
                     result_ms=interval(trace.get("proposal"), at),
                     total_ms=interval(trace.get("attempt") or trace.get("proposal"), at),
                     formula_hash=label(payload.get("ast_hash")))


def attach_receipts(directory, protocol, rows):
    binding = protocol.get("model_task") or {}
    identity, task = binding.get("identity"), binding.get("task_id")
    if not task or not identity:
        return
    pairs = {}
    for path in (directory / "llm_audit").glob("*/*.json"):
        if path.name == "task.json" or path.parent.name != task:
            continue
        try:
            item = json.loads(path.read_bytes())
        except (OSError, ValueError):
            continue
        if not isinstance(item, dict):
            continue
        key = item.get("request_id")
        if not isinstance(key, str) or key not in rows or not rows[key].get("trace", {}).get("requested"):
            continue
        pair = pairs.setdefault(key, {})
        slot = "start" if path.name.endswith(".started.json") else "end"
        if (slot in pair or item.get("task_id") != task or not item.get("attempt_id")
                or any(item.get(k) != v for k, v in identity.items())):
            pair["conflict"] = True
        pair[slot] = item
    for key, pair in pairs.items():
        trace = rows[key]["trace"]
        start, end = pair.get("start", {}), pair.get("end", {})
        if (pair.get("conflict") or start.get("status") != "STARTED"
                or (end and end["attempt_id"] != start["attempt_id"])):
            trace["receipt"] = {"state": "unmatched"}
            continue
        usage = end.get("provider_usage") or {}
        tokens = usage.get("total_tokens") if isinstance(usage, dict) else None
        status = ("pending" if not end else "failed" if end.get("status") != "RESPONSE_RECEIVED"
                  else "matched" if end.get("returned_model_status") == "matches"
                  and end.get("returned_model") == identity.get("requested_model") else "mismatch")
        trace["receipt"] = dict(state=status, model=label(identity.get("requested_model")),
                                returned=label(end.get("returned_model")),
                                error=label(end.get("error_type")),
                                tokens=tokens if type(tokens) is int and tokens >= 0 else None,
                                http=end.get("http_status") if type(end.get("http_status")) is int else None,
                                duration_ms=interval(start.get("started_at_utc"), end.get("finished_at_utc")))
