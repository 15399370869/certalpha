"""Public action receipts, not model reasoning. Kept outside model history."""
import copy
import time
import uuid


def snapshot_progress(sess):
    rows = copy.deepcopy(sess.get("progress", []))
    if rows and sess.get("_progress_clock") is not None:
        row = rows[-1]
        row["elapsed_ms"] = max(0, int((time.monotonic() - sess["_progress_clock"]) * 1000))
        row["status"] = sess.get("status", "running")
        if row["status"] != "running":
            sess["progress"] = copy.deepcopy(rows)
            sess.pop("_progress_clock", None)
    return rows


def begin_progress(sess):
    # One receipt for each question, including interrupted and failed turns.
    rows = sess.setdefault("progress", [])
    rows.append({"id": uuid.uuid4().hex, "question_ts": sess["messages"][-1]["ts"],
                 "question_index": len(sess["messages"]) - 1,
                 "elapsed_ms": 0, "status": "running", "events": []})
    sess["_progress_clock"] = time.monotonic()


def record_progress(sess, ev):
    if not sess.get("progress") or sess.get("status") != "running":
        return
    kind = ev.get("type")
    if kind == "tool_start":
        item = {k: ev[k] for k in ("type", "ts", "action", "detail") if k in ev}
    elif kind == "tool":
        item = {k: ev[k] for k in ("type", "ts", "action", "ok", "dur_ms", "preview", "cached") if k in ev}
    elif kind == "sources":
        item = {"type": kind, "ts": ev.get("ts", ""), "items": [
            {k: src[k] for k in ("n", "title", "url", "rag_doc", "pdf_verified", "evidence_level") if k in src}
            for src in ev.get("items", [])]}
    elif kind == 'strategy_observation':
        item = {'type':kind, 'ts':ev.get('ts',''), 'result':copy.deepcopy(ev['result'])}
    else:
        # Do not persist free-form model reply/thoughts as process summaries.
        return
    sess["progress"][-1]["events"].append(item)
