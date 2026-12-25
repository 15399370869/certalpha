"""Public action receipts, not model reasoning. Kept outside model history."""
import copy
import time
import uuid
import re
from urllib.parse import urlsplit, urlunsplit


_SECRET = re.compile(
    r'(?i)(?:["\x27]?(?:api[-_ ]?key|authorization|proxy-authorization|cookie|set-cookie|'
    r'access[-_]?token|refresh[-_]?token|token|password|passwd|secret|signature|credential|'
    r'reasoning(?:_content)?|chain_of_thought|system_prompt|密钥|密码)["\x27]?\s*[:=]\s*)'
    r'(?:(?:bearer|basic)\s+)?(?:"[^"]*"|\x27[^\x27]*\x27|[^\s,;&]+)')
_URL = re.compile(r'https?://[^\s<>"\x27，。；]+', re.I)
_FIELDS = {"phase", "provider", "status", "query", "mode", "reason", "next", "location"}
_COUNTS = {"dur_ms", "source", "candidates", "accepted", "duplicates", "mismatches", "displayed",
           "characters", "start", "end", "total", "page", "limit"}


def public_url(value):
    """Never record credentials, fragments or private query parameters."""
    try:
        p = urlsplit(str(value))
        if p.scheme not in ("http", "https") or not p.hostname or p.username or p.password:
            return ""
        # Some public sites use stable paper IDs in the query. Never copy arbitrary fields.
        query = "&".join(v for v in p.query.split("&") if re.fullmatch(
            r"(?:id|abstract_id|doi|article_id)=(?:\d{1,20}|10\.\d{4,9}(?:/|%2[fF])[a-zA-Z0-9_.-]{1,120})", v, re.I))
        path = re.sub(r"(?i)(/(?:key|token|password|secret|api[_-]?key)/)[^/]+", r"\1redacted", p.path)
        return urlunsplit((p.scheme, p.netloc, path, query, ""))[:1000]
    except (ValueError, TypeError):
        return ""


def public_text(value, limit=240):
    if not isinstance(value, str):
        return ""
    val = _URL.sub(lambda m: public_url(m[0]) or "[链接已隐藏]", value)
    val = _SECRET.sub("[已隐藏]", val)
    val = re.sub(r'(?i)\b(?:bearer\s+\S+|sk-[a-z0-9_-]{8,})', "[已隐藏]", val)
    val = re.sub(r'(?i)\b[A-Z]:[\\/](?:Users|Documents and Settings)[\\/][^\r\n,，；]+', "[本地路径]", val)
    return " ".join(val.split())[:limit]


def public_steps(rows):
    if not isinstance(rows, list):
        return []
    result = []
    for raw in rows[:24]:
        if not isinstance(raw, dict):
            continue
        data = {k: public_text(v, 200) for k, v in raw.items()
                if k in _FIELDS and isinstance(v, str) and v}
        data.update({k: v for k, v in raw.items() if k in _COUNTS and type(v) is int and 0 <= v < 10**10})
        if data:
            result.append(data)
    return result


class ToolTrace:
    """A single public receipt, measured at provider and read boundaries."""

    def __init__(self):
        self.rows = []
        self.pending = None

    def add(self, phase, status, **extra):
        if len(self.rows) < 24:
            self.rows.append(dict(phase=phase, status=status, **extra))

    def begin(self, provider, query="", phase="检索", **extra):
        self.finish("无匹配")
        self.pending = (time.perf_counter(), dict(phase=phase, provider=provider, query=query, **extra))

    def finish(self, status, **extra):
        if self.pending is not None:
            start, data = self.pending
            self.pending = None
            data.update(extra)
            self.add(status=status, dur_ms=max(0, int((time.perf_counter() - start)*1000)), **data)

    def results(self, candidates, accepted, duplicates, mismatches, displayed):
        data = dict(candidates=candidates, accepted=accepted, duplicates=duplicates,
                    mismatches=mismatches, displayed=displayed)
        status = "已选取" if displayed else "候选待补查" if accepted else "无匹配"
        if self.pending:
            self.finish(status, **data)
        else:
            self.add("筛选", status, **data)

    def export(self):
        self.finish("无匹配")
        return public_steps(self.rows)


def public_tool_event(ev):
    """Project only public event fields; model reasoning and internal parameters stay out."""
    if ev.get("type") == "sources":
        items = []
        for src in ev.get("items", ()):
            if not isinstance(src, dict):
                continue
            row = {k: v for k, v in src.items() if k in {
                "n", "source_id", "id", "title", "url", "excerpt", "evidence_level", "pdf_name",
                "pdf_sha256", "pdf_verified", "paper_id", "page_store_name", "page_store_sha256",
                "rag_doc", "web_read", "web_url", "web_text_chars", "abstract_only"}}
            for k in ("url", "web_url"):
                if row.get(k):
                    row[k] = public_url(row[k])
            for k in ("title", "source_id", "id", "excerpt", "evidence_level"):
                if row.get(k):
                    row[k] = public_text(row[k], 600)
            items.append(row)
        return {**{k: ev[k] for k in ("type", "ts", "eid") if k in ev}, "items": items}
    out = {k: ev[k] for k in ("ts", "eid", "type", "action", "ok", "dur_ms", "cached",
                              "mine_budget_used", "mine_budget_limit") if k in ev}
    for k in ("detail", "preview"):
        if k in ev:
            out[k] = public_text(ev[k], 360 if k == "preview" else 200)
    if ev.get("action") == "locate_paper_quotes" and ev.get("type") == "tool" and ev.get("ok"):
        from .chat_paper_quotes import public_quotes, preview
        rows = public_quotes(ev.get("quotes"))
        if rows:
            out["quotes"] = rows
            out["preview"] = preview(rows)
    if ev.get("steps"):
        out["steps"] = public_steps(ev["steps"])
    return out


def snapshot_progress(sess, *, for_store=False):
    # The store serializes under ChatManager.lock. Prior turns are immutable,
    # so avoid deep-copying an entire long history at each tool checkpoint.
    existing = sess.get("progress", [])
    rows = list(existing) if for_store else copy.deepcopy(existing)
    if rows and sess.get("_progress_clock") is not None:
        if for_store:
            rows[-1] = dict(rows[-1])
        row = rows[-1]
        row["elapsed_ms"] = max(0, int((time.monotonic() - sess["_progress_clock"]) * 1000))
        row["status"] = sess.get("status", "running")
        stream = sess.get("_stream")
        if stream is not None and stream.first_text_ms is not None:
            row["first_text_ms"] = stream.first_text_ms
        if row["status"] != "running":
            sess["progress"] = rows if for_store else copy.deepcopy(rows)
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
    if kind in ("tool", "tool_start", "sources"):
        ev = public_tool_event(ev)
    if kind == "tool_start":
        item = {k: ev[k] for k in ("type", "ts", "action", "detail") if k in ev}
    elif kind == "tool":
        item = {k: ev[k] for k in ("type", "ts", "action", "ok", "dur_ms", "preview", "cached", "detail", "steps", "quotes") if k in ev}
    elif kind == "sources":
        item = {"type": kind, "ts": ev.get("ts", ""), "items": [
            {k: src[k] for k in ("n", "title", "url", "rag_doc", "pdf_verified", "evidence_level", "web_read", "web_url", "web_text_chars", "abstract_only") if k in src}
            for src in ev.get("items", [])]}
    elif kind == "model":
        item = {"type": "model", "ts": ev.get("ts", ""), "status": ev.get("status")}
        if item["status"] not in ("retry", "resume", "failed", "received"):
            return
        if ev.get("detail"):
            item["detail"] = public_text(ev["detail"], 150)
        for key in ("wait_ms", "dur_ms", "first_text_ms"):
            if type(ev.get(key)) is int and ev[key] >= 0:
                item[key] = ev[key]
    elif kind == 'strategy_observation':
        item = {'type':kind, 'ts':ev.get('ts',''), 'result':copy.deepcopy(ev['result'])}
    else:
        # Do not persist free-form model reply/thoughts as process summaries.
        return
    sess["progress"][-1]["events"].append(item)
