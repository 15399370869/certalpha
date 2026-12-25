"""Page quotations for immediate reading. A match never constitutes review."""
from __future__ import annotations

from collections import Counter, deque
import json
import math
import re

HEADER = "[页级引文候选·待人工复核]"
_SHA = re.compile(r"[0-9a-f]{64}")
_WORD = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*|[\u3400-\u9fff]+", re.I)
_STOP = frozenset("at of the in an on a to is by as for with and or from this that".split())
_END = re.compile(r"(?:[.!?。！？](?=\s|$)|[。！？]|[:：](?=\s*\n)|\n[ \t]*\n)")
MAX_EXCERPT = 800


def _tokens(text):
    for token in _WORD.finditer(text):
        word = token[0].lower()
        if "\u3400" <= word[0] <= "\u9fff" and len(word) > 2:
            for i in range(len(word)-1):
                yield word[i:i+2], token.start()+i, token.start()+i+2
        else:
            yield word, token.start(), token.end()


def _best_span(text, terms):
    """Most distinct terms in one passage. Ties prefer a smaller span."""
    window = deque()
    counts = Counter()
    best, span = (0, 0), None
    for word, start, end in _tokens(text):
        if word not in terms:
            continue
        window.append((word, start))
        counts[word] += 1
        while window and (end - window[0][1] > 410 or counts[window[0][0]] > 1):
            key, _ = window.popleft()
            counts[key] -= 1
            if not counts[key]:
                del counts[key]
        if not window:
            continue
        rank = (len(counts), window[0][1]-end)
        if rank > best:
            best, span = rank, (window[0][1], end, len(counts)/len(terms))
    return span


def _bounds(text, start, end):
    # Prefer a complete sentence or paragraph. Never rebuild a quote by
    # joining tokens: the returned offsets index the exact native page text.
    left = max(0, start-165)
    for boundary in _END.finditer(text, left, start):
        left = boundary.end()
    right = min(len(text), left+MAX_EXCERPT, end+220)
    stops = [m.end() for m in _END.finditer(text, end, right)]
    if stops:
        right = stops[-1]
    while left < right and text[left].isspace():
        left += 1
    while right > left and text[right-1].isspace():
        right -= 1
    return left, right


def locate(store, query, max_hits=5, *, only_page=None):
    """Return the strongest passage per page with hash-bound exact offsets."""
    query = " ".join(str(query or "").split())[:410]
    if not query:
        return []
    exact = re.compile(r"\s+".join(re.escape(t) for t in query.split()), re.I)
    terms = {w for w, _, _ in _tokens(query) if w not in _STOP and len(w) > 1}
    digest = store["pdf_sha256"]
    rows = []
    for page in store["pages"]:
        number = int(page["page_number"])
        if only_page is not None and number != only_page:
            continue
        text = str(page.get("text") or "")
        phrase = exact.search(text)
        if phrase and phrase.end()-phrase.start() <= 410:
            start, end, score = phrase.start(), phrase.end(), 1.
        else:
            span = _best_span(text, terms) if terms else None
            if not span:
                continue
            start, end, score = span
        start, end = _bounds(text, start, end)
        if start >= end:
            continue
        rows.append({
            "page_number": number, "quote": text[start:end],
            "quote_offsets": [start, end], "retrieval_score": round(score, 6),
            "human_review_status": "PENDING", "entailment_label": "NOT_CHECKED",
            "section": "需人工确认页内章节",
            "paper_id": "pdf:" + digest, "pdf_sha256": digest,
        })
    rows.sort(key=lambda row: (-row["retrieval_score"], row["page_number"]))
    return rows[:max(1, min(int(max_hits), 10))]


def public_quotes(items):
    """Allow only bounded, non-executable citation fields in a receipt."""
    from .chat_progress import public_text
    result = []
    for row in items[:10] if isinstance(items, list) else []:
        if not isinstance(row, dict):
            continue
        digest = row.get("pdf_sha256")
        page = row.get("page_number")
        offsets = row.get("quote_offsets")
        score = row.get("retrieval_score")
        if (not isinstance(digest, str) or not _SHA.fullmatch(digest)
                or row.get("paper_id") != "pdf:" + digest
                or type(page) is not int or not 1 <= page <= 1_000_000
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(x) is not int for x in offsets)
                or not 0 <= offsets[0] < offsets[1] <= offsets[0] + MAX_EXCERPT
                or type(score) not in (float, int) or not 0 <= score <= 1
                or not math.isfinite(score)):
            continue
        quote = public_text(row.get("quote"), MAX_EXCERPT)
        if not quote:
            continue
        result.append({"page_number": page, "quote": quote, "quote_offsets": list(offsets),
                       "pdf_sha256": digest, "paper_id": "pdf:" + digest,
                       "retrieval_score": score, "human_review_status": "PENDING",
                       "entailment_label": "NOT_CHECKED"})
    return result


def preview(rows):
    first = rows[0]
    return f"未复核 · PDF 第 {first['page_number']} 页　{first['quote']}"[:300]


def excerpt_text(rows):
    return "\n\n".join(f"**未复核 · PDF 第 {row['page_number']} 页**\n\n{row['quote']}"
                       for row in rows)


def tool_quotes(raw):
    """Parse only our tool's full result. Never treat arbitrary JSON as a citation."""
    if not isinstance(raw, str) or not raw.startswith(HEADER):
        return []
    try:
        return public_quotes(json.loads(raw[len(HEADER):]))
    except (ValueError, RecursionError):
        return []


# A v3 tool receipt ended at "section": "...", before the quote field. Its
# two digests and original page must agree before any text can be recovered.
_OLD = re.compile(
    re.escape(HEADER) + r'\s*\[\s*\{\s*"paper_id"\s*:\s*"pdf:([0-9a-f]{64})"\s*,'
    r'\s*"pdf_sha256"\s*:\s*"\1"\s*,\s*"page_number"\s*:\s*([1-9]\d{0,5})\s*,'
)
_MISSING = "未复核 · 旧记录未保留引文正文，未能从同一页恢复。"


def _old_key(event):
    if not isinstance(event, dict) or event.get("action") != "locate_paper_quotes" or event.get("quotes"):
        return None
    text = event.get("preview", "")
    if not isinstance(text, str) or not text.startswith(HEADER):
        return None
    match = _OLD.match(text[:360])
    return match.groups() if match else (None, None)


def _old_store(source, directories):
    """A receipt is never a file authority. Resolve through this session's ledger."""
    import hashlib
    from pathlib import Path
    from .chat_research_state import restore_sources
    for directory in directories:
        if not directory:
            continue
        restored = restore_sources([source], directory)
        if not restored or not restored[0].get("pdf_verified"):
            continue
        row = restored[0]
        raw = Path(row["page_store_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row.get("page_store_sha256"):
            continue
        store = json.loads(raw)
        if store.get("pdf_sha256") == source.get("pdf_sha256"):
            return store
    return None


def restore_receipts(snapshot, sources, *directories):
    """Repair a detached view only, with no model call, download or history write."""
    ledger = {s.get("pdf_sha256"):s for s in sources if isinstance(s, dict)
              and isinstance(s.get("pdf_sha256"),str) and _SHA.fullmatch(s["pdf_sha256"])}
    stores = {}
    replacements = {}
    running = snapshot.get("status") == "running"
    # Previously completed receipts still belong to the transcript while
    # another answer is being generated. Never infer the active turn's evidence.
    events = [(e, not running or item.get("status") == "done")
              for item in snapshot.get("progress", ()) for e in item.get("events", ())]
    events.extend((e, not running) for e in snapshot.get("events", ()))
    for event, completed in events:
        key = _old_key(event)
        if not key:
            continue
        old = event["preview"]
        event["preview"] = _MISSING
        digest, page = key
        source = ledger.get(digest)
        query = event.get("detail")
        if (not completed or not source or source.get("paper_id") != "pdf:" + digest or not event.get("ok")
                or not isinstance(query, str) or not query.strip() or snapshot.get("pit_as_of")
                or snapshot.get("strategyTask")):
            continue
        try:
            if digest not in stores:
                stores[digest] = _old_store(source, directories)
            store = stores[digest]
            rows = public_quotes(locate(store, query, 1, only_page=int(page))) if store else []
        except (ValueError, TypeError, OSError, KeyError, RuntimeError, ImportError):
            continue  # a stale file must not make the conversation inaccessible
        if rows:
            event.update(quotes=rows, preview=preview(rows), quote_relocated=True)
            replacements[(event.get("ts"), old)] = event["preview"]
    # Message refs are shallow-copied elsewhere. Never mutate stored receipt
    # dictionaries, including when local files are no longer available.
    for msg in snapshot.get("messages", ()):
        if not msg.get("refs"):
            continue
        refs = []
        for ref in msg["refs"]:
            if _old_key(ref):
                ref = {**ref, "preview": replacements.get((ref.get("ts"),ref["preview"]),
                       "未复核 · 请在本轮处理过程查看可恢复的原文。")}
            refs.append(ref)
        msg["refs"] = refs
