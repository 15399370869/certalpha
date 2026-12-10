"""Extractive document summaries used as a retrieval aid, never as evidence.

The production index retrieves 1,200-character sections.  A query that matches a
document's overall theme (but no single section strongly) can miss it entirely.
This module builds one deterministic, extractive summary per document from
existing headings and condition/limitation lines.  Summaries are indexed in a
separate TF-IDF index and only used to boost or introduce *document* candidates;
they are never returned as formal evidence excerpts.
"""
from __future__ import annotations

from collections import OrderedDict, Counter
import re
from pathlib import Path

from .kb_rag import Chunk, TfidfIndex

SCHEMA = "rag-doc-summary/v1"
SUMMARY_HEADING = "文档摘要"
_MAX_POINTS = 7
_POINT_CHARS = 180
_MAX_SUMMARY_CHARS = 700
_KEY = re.compile(
    r"结论|发现|假设|机制|解释|风险|局限|不足|样本|区间|股票池|成本|费用|失效|"
    r"不适用|证据等级|证据级|评级|来源|发布日期|URL|数据版本|代码版本|协议|"
    r"注意事项|结论先行|主要观点|摘要",
    re.I,
)
_NOISE = re.compile(r"^(https?://|!\[|\[!\])", re.I)


def _clean_line(line: str) -> str:
    text = line.strip()
    if not text or text.startswith(("```", "~~~", "|", "---", "===")):
        return ""
    text = re.sub(r"^#{1,6}\s+", "", text)
    text = re.sub(r"^[-*+]\s+", "", text)
    text = re.sub(r"^\d+[.)]\s+", "", text)
    text = text.replace("**", "").replace("__", "").strip()
    if len(text) < 6 or _NOISE.match(text):
        return ""
    return text


def _title_of(doc: str, chunks: list[Chunk]) -> str:
    first = chunks[0].heading.strip() if chunks else ""
    title = first.split(" / ")[0].strip(" #→-")
    return title or Path(doc).stem


def _headings(chunks: list[Chunk]) -> list[str]:
    seen, out = set(), []
    for chunk in chunks:
        leaf = chunk.heading.split(" / ")[-1].strip(" #→-")
        key = leaf.lower()
        if len(leaf) >= 2 and key not in seen:
            seen.add(key)
            out.append(leaf)
        if len(out) >= 8:
            break
    return out


def _points(chunks: list[Chunk]) -> list[str]:
    points, seen = [], set()
    # Condition / limitation / evidence lines carry the most retrieval value.
    for chunk in chunks:
        for line in chunk.text.splitlines():
            cleaned = _clean_line(line)
            if cleaned and _KEY.search(cleaned) and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                points.append(cleaned[:_POINT_CHARS])
                if len(points) >= _MAX_POINTS:
                    return points
    # Fall back to opening sentences when the document has no labelled lines.
    for chunk in chunks[:2]:
        for line in chunk.text.splitlines():
            cleaned = _clean_line(line)
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                points.append(cleaned[:_POINT_CHARS])
                if len(points) >= 3:
                    return points
    return points


def build_doc_summaries(chunks: list[Chunk], *,
                        max_chars: int = _MAX_SUMMARY_CHARS) -> list[Chunk]:
    """Return one extractive summary chunk per document, ordered by first chunk."""
    groups: "OrderedDict[str, list[Chunk]]" = OrderedDict()
    for chunk in chunks:
        if getattr(chunk, "is_summary", False):
            continue
        groups.setdefault(chunk.doc, []).append(chunk)

    summaries: list[Chunk] = []
    for doc, parts in groups.items():
        if Path(doc).name.upper() in {"INDEX.MD", "README.MD"}:
            continue
        parts.sort(key=lambda c: c.char_start)
        title = _title_of(doc, parts)
        headings = _headings(parts)
        points = _points(parts)
        if not points and not headings:
            continue
        lines = ["文档摘要（自动摘录，原文片段，不是逐条核验）",
                 f"标题: {title}"]
        if headings:
            lines.append("章节: " + " / ".join(headings))
        if points:
            lines.append("要点:")
            lines.extend(f"- {point}" for point in points)
        text = "\n".join(lines)
        if len(text) < 40:
            continue
        if len(text) > max_chars:
            cut = text[:max_chars].rsplit("\n", 1)[0]
            text = cut.rstrip() + "\n…（摘要已截断，完整内容见原文）"
        first = parts[0]
        summary = Chunk(
            chunk_id=f"{first.document_sha256}:doc-summary",
            doc=doc,
            heading=SUMMARY_HEADING,
            text=text,
            evidence=first.evidence,
            source_tier=first.source_tier,
            tier_status=first.tier_status,
            evidence_eligible=False,
            document_sha256=first.document_sha256,
            char_start=0,
            char_end=len(text),
            context_sections=[],
        )
        setattr(summary, "is_summary", True)
        summaries.append(summary)
    return summaries


def build_summary_index(chunks: list[Chunk]) -> tuple[TfidfIndex, dict]:
    """Build the auxiliary summary index and its small, serialisable stats."""
    summaries = build_doc_summaries(chunks)
    index = TfidfIndex(summaries)
    index.is_summary_index = True
    stats = {
        "schema": SCHEMA,
        "documents": len(summaries),
        "chunks": len(summaries),
        "avg_chars": (round(sum(len(c.text) for c in summaries) / len(summaries), 1)
                      if summaries else 0),
        "heading_counts": dict(Counter(c.doc.split("/")[0] for c in summaries
                                       if "/" in c.doc).most_common(8)),
    }
    index.summary_stats = stats
    return index, stats
