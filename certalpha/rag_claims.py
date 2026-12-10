"""Read-only candidate claim table derived from retrieved evidence excerpts.

A claim row is *verbatim text* taken from a retrieved excerpt, with its document
offset and page locator.  It is deliberately marked ``NOT_CHECKED`` and
``formal_claim_support=False``: extraction is not entailment, and a retrieved
claim is not a validated claim.  Human review is required before any use as
formal theory evidence.
"""
from __future__ import annotations

import hashlib
import re

SCHEMA = "rag-claim-table/v1"
WARNING = "候选主张仅供人工核对；未做蕴含核验，不得作为正式证据。"

_SENTENCE = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]?")
_BULLET = re.compile(r"^[-*+]\s+")
_METADATA = re.compile(
    r"^(文档SHA256|权限：|范围：|出处|文档摘要|https?://|```|\||#|>)", re.I)
_METADATA_KEYS = re.compile(
    r"^\*\*(发布日期|作者|主题域|证据等级|证据级|评级|PDF|页图库|模型|"
    r"因子/特征|数据|股票池|调仓|标签|源文件|复现|URL|DOI|来源|"
    r"样本区间|频率|成本|代码版本|数据版本)\*\*\s*[:：]", re.I)
_MIN_CLAIM_CHARS = 16
_NOTE_META = re.compile(
    r"^(★|\[摘要级\])|完整官方目录|目录存|详见|参见|见附录|三点展望|"
    r"本笔记按|映射差异|归档|清单标题", re.I)
_SHORT_SIGNAL = re.compile(
    r"风险|失效|不适用|显著|收益|回撤|机制|因为|样本|区间|成本|停牌|限制|"
    r"exception|drawdown|return", re.I)
_ROLE_RULES = (
    ("FAILURE_CONDITION", r"失效|不适用|限制|风险|不足|仅在|例外|失效条件|"
                          r"caveat|limitation|fail"),
    ("METHOD_SPECIFICATION", r"公式|算子|参数|构造|rank\(|ts_\w+\(|"
                              r"method|specification|algorithm"),
    ("DATA_SCOPE", r"样本|区间|股票池|universe|sample|period|数据版本|代码版本"),
    ("EMPIRICAL_RESULT", r"显著|收益|IC|ICIR|回撤|夏普|超额|年化|"
                          r"return|drawdown|significant"),
    ("ECONOMIC_MECHANISM", r"机制|原因|因为|驱动|解释|风险溢价|"
                            r"mechanism|because|drivers?"),
)


def _role(text: str) -> str:
    for role, pattern in _ROLE_RULES:
        if re.search(pattern, text, re.I):
            return role
    return "OTHER"


def _claim_id(document_sha256: str, start: int, end: int, text: str) -> str:
    norm = re.sub(r"\s+", " ", text).strip()
    raw = f"{document_sha256}|{start}|{end}|{norm}".encode("utf-8")
    return "CLM-" + hashlib.sha256(raw).hexdigest()[:16]


def _sentences(text: str, base: int):
    for match in _SENTENCE.finditer(text or ""):
        raw = match.group(0)
        start = base + match.start()
        body = raw.strip()
        if not body:
            continue
        start += len(raw) - len(raw.lstrip())
        bullet = _BULLET.match(body)
        if bullet:
            start += bullet.end()
            body = body[bullet.end():]
        body = body.strip()
        if not body:
            continue
        yield start, start + len(body), body


def _fragments(entry: dict) -> list[dict]:
    fragments = entry.get("fragments")
    if isinstance(fragments, list) and fragments:
        return [f for f in fragments if isinstance(f, dict) and f.get("text")]
    excerpt = entry.get("excerpt") or ""
    if excerpt:
        return [{"text": excerpt, "char_start": int(entry.get("char_start") or 0)}]
    return []


def build_claim_table(packet: dict, *, max_claims: int = 100,
                      max_per_doc: int = 8) -> dict:
    """Extract candidate claims from an evidence packet, preserving offsets.

    The table contains no model paraphrase: every ``quote`` is a contiguous
    sentence from the packet excerpt.  Callers must display ``WARNING`` and keep
    ``claim_validation='NOT_CHECKED'``.
    """
    if max_claims < 1 or max_per_doc < 1:
        raise ValueError("claim limits must be positive")
    claims, seen = [], set()
    per_doc: dict[str, int] = {}
    truncated = False
    scores = [float(e.get("score") or 0.0) for e in packet.get("entries", [])]
    max_score = max(scores) if scores else 0.0
    for entry in packet.get("entries", []):
        if entry.get("retrieval_confidence") in ("exact_title","topic_title","sample_title_only"):
            continue
        for fragment in _fragments(entry):
            base = int(fragment.get("char_start", entry.get("char_start") or 0))
            for start, end, quote in _sentences(fragment.get("text", ""), base):
                norm = re.sub(r"\s+", " ", quote).strip()
                if (len(norm) < _MIN_CLAIM_CHARS or _METADATA.match(norm)
                        or _METADATA_KEYS.match(norm) or _NOTE_META.search(norm)):
                    continue
                # Short bullet fragments are usually note scaffolding.  Keep
                # them only when they carry a risk/result/scope signal.
                if len(norm) < 24 and not _SHORT_SIGNAL.search(norm):
                    continue
                key = norm.casefold()
                if key in seen:
                    continue
                seen.add(key)
                doc = entry.get("doc", "")
                if per_doc.get(doc, 0) >= max_per_doc:
                    continue
                if len(claims) >= max_claims:
                    truncated = True
                    break
                score = float(entry.get("score") or 0.0)
                page_number = fragment.get("page_number", entry.get("page_number"))
                blocking = ["claim_validation_NOT_CHECKED", "human_review_PENDING"]
                if not page_number:
                    blocking.append("page_number_missing")
                per_doc[doc] = per_doc.get(doc, 0) + 1
                claims.append({
                    "claim_id": _claim_id(entry.get("document_sha256", ""),
                                          start, end, norm),
                    "claim_text": norm,
                    "quote": quote,
                    "quote_offsets": [start, end],
                    "locator_kind": "markdown_character_offsets",
                    "claim_type": "PAPER_EXPLICIT",
                    "claim_role": _role(norm),
                    "paper_id": doc,
                    "doc": doc,
                    # The packet knows the Markdown document hash, not the PDF
                    # binary hash; never put one in the pdf_sha256 field.
                    "pdf_sha256": "",
                    "document_sha256": entry.get("document_sha256", ""),
                    "knowledge_claim_ready": False,
                    "blocking_reasons": blocking,
                    "chunk_id": entry.get("chunk_id", ""),
                    "section": entry.get("heading", ""),
                    "page_number": page_number,
                    "page_locator": fragment.get("page_locator", entry.get("page_locator", "")),
                    "page_verified": bool(fragment.get("page_verified", entry.get("page_verified", False))),
                    "retrieval_score": (round(score / max_score, 4)
                                        if max_score > 0 else 0.0),
                    "raw_retrieval_score": score,
                    "retrieval_confidence": entry.get("retrieval_confidence"),
                    "source_tier": entry.get("source_tier", ""),
                    "source_status": entry.get("source_status", ""),
                    "evidence_grade": entry.get("evidence_grade", ""),
                    "entailment_label": "NOT_CHECKED",
                    "human_review_status": "PENDING",
                    "claim_validation": "NOT_CHECKED",
                    "requires_revalidation": True,
                    "permissions": {
                        "exploratory_context": True,
                        "formal_claim_support": False,
                        "empirical_generalization": False,
                    },
                    "scope_missing": list(entry.get("scope_missing") or []),
                    "conditions_complete": bool(entry.get("conditions_complete", False)),
                    "formulas_complete": bool(entry.get("formulas_complete", False)),
                    "excerpt_truncated": bool(entry.get("truncated", False)),
                    "packet_evidence_id": entry.get("evidence_id", ""),
                })
            if truncated:
                break
        if truncated:
            break
    return {
        "schema": SCHEMA,
        "query": packet.get("query", ""),
        "corpus_version": packet.get("corpus_version", ""),
        "policy_version": packet.get("policy_version", ""),
        "claim_count": len(claims),
        "truncated": truncated,
        "warning": WARNING,
        "claims": claims,
    }


def render_claim_table(table: dict) -> str:
    lines = [f"[候选主张表：{table.get('schema', SCHEMA)}] {table.get('warning', WARNING)}",
             f"查询: {table.get('query', '')}；候选数={table.get('claim_count', 0)}"
             + ("（已截断）" if table.get("truncated") else "")]
    for claim in table.get("claims", []):
        page = claim.get("page_number")
        page_note = f"p{page}" if page else "页码未定位"
        lines.append(
            f"- [{claim['claim_id']}] {claim['doc']}::{claim['section']} ({page_note}) "
            f"| {claim['claim_role']} | {claim['claim_validation']} | "
            f"{claim['claim_text']}")
    return "\n".join(lines)
