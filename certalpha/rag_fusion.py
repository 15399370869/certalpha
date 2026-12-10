"""Query expansion and reciprocal-rank fusion for the local literature index.

The TF-IDF index uses character n-grams, so a purely Chinese query and an English
paper can describe the same mechanism without sharing a single n-gram.  This
module adds a small, curated finance lexicon and fuses the original ranking with
expanded rankings using Reciprocal Rank Fusion (RRF).

Fusion only changes *candidate discovery/order*.  The evidence packet still
applies the retrieval policy and marks every non-original variant as a weak lead;
expanded hits never become formal support.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from .kb_rag import Chunk, TfidfIndex
from .rag_policy import DEFAULT_POLICY, RetrievalPolicy

SCHEMA = "rag-fusion/v1"
RRF_K = 60
MAX_VARIANTS = 4

# Curated, bidirectional finance terms.  Keep this list small and auditable;
# it is not a general translation model and must not invent corpus facts.
_TERMS: tuple[tuple[str, str], ...] = (
    ("低波动", "low volatility"),
    ("风险中性", "risk neutral"),
    ("幸存者偏差", "survivorship bias"),
    ("遗传规划", "genetic programming"),
    ("交叉验证", "cross validation"),
    ("机器学习", "machine learning"),
    ("深度学习", "deep learning"),
    ("交易成本", "transaction cost"),
    ("最大回撤", "maximum drawdown"),
    ("信息系数", "information coefficient"),
    ("样本外", "out of sample"),
    ("波动率", "volatility"),
    ("换手率", "turnover"),
    ("流动性", "liquidity"),
    ("动量", "momentum"),
    ("反转", "reversal"),
    ("市值", "market capitalization"),
    ("价值", "value"),
    ("质量", "quality"),
    ("盈利", "profitability"),
    ("成长", "growth"),
    ("股息", "dividend"),
    ("残差", "residual"),
    ("标签", "label"),
    ("因子", "factor"),
    ("选股", "stock selection"),
    ("回测", "backtest"),
    ("止损", "stop loss"),
    ("换手", "turnover"),
    ("异象", "anomaly"),
    ("失效", "decay"),
    ("规模", "size"),
    ("波动", "volatility"),
)


def _apply(query: str, pairs: list[tuple[str, str]]) -> str:
    out = query
    for src, dst in sorted(pairs, key=lambda p: len(p[0]), reverse=True):
        if src.isascii():
            out = re.sub(re.escape(src), dst, out, flags=re.I)
        else:
            out = out.replace(src, dst)
    return out


def expand_query(query: str, *, max_variants: int = MAX_VARIANTS) -> list[str]:
    """Return the original query plus up to ``max_variants-1`` lexical variants."""
    text = (query or "").strip()
    if not text or len(text) > 200:
        return [text] if text else []
    forward = [(zh, en) for zh, en in _TERMS if zh in text]
    reverse = [(en, zh) for zh, en in _TERMS
               if len(en) >= 4 and re.search(r"(?<![a-z])" + re.escape(en) + r"(?![a-z])",
                                             text, re.I)]
    variants: list[str] = [text]
    candidates = []
    if forward:
        candidates.append(_apply(text, forward))
        for pair in forward[:2]:
            candidates.append(_apply(text, [pair]))
    if reverse:
        candidates.append(_apply(text, reverse))
        for pair in reverse[:2]:
            candidates.append(_apply(text, [pair]))
    for candidate in candidates:
        candidate = re.sub(r"\s+", " ", candidate).strip()
        if candidate and candidate.casefold() != text.casefold() and candidate not in variants:
            variants.append(candidate)
        if len(variants) >= max_variants:
            break
    return variants


@dataclass
class FusedHit:
    chunk: Chunk
    raw_score: float
    fusion_score: float
    variant: str
    via_summary: bool = False


def _rank(index: TfidfIndex, query: str, limit: int,
          policy: RetrievalPolicy) -> list[tuple[Chunk, float]]:
    try:
        ranked = index.rank_all(query)[:limit]
    except AttributeError:
        try:
            ranked = index.search(query, top_k=limit,
                                  min_score=policy.floor, rel_floor=0.0)
        except TypeError:
            ranked = index.search(query, top_k=limit)
    return [(chunk, float(score)) for chunk, score in ranked
            if policy.accepts(query, chunk.text, score)]


def fused_candidates(index: TfidfIndex, query: str, *,
                     policy: RetrievalPolicy | None = None,
                     top_k: int = 8,
                     candidate_k: int = 80,
                     summary_weight: float = 0.35,
                     rrf_k: int = RRF_K) -> list[FusedHit]:
    """Fuse original + expanded rankings and optional document summaries.

    Returns at most ``top_k`` section chunks, ordered by fused rank.  Summary
    matches only promote a document's best section; summary text itself is never
    returned as an evidence chunk.
    """
    policy = policy or DEFAULT_POLICY
    if not 1 <= top_k <= 50 or candidate_k < 0:
        raise ValueError("fusion budget outside permitted bounds")

    variants = expand_query(query)
    # Preserve the original ranking exactly.  Expansion and summaries may add
    # documents that the original query missed, but they must not demote a
    # document the unmodified query already ranked first.
    hits: list[FusedHit] = []
    seen_docs: set[str] = set()
    for rank, (chunk, score) in enumerate(_rank(index, query, candidate_k, policy)):
        if chunk.doc in seen_docs:
            continue
        seen_docs.add(chunk.doc)
        hits.append(FusedHit(chunk=chunk, raw_score=score,
                             fusion_score=round(1.0 / (rrf_k + rank + 1), 6),
                             variant=query, via_summary=False))
        if len(hits) >= top_k:
            return hits

    extras: dict[str, FusedHit] = {}
    first_by_doc: dict[str, Chunk] = {}
    for chunk in index.chunks:
        first_by_doc.setdefault(chunk.doc, chunk)

    def consider(chunk: Chunk, raw_score: float, variant: str,
                 via_summary: bool, contribution: float) -> None:
        if chunk.doc in seen_docs:
            return
        current = extras.get(chunk.doc)
        if current is not None and current.fusion_score >= contribution:
            return
        extras[chunk.doc] = FusedHit(chunk=chunk, raw_score=raw_score,
                                     fusion_score=round(contribution, 6),
                                     variant=variant, via_summary=via_summary)

    for variant in variants[1:]:
        for rank, (chunk, score) in enumerate(_rank(index, variant, candidate_k, policy)):
            consider(chunk, score, variant, False,
                     0.45 / (rrf_k + rank + 1))

    summary_index = getattr(index, "summary_index", None)
    if summary_index is not None:
        for rank, (summary, _score) in enumerate(
                _rank(summary_index, query, candidate_k, policy)):
            if summary.doc in seen_docs:
                continue
            target = extras.get(summary.doc)
            chunk = target.chunk if target is not None else first_by_doc.get(summary.doc)
            if chunk is None:
                continue
            raw_score = target.raw_score if target is not None else 0.0
            consider(chunk, raw_score, query, True,
                     summary_weight / (rrf_k + rank + 1))

    for extra in sorted(extras.values(), key=lambda hit: -hit.fusion_score):
        hits.append(extra)
        if len(hits) >= top_k:
            break
    return hits
