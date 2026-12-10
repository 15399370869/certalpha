"""Unified retrieval gate for the local literature RAG (policy v1).

Why this module exists
----------------------
`kb_rag.TfidfIndex.search` used a single absolute cut-off (1.5).  Character
n-gram TF-IDF scores are not comparable across query scripts: on the current
338-document corpus real Chinese queries score 3.4-4.8 while real English
queries score 0.6-1.1, so the same cut-off silently rejects every English
query and accepts some Chinese nonsense.  `finance_rag` meanwhile used 0.18
for the same corpus, so two call paths disagreed about what "evidence" means.

This policy keeps one source of truth.  It combines three independent signals:

1. an absolute floor (0.18) that rejects queries with no lexical overlap;
2. a script-aware strong-score cut (CJK 3.0 / Latin 0.6);
3. a verbatim-span requirement (>=4 CJK chars or >=5 Latin chars shared with
   the chunk) as the cheaper alternative for short queries.

A z-score against the query's own score distribution is also recorded.  It is
reported for calibration but is *not* used as a hard gate: on this corpus
nonsense queries can also produce high z-scores, because z only measures
"stands out from the background", not "answers the query".

The constants are a reproducible baseline, not a claim of optimality.  Use
`scripts/rag_eval.py` on a human-labelled query set before changing them, and
record the corpus version alongside any result.

Governance: a retrieval hit is an exploratory lead.  This module never grants
formal-claim support; that remains with knowledge_model and the evidence gates.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

SCHEMA = "rag-policy/v1"

STRONG = "strong"
WEAK = "weak"
NONE = "none"

_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_LATIN = re.compile(r"[A-Za-z]")
_WS = re.compile(r"\s+")


def query_script(query: str) -> str:
    """Return 'cjk' when the query contains CJK, else 'latin'."""
    return "cjk" if _CJK.search(query or "") else "latin"


def _normalise(text: str) -> str:
    return _WS.sub(" ", (text or "").lower()).strip()


def has_shared_span(query: str, text: str, width: int) -> bool:
    """True when a verbatim query substring of *width* chars occurs in *text*.

    This is deliberately a boolean test rather than a longest-common-substring
    computation: the gate only needs to know whether the minimum span exists,
    and `str.__contains__` keeps the cost negligible for every candidate.
    """
    if width <= 0:
        return False
    q = _normalise(query)
    t = _normalise(text)
    if len(q) < width or len(t) < width:
        return False
    for start in range(len(q) - width + 1):
        if q[start:start + width] in t:
            return True
    return False


@dataclass(frozen=True)
class RetrievalPolicy:
    """Serialisable retrieval gate.  Defaults are the calibrated baseline."""

    schema: str = SCHEMA
    floor: float = 0.18                    # no lexical overlap -> reject
    rel_floor: float = 0.5                 # drop far-below-top tail
    cjk_strong_score: float = 3.0
    cjk_strong_score_with_span: float = 1.5
    cjk_span_width: int = 4
    latin_strong_score: float = 0.6
    latin_strong_score_with_span: float = 0.4
    latin_span_width: int = 5
    z_report_only: float = 6.0             # recorded, never a hard gate
    include_weak: bool = False             # weak leads stay out of prompts

    # ------------------------------------------------------------------
    def classify(self, query: str, text: str, score: float,
                 z: float | None = None) -> str:
        """Return STRONG / WEAK / NONE for one candidate chunk."""
        try:
            score = float(score)
        except (TypeError, ValueError):
            return NONE
        if score < self.floor:
            return NONE
        script = query_script(query)
        if script == "cjk":
            if score >= self.cjk_strong_score:
                return STRONG
            if (score >= self.cjk_strong_score_with_span
                    and has_shared_span(query, text, self.cjk_span_width)):
                return STRONG
        else:
            if score >= self.latin_strong_score:
                return STRONG
            if (score >= self.latin_strong_score_with_span
                    and has_shared_span(query, text, self.latin_span_width)):
                return STRONG
        return WEAK

    def accepts(self, query: str, text: str, score: float,
                z: float | None = None) -> bool:
        verdict = self.classify(query, text, score, z)
        return verdict == STRONG or (verdict == WEAK and self.include_weak)

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_POLICY = RetrievalPolicy()
