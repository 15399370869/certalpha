"""PIT-aware retrieval adapter for Finance RAG — wraps kb_rag.TfidfIndex
with strict PIT (Point-in-Time) temporal safety.

Architecture (v3.2 — Codex-verified):
  1. Pre-filter chunks by PIT BEFORE building any index.
  2. doc_filter (access/authorization) applied BEFORE index construction
     so unauthorized high-scoring docs cannot consume top-k slots.
  3. available_at is the SOLE PIT authority — UNKNOWN/unparseable → excluded.
  4. published_at/effective_at: additional gates (if known and after as_of → excluded;
     canNOT substitute for missing available_at).
  5. source_sha256 must match between FinanceDocument and Chunk; non-matching → excluded.
     If either is UNKNOWN → excluded (cannot verify).
  6. Datetime comparisons use Python's datetime.fromisoformat with proper timezone
     handling. Both sides must have the same tz-awareness (both naive or both aware
     with offsets) — mismatched awareness → excluded (fail-closed).
  7. Date-only available_at is INSUFFICIENT for same-day intraday as_of queries:
     if as_of has intraday precision (hour≠0 or minute≠0 or timezone present),
     doc available_at must ALSO have intraday precision.
  8. as_of=UNKNOWN → default REJECTS all (requires explicit exploration_mode=True
     in constructor). Exploration mode is NEVER usable for historical conclusions.
  9. Production thresholds are passed through, never overridden to 0.
 10. PIT_MODE config controls zero-result diagnostic detail:
     - "strict" (default): standard behavior, no diagnostic docs leaked.
     - "diagnostic": zero results include per-doc breakdown in diagnostics.
 11. correlation_id enables cross-layer traceability from web request
     through evidence rendering.
"""
from __future__ import annotations

import time
from collections import OrderedDict
from threading import RLock
import uuid as _uuid_mod
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone, date
from typing import Any, Callable

from .finance_rag import (
    UNKNOWN,
    FinanceDocument,
    TimestampSet,
    _date_le,
    _parse_date,
    filter_by_as_of,
    adapt_chunk_to_finance_doc,
)
from .kb_rag import Chunk, TfidfIndex


# ── Configuration ─────────────────────────────────────────────────────────


PIT_MODE_DIAGNOSTIC = "diagnostic"  # Zero results include per-doc breakdown
PIT_MODE_STRICT = "strict"         # Default: standard behavior
_VALID_PIT_MODES = (PIT_MODE_DIAGNOSTIC, PIT_MODE_STRICT)


# ── Timezone-aware datetime parsing ──────────────────────────────────────


def _parse_datetime(dt_str: str) -> tuple | None:
    """Parse ISO-8601 datetime string to a validated tuple.

    Returns (dt_obj, raw_time_str) where dt_obj is a Python datetime (tz-aware
    or naive) or date object (for date-only strings), or None on failure.

    raw_time_str is the original time+tz portion (e.g. "T09:30:00+08:00")
    or None for date-only.

    Accepts:
      - YYYY-MM-DD  → returns date object
      - YYYY-MM-DDTHH:MM, YYYY-MM-DDTHH:MM:SS±HH:MM, Z, etc. → datetime
    Rejects UNKNOWN, unparseable, and invalid calendar dates (e.g. Feb 30).
    """
    if dt_str is None or dt_str == UNKNOWN or not isinstance(dt_str, str):
        return None
    cleaned = dt_str.strip()
    if not cleaned:
        return None

    try:
        dt = datetime.fromisoformat(cleaned)
    except (ValueError, TypeError):
        return None

    # Validate that this is a real calendar date — fromisoformat doesn't reject
    # month=13 or day=32, but timedelta math and strftime would explode.
    # We do a roundtrip check on the date portion.
    try:
        _ = dt.timetuple()  # raises on overflow like month=13
    except (ValueError, OverflowError):
        return None

    # Detect whether original had time components — fromisoformat returns datetime
    # even for "YYYY-MM-DD", so check the raw string for a T/space separator.
    has_time = "T" in cleaned or " " in cleaned[10:]  # space after position 10 = date part

    # Extract raw_time
    raw_time: str | None = None
    if has_time:
        # Find where the time part starts
        t_pos = cleaned.find("T")
        if t_pos == -1:
            t_pos = cleaned.find(" ")
        if t_pos >= 0:
            raw_time = cleaned[t_pos:]

    return (dt, raw_time)


def _to_utc_naive(dt: datetime) -> datetime:
    """Convert a tz-aware datetime to UTC then strip tzinfo for comparison."""
    if dt.tzinfo is not None:
        utc_dt = dt.astimezone(timezone.utc)
        return utc_dt.replace(tzinfo=None)
    return dt


def _as_of_has_intraday_precision(as_of_tuple: tuple | None) -> bool:
    """True when as_of carries hour/minute/second (T00:00:00 counts)."""
    if as_of_tuple is None:
        return False
    dt, raw_time = as_of_tuple
    return raw_time is not None


def _datetime_le(
    as_of_tuple: tuple | None,
    doc_tuple: tuple | None,
) -> bool | None:
    """Compare doc against as_of for temporal ordering.

    Returns:
      True   → doc is strictly AFTER as_of (temporal leak)
      False  → doc is at or before as_of (safe)
      None   → cannot compare — caller MUST exclude (fail-closed)

    Rules:
      - Both must be parsed (non-None).
      - Both must have same tz-awareness:
        * Both naive → compare (doc_naive > as_of_naive)
        * Both aware → convert to UTC → compare
        * Mismatched → return None (fail-closed)
      - Date-only vs date-only: simple comparison.
      - Date-only vs datetime (either side): can't compare time → return None.
    """
    if as_of_tuple is None or doc_tuple is None:
        return None

    as_of_dt, as_of_raw = as_of_tuple
    doc_dt, doc_raw = doc_tuple

    as_of_is_time = as_of_raw is not None
    doc_is_time = doc_raw is not None

    # If one is date-only and the other has time → can't compare time components
    if as_of_is_time != doc_is_time:
        return None

    if not as_of_is_time and not doc_is_time:
        # Both are date objects
        return doc_dt > as_of_dt  # type: ignore[operator]

    # Both are datetime objects
    as_of_tz = as_of_dt.tzinfo  # type: ignore[union-attr]
    doc_tz = doc_dt.tzinfo  # type: ignore[union-attr]

    if (as_of_tz is None) != (doc_tz is None):
        # Mismatched awareness → can't compare
        return None

    if as_of_tz is not None and doc_tz is not None:
        # Both tz-aware → convert to UTC naive
        return _to_utc_naive(as_of_dt) < _to_utc_naive(doc_dt)  # type: ignore[arg-type]

    # Both naive → direct comparison
    return as_of_dt < doc_dt  # type: ignore[operator]


# ── Diagnostics ──────────────────────────────────────────────────────────


@dataclass
class RetrievalDiagnostics:
    """Stage-level counters for every retrieval — recorded, never used for routing.
    
    v3.2: Added correlation_id, pit_mode, per-doc exclusion_breakdown,
          and diagnostic_summary for rich zero-result explanations.
    """
    total_chunks: int = 0
    pit_filter_pre_count: int = 0
    pit_filter_available_at_unknown: int = 0
    pit_filter_available_at_future: int = 0
    pit_filter_pub_eff_future: int = 0
    pit_filter_no_doc_map: int = 0
    pit_filter_no_sha256: int = 0
    pit_filter_sha_mismatch: int = 0
    pit_filter_intraday_mismatch: int = 0
    pit_filter_tz_mismatch: int = 0
    doc_filter_removed: int = 0
    restricted_index_size: int = 0
    candidate_k: int = 0
    threshold_abs_removed: int = 0
    threshold_rel_removed: int = 0
    dedup_removed: int = 0
    final_candidates: int = 0
    zero_reason: str = ""
    exploration_mode: bool = False
    latency_pit_filter_ms: float = 0.0
    latency_search_ms: float = 0.0
    latency_threshold_ms: float = 0.0

    # ── v3.2 new fields ─────────────────────────────────────────────────
    correlation_id: str = ""                     # Cross-layer trace ID
    pit_mode: str = PIT_MODE_STRICT              # Active PIT mode

    exclusion_breakdown: dict[str, int] = field(  # Per-category counts
        default_factory=lambda: {"available_at_unknown": 0, "available_at_future": 0,
                                 "pub_eff_future": 0, "no_doc_map": 0,
                                 "no_sha256": 0, "sha_mismatch": 0,
                                 "intraday_mismatch": 0, "tz_mismatch": 0,
                                 "doc_filter": 0})

    sample_excluded_docs: list[dict] = field(     # Sample docs by exclusion reason
        default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in self.__dataclass_fields__.values()}

    def diagnostic_summary(self) -> str:
        """Human-readable summary of PIT filter results."""
        if self.final_candidates > 0:
            return (
                f"PIT filter passed {self.final_candidates}/{self.total_chunks} chunks"
                f" ({self.pit_filter_pre_count} excluded)")
        reasons = []
        if self.pit_filter_available_at_unknown:
            reasons.append(f"{self.pit_filter_available_at_unknown} available_at=UNKNOWN")
        if self.pit_filter_available_at_future:
            reasons.append(f"{self.pit_filter_available_at_future} available_at after as_of")
        if self.pit_filter_pub_eff_future:
            reasons.append(f"{self.pit_filter_pub_eff_future} pub/eff after as_of")
        if self.pit_filter_no_doc_map:
            reasons.append(f"{self.pit_filter_no_doc_map} no doc mapping")
        if self.pit_filter_no_sha256:
            reasons.append(f"{self.pit_filter_no_sha256} no SHA256")
        if self.pit_filter_sha_mismatch:
            reasons.append(f"{self.pit_filter_sha_mismatch} SHA256 mismatch")
        if self.pit_filter_intraday_mismatch:
            reasons.append(f"{self.pit_filter_intraday_mismatch} intraday mismatch")
        if self.pit_filter_tz_mismatch:
            reasons.append(f"{self.pit_filter_tz_mismatch} TZ mismatch")
        if self.doc_filter_removed:
            reasons.append(f"{self.doc_filter_removed} doc_filter excluded")
        base = f"All {self.total_chunks} chunks filtered by PIT: "
        if reasons:
            return base + "; ".join(reasons)
        if self.zero_reason:
            return base + self.zero_reason
        return base + "reason unspecified"


# ── PIT pre-filter ───────────────────────────────────────────────────────


def _collect_pit_clean_chunks(
    chunks: list[Chunk],
    as_of: str,
    fin_docs_map: dict[str, FinanceDocument],
    doc_filter: Callable[[str], bool] | None = None,
    *,
    pit_mode: str = PIT_MODE_STRICT,
    correlation_id: str = "",
) -> tuple[list[Chunk], RetrievalDiagnostics, str]:
    """Pre-filter chunks by PIT and access control before any indexing/scoring.

    PIT rules:
      - available_at is the SOLE temporal authority:
        * UNKNOWN → excluded
        * Unparseable → excluded
        * After as_of → excluded
      - published_at / effective_at: additional gates only;
        canNOT substitute for missing available_at.
      - source_sha256 must EXACTLY match between FinanceDocument.content_sha256
        and Chunk.document_sha256. Non-match → excluded.
        UNKNOWN on either side → excluded.
      - Both datetime tuples must have same tz-awareness; mismatched → excluded
        (fail-closed).
      - Date-only available_at is INSUFFICIENT for intraday as_of queries.
      - doc_filter applied here, BEFORE index construction.

    v3.2:
      - pit_mode="diagnostic" captures sample_excluded_docs when zero results.
      - correlation_id tracked through diagnostics for cross-layer audit.

    Returns:
      (clean_chunks, diagnostics, zero_reason)
    """
    diag = RetrievalDiagnostics()
    if correlation_id:
        diag.correlation_id = correlation_id
    diag.pit_mode = pit_mode

    if as_of == UNKNOWN:
        diag.zero_reason = (
            "as_of=UNKNOWN: historical/time-sensitive query requires explicit "
            "as_of or explicit exploration_mode=True. Zero PIT-clean chunks."
        )
        return [], diag, diag.zero_reason

    as_of_tuple = _parse_datetime(as_of)
    if as_of_tuple is None:
        diag.zero_reason = f"Unparseable as_of={as_of!r}; zero PIT-clean chunks"
        return [], diag, diag.zero_reason

    as_of_has_intraday = _as_of_has_intraday_precision(as_of_tuple)

    clean: list[Chunk] = []
    removed_avail_unknown = 0
    removed_avail_future = 0
    removed_pub_eff_future = 0
    removed_no_doc = 0
    removed_no_sha = 0
    removed_sha_mismatch = 0
    removed_intraday_mismatch = 0
    removed_tz_mismatch = 0
    removed_doc_filter = 0

    # Track samples per reason for diagnostic mode (max 2 per category)
    samples: dict[str, list[dict]] = {}
    _MAX_SAMPLES_PER_REASON = 2
    capture_samples = pit_mode == PIT_MODE_DIAGNOSTIC
    if capture_samples:
        for k in ("available_at_unknown", "available_at_future",
                  "pub_eff_future", "no_doc_map", "no_sha256",
                  "sha_mismatch", "intraday_mismatch", "tz_mismatch",
                  "doc_filter"):
            samples[k] = []

    for chunk in chunks:
        # ── Access / Authorization filter (before PIT, before index) ──
        if doc_filter is not None and not doc_filter(chunk.doc):
            removed_doc_filter += 1
            if capture_samples and len(samples["doc_filter"]) < _MAX_SAMPLES_PER_REASON:
                samples["doc_filter"].append(
                    {"doc": chunk.doc, "heading": chunk.heading,
                     "reason": "doc_filter rejected"})
            continue

        fd = fin_docs_map.get(chunk.doc)
        if fd is None:
            removed_no_doc += 1
            if capture_samples and len(samples["no_doc_map"]) < _MAX_SAMPLES_PER_REASON:
                samples["no_doc_map"].append(
                    {"doc": chunk.doc, "heading": chunk.heading,
                     "reason": "no FinanceDocument mapping"})
            continue

        # ── Source hash: mutual binding check ──
        fd_sha = fd.content_sha256 if fd.content_sha256 else UNKNOWN
        chunk_sha = chunk.document_sha256 if chunk.document_sha256 else UNKNOWN
        if fd_sha == UNKNOWN or chunk_sha == UNKNOWN:
            removed_no_sha += 1
            if capture_samples and len(samples["no_sha256"]) < _MAX_SAMPLES_PER_REASON:
                samples["no_sha256"].append(
                    {"doc": chunk.doc, "heading": chunk.heading,
                     "reason": "SHA256 missing"})
            continue
        if fd_sha != chunk_sha:
            removed_sha_mismatch += 1
            if capture_samples and len(samples["sha_mismatch"]) < _MAX_SAMPLES_PER_REASON:
                samples["sha_mismatch"].append(
                    {"doc": chunk.doc, "heading": chunk.heading,
                     "reason": "SHA256 mismatch between FinanceDocument and Chunk"})
            continue

        ts = fd.timestamps

        # ── available_at: SOLE authority ──
        avail_str = getattr(ts, 'available_at', UNKNOWN)
        if avail_str == UNKNOWN:
            removed_avail_unknown += 1
            if capture_samples and len(samples["available_at_unknown"]) < _MAX_SAMPLES_PER_REASON:
                samples["available_at_unknown"].append(
                    {"doc": chunk.doc, "heading": chunk.heading,
                     "reason": "available_at=UNKNOWN",
                     "published_at": getattr(ts, 'published_at', UNKNOWN)})
            continue
        avail_tuple = _parse_datetime(avail_str)
        if avail_tuple is None:
            removed_avail_unknown += 1
            if capture_samples and len(samples["available_at_unknown"]) < _MAX_SAMPLES_PER_REASON:
                samples["available_at_unknown"].append(
                    {"doc": chunk.doc, "heading": chunk.heading,
                     "reason": "available_at unparseable",
                     "available_at_raw": avail_str})
            continue

        # If as_of has intraday precision, doc MUST also have it
        if as_of_has_intraday and not _as_of_has_intraday_precision(avail_tuple):
            removed_intraday_mismatch += 1
            if capture_samples and len(samples["intraday_mismatch"]) < _MAX_SAMPLES_PER_REASON:
                samples["intraday_mismatch"].append(
                    {"doc": chunk.doc, "heading": chunk.heading,
                     "reason": "as_of has intraday but available_at is date-only",
                     "available_at": avail_str})
            continue

        # Time comparison — returns None on incomparable (fail-closed)
        cmp = _datetime_le(as_of_tuple, avail_tuple)
        if cmp is None:
            removed_tz_mismatch += 1
            if capture_samples and len(samples["tz_mismatch"]) < _MAX_SAMPLES_PER_REASON:
                samples["tz_mismatch"].append(
                    {"doc": chunk.doc, "heading": chunk.heading,
                     "reason": "timezone awareness mismatch"})
            continue

        if cmp:
            # available_at after as_of → future leak
            removed_avail_future += 1
            if capture_samples and len(samples["available_at_future"]) < _MAX_SAMPLES_PER_REASON:
                samples["available_at_future"].append(
                    {"doc": chunk.doc, "heading": chunk.heading,
                     "reason": "available_at after as_of",
                     "available_at": avail_str,
                     "as_of": as_of})
            continue

        # ── published_at / effective_at: additional gates only ──
        pub_eff_rejected = False
        for ts_field in ("published_at", "effective_at"):
            val = getattr(ts, ts_field, UNKNOWN)
            if val == UNKNOWN:
                continue
            dt = _parse_datetime(val)
            if dt is None:
                continue
            cmp2 = _datetime_le(as_of_tuple, dt)
            if cmp2 is None:
                removed_tz_mismatch += 1
                if capture_samples and len(samples["tz_mismatch"]) < _MAX_SAMPLES_PER_REASON:
                    samples["tz_mismatch"].append(
                        {"doc": chunk.doc, "heading": chunk.heading,
                         "reason": f"timezone mismatch in {ts_field}"})
                pub_eff_rejected = True
                break
            if cmp2:
                pub_eff_rejected = True
                if capture_samples and len(samples["pub_eff_future"]) < _MAX_SAMPLES_PER_REASON:
                    samples["pub_eff_future"].append(
                        {"doc": chunk.doc, "heading": chunk.heading,
                         "reason": f"{ts_field} after as_of",
                         "value": val})
                break

        if pub_eff_rejected:
            removed_pub_eff_future += 1
            continue

        clean.append(chunk)

    # Update diagnostics
    diag.total_chunks = len(chunks)
    removed_total = (
        removed_avail_unknown + removed_avail_future +
        removed_pub_eff_future + removed_no_doc +
        removed_no_sha + removed_sha_mismatch +
        removed_intraday_mismatch + removed_tz_mismatch +
        removed_doc_filter
    )
    diag.pit_filter_pre_count = removed_total
    diag.pit_filter_available_at_unknown = removed_avail_unknown
    diag.pit_filter_available_at_future = removed_avail_future
    diag.pit_filter_pub_eff_future = removed_pub_eff_future
    diag.pit_filter_no_doc_map = removed_no_doc
    diag.pit_filter_no_sha256 = removed_no_sha + removed_sha_mismatch
    diag.pit_filter_sha_mismatch = removed_sha_mismatch
    diag.pit_filter_intraday_mismatch = removed_intraday_mismatch
    diag.pit_filter_tz_mismatch = removed_tz_mismatch
    diag.doc_filter_removed = removed_doc_filter

    # v3.2: populate exclusion_breakdown and sample_excluded_docs
    diag.exclusion_breakdown = {
        "available_at_unknown": removed_avail_unknown,
        "available_at_future": removed_avail_future,
        "pub_eff_future": removed_pub_eff_future,
        "no_doc_map": removed_no_doc,
        "no_sha256": removed_no_sha,
        "sha_mismatch": removed_sha_mismatch,
        "intraday_mismatch": removed_intraday_mismatch,
        "tz_mismatch": removed_tz_mismatch,
        "doc_filter": removed_doc_filter,
    }
    if capture_samples:
        flat: list[dict] = []
        for reason_list in samples.values():
            flat.extend(reason_list)
        diag.sample_excluded_docs = flat[:_MAX_SAMPLES_PER_REASON * 5]

    if not clean:
        reasons = []
        if removed_avail_unknown:
            reasons.append(f"{removed_avail_unknown} available_at UNKNOWN/unparseable")
        if removed_avail_future:
            reasons.append(f"{removed_avail_future} available_at after as_of")
        if removed_pub_eff_future:
            reasons.append(f"{removed_pub_eff_future} published/effective after as_of")
        if removed_no_doc:
            reasons.append(f"{removed_no_doc} no doc mapping")
        if removed_no_sha:
            reasons.append(f"{removed_no_sha} no source_sha256")
        if removed_sha_mismatch:
            reasons.append(f"{removed_sha_mismatch} sha256 mismatch")
        if removed_intraday_mismatch:
            reasons.append(f"{removed_intraday_mismatch} intraday precision mismatch")
        if removed_tz_mismatch:
            reasons.append(f"{removed_tz_mismatch} timezone awareness mismatch")
        if removed_doc_filter:
            reasons.append(f"{removed_doc_filter} doc_filter excluded")
        diag.zero_reason = "All PIT-filtered: " + "; ".join(reasons) if reasons else "All PIT-filtered"

    return clean, diag, ""


def _build_fin_docs_map(
    chunks: list[Chunk],
    fin_docs: list[FinanceDocument] | None = None,
    content_sha256_map: dict[str, str] | None = None,
) -> dict[str, FinanceDocument]:
    """Build doc_id → FinanceDocument mapping from fin_docs or from chunks directly.

    When fin_docs is not provided, adapts each chunk on the fly
    (with UNKNOWN timestamps — PIT filter will exclude everything because
     available_at is UNKNOWN).
    """
    fin_docs_map: dict[str, FinanceDocument] = {}

    if fin_docs:
        for fd in fin_docs:
            fin_docs_map[fd.doc_id] = fd

    # Also populate from chunks for any doc not in fin_docs
    for chunk in chunks:
        if chunk.doc not in fin_docs_map:
            sha256 = (content_sha256_map or {}).get(chunk.doc, chunk.document_sha256 or UNKNOWN)
            fin_docs_map[chunk.doc] = adapt_chunk_to_finance_doc(
                chunk, content_sha256=sha256, source_path=chunk.doc,
            )

    return fin_docs_map


# ── PIT-aware adapter ───────────────────────────────────────────────────


class RestrictedIndexCache:
    """Owned by one validated corpus snapshot. Never cache eligibility decisions."""

    def __init__(self):
        self._indexes = OrderedDict()
        self._lock = RLock()

    def get(self, as_of, approved):
        key = (as_of, tuple((c.chunk_id, c.document_sha256, c.doc, c.text) for c in approved))
        with self._lock:
            if key not in self._indexes:
                self._indexes[key] = TfidfIndex(approved)
                if len(self._indexes) > 3:
                    self._indexes.popitem(last=False)
            self._indexes.move_to_end(key)
            return self._indexes[key]


class FinanceRetrievalAdapter:
    """PIT-secured retrieval adapter over TfidfIndex.

    Architecture (v3.2 — Codex-verified):
      1. Pre-filter chunks by PIT + doc_filter BEFORE building index.
      2. Build or reuse TfidfIndex from PIT-clean, access-approved chunks only.
      3. Search restricted index.
      4. available_at is SOLE PIT authority; UNKNOWN/unparseable → excluded.
      5. published_at/effective_at: additional gates (canNOT substitute).
      6. source_sha256 must EXACTLY match between FD and Chunk.
      7. Python datetime.fromisoformat for proper tz handling.
      8. as_of=UNKNOWN → default REJECTS all (use exploration_mode=True).
      9. Production thresholds passed through, never overridden.
     10. pit_mode controls diagnostic detail:
         - "strict" (default): standard behavior.
         - "diagnostic": zero results include sample_excluded_docs.
     11. correlation_id enables cross-layer traceability.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        *,
        fin_docs: list[FinanceDocument] | None = None,
        content_sha256_map: dict[str, str] | None = None,
        exploration_mode: bool = False,
        pit_mode: str = PIT_MODE_STRICT,
        restricted_cache: RestrictedIndexCache | None = None,
    ):
        if pit_mode not in _VALID_PIT_MODES:
            raise ValueError(f"Invalid pit_mode={pit_mode!r}; expected one of {_VALID_PIT_MODES}")
        self._chunks = chunks
        self._content_sha256_map = content_sha256_map or {}
        self._fin_docs_map = _build_fin_docs_map(chunks, fin_docs, content_sha256_map)
        self._exploration_enabled = exploration_mode
        self._pit_mode = pit_mode
        self.restricted_cache = restricted_cache or RestrictedIndexCache()

    @property
    def exploration_mode(self) -> bool:
        return self._exploration_enabled

    @property
    def pit_mode(self) -> str:
        return self._pit_mode

    def eligible_chunks(self, as_of, doc_filter=None, correlation_id=""):
        """Shared pre-filter for lexical search and structured historical lookups."""
        return _collect_pit_clean_chunks(self._chunks, as_of, self._fin_docs_map,
            doc_filter=doc_filter, pit_mode=self._pit_mode, correlation_id=correlation_id)

    def search(
        self,
        query: str,
        *,
        display_k: int = 4,
        candidate_k: int = 100,
        min_score: float = 1.5,
        rel_floor: float = 0.3,
        as_of: str = UNKNOWN,
        doc_filter: Callable[[str], bool] | None = None,
        correlation_id: str = "",
        literal_match: Callable[[Chunk], int] | None = None,
    ) -> tuple[list[tuple[Chunk, float]], RetrievalDiagnostics]:
        """PIT-secured search with pre-filter index and pre-index doc_filter.

        Stage 1: PIT pre-filter + doc_filter.
        Stage 2: Build restricted TfidfIndex.
        Stage 3: Search + threshold.
        Stage 4: Dedup + display_k.

        as_of=UNKNOWN + exploration mode disabled → returns empty.
        as_of=UNKNOWN + exploration mode enabled → full index.

        v3.2:
          - correlation_id passed through diagnostics for traceability.
          - pit_mode controls sample_excluded_docs detail.
        """
        # ── Stage 1: PIT pre-filter + doc_filter ──
        t0 = time.perf_counter()
        pit_clean, diag, zero_reason = self.eligible_chunks(as_of, doc_filter, correlation_id)
        diag.latency_pit_filter_ms = round((time.perf_counter() - t0) * 1000, 3)

        # Handle as_of=UNKNOWN exploration mode
        if as_of == UNKNOWN:
            if self._exploration_enabled:
                diag.exploration_mode = True
                diag.pit_filter_pre_count = 0
                # In exploration mode, still apply doc_filter
                if doc_filter:
                    pit_clean = [c for c in self._chunks if doc_filter(c.doc)]
                else:
                    pit_clean = self._chunks
                diag.zero_reason = ""
            else:
                if not diag.zero_reason:
                    diag.zero_reason = (
                        "as_of=UNKNOWN with exploration_mode=False. "
                        "Set exploration_mode=True in adapter to allow time-agnostic queries."
                    )
                return [], diag

        if not pit_clean:
            return [], diag
        literal_ranks = ({c.chunk_id: rank for c in pit_clean if (rank := literal_match(c))}
                         if literal_match else {})

        # ── Stage 2: Build restricted index from PIT-clean, access-approved chunks ──
        diag.restricted_index_size = len(pit_clean)
        restricted_index = self.restricted_cache.get(as_of, pit_clean)

        # ── Stage 3: Search restricted index ──
        t1 = time.perf_counter()
        if candidate_k < 1:
            candidate_k = 1

        hits_raw = list(restricted_index.search(
            query, top_k=candidate_k,
            min_score=-1.0, rel_floor=0.0,
        ))
        # Re-check against caller's thresholds
        hits_thresholded: list[tuple[Chunk, float]] = []
        top_score = hits_raw[0][1] if hits_raw else 0.0
        abs_removed = 0
        rel_removed = 0
        for chunk, sc in hits_raw:
            below_abs = sc < min_score
            below_rel = sc < top_score * rel_floor
            literal = chunk.chunk_id in literal_ranks
            if below_abs and not literal:
                abs_removed += 1
            if below_rel and not literal:
                rel_removed += 1
            if (not below_abs and not below_rel) or literal:
                hits_thresholded.append((chunk, sc))

        diag.candidate_k = len(hits_raw)
        diag.threshold_abs_removed = abs_removed
        diag.threshold_rel_removed = rel_removed
        diag.latency_search_ms = round((time.perf_counter() - t1) * 1000, 3)

        if not hits_thresholded:
            if hits_raw:
                diag.zero_reason = (
                    f"All {len(hits_raw)} candidates from restricted index below thresholds "
                    f"(min_score={min_score}, rel_floor={rel_floor})"
                )
            else:
                diag.zero_reason = "No candidates from restricted index (zero TF-IDF overlap)"
            return [], diag

        # ── Stage 4: doc-dedup + display_k ──
        # doc_filter already applied in Stage 1, so no need here.
        t2 = time.perf_counter()
        dedup_removed = 0
        seen_docs: set[str] = set()
        final_hits: list[tuple[Chunk, float]] = []
        # Only PIT-clean chunks reached this list. Complete-title lookups
        # precede lexical hits, preserving real lexical scores and normal order.
        if literal_ranks:
            hits_thresholded.sort(key=lambda hit: -literal_ranks.get(hit[0].chunk_id, 0))
        for chunk, sc in hits_thresholded:
            if chunk.doc in seen_docs:
                dedup_removed += 1
                continue
            seen_docs.add(chunk.doc)
            final_hits.append((chunk, sc))
            if len(final_hits) >= display_k:
                break

        diag.dedup_removed = dedup_removed
        diag.final_candidates = len(final_hits)
        diag.latency_threshold_ms = round((time.perf_counter() - t2) * 1000, 3)

        return final_hits, diag
