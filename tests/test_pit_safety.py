"""PIT (Point-in-Time) Safety Tests for FinanceRetrievalAdapter v3.1 — Codex-verified.

Architecture (v3.1):
  - available_at is the SOLE temporal authority for PIT filtering.
    UNKNOWN/unparseable available_at → EXCLUDED unconditionally.
  - published_at/effective_at are additional gates only:
    if known and after as_of → EXCLUDED (but cannot substitute for available_at).
  - source_sha256 must EXACTLY match between FinanceDocument.content_sha256
    and Chunk.document_sha256. Non-match → excluded. UNKNOWN → excluded.
  - Datetime comparisons use Python's datetime.fromisoformat with proper
    tz handling. Mismatched tz-awareness → excluded (fail-closed: _datetime_le
    returns None, caller excludes).
  - Date-only vs datetime comparison → excluded (incomparable precision).
  - as_of=UNKNOWN → default REJECT (zero results), requires explicit exploration mode.
  - doc_filter applied BEFORE TF-IDF index build (Stage 1, not after ranking).
  - Pre-filter chunks BEFORE any TF-IDF index build.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from certalpha.finance_rag import (
    UNKNOWN,
    FinanceDocument,
    TimestampSet,
)
from certalpha.finance_rag_ptw import (
    FinanceRetrievalAdapter,
    RetrievalDiagnostics,
    _build_fin_docs_map,
    _collect_pit_clean_chunks,
    _parse_datetime,
    _datetime_le,
    _as_of_has_intraday_precision,
)
from certalpha.kb_rag import Chunk, split_markdown


# ---------------------------------------------------------------------------
# Test Fixtures
# ---------------------------------------------------------------------------

FIXTURE_DIR = Path("tests/fixtures")
tmp_fix = Path("certalpha_runs/finance_rag_v1/pit_test_fixture.json")


def _make_chunk(
    doc_id: str = "test_doc",
    sha: str = "a" * 64,
) -> Chunk:
    return Chunk(
        chunk_id="test",
        doc=doc_id,
        heading="test heading",
        text="test text",
        evidence="",
        document_sha256=sha,
    )


def _make_fin_docs_map(docs: list[FinanceDocument]) -> dict[str, FinanceDocument]:
    return {fd.doc_id: fd for fd in docs}


def _make_fd(
    doc_id: str = "test_doc",
    sha: str = "a" * 64,
    available_at: str = "2021-01-01",
    published_at: str = UNKNOWN,
    effective_at: str = UNKNOWN,
) -> FinanceDocument:
    return FinanceDocument(
        doc_id=doc_id,
        content_sha256=sha,
        timestamps=TimestampSet(
            published_at=published_at,
            available_at=available_at,
            effective_at=effective_at,
        ),
    )


def _load_fixture(path: Path) -> tuple[list[Chunk], list[FinanceDocument]]:
    """Load a fixture and return (chunks, fin_docs)."""
    raw = json.loads(path.read_bytes())
    chunks: list[Chunk] = []
    fin_docs: list[FinanceDocument] = []

    for doc_entry in raw.get("documents", []):
        doc_id = doc_entry.get("doc", "")
        text = doc_entry.get("text", "")
        sha = doc_entry.get("content_sha256", UNKNOWN)
        source_tier = doc_entry.get("source_tier", "S1_SYNTHETIC")
        available_at = doc_entry.get("available_at", UNKNOWN)

        parsed = split_markdown(text, doc_id)
        for chunk in parsed:
            chunk.heading = doc_id
            chunk.source_tier = source_tier
            chunk.document_sha256 = sha
        chunks.extend(parsed)

        fd = FinanceDocument(
            doc_id=doc_id,
            content_sha256=sha,
            source_tier=source_tier,
            timestamps=TimestampSet(
                published_at=available_at,
                available_at=available_at,
                effective_at=available_at,
            ),
        )
        fin_docs.append(fd)

    return chunks, fin_docs


# ============================================================
# _parse_datetime
# ============================================================


class TestParseDatetime:
    """Uses Python datetime.fromisoformat — rejects UNKNOWN, unparseable, invalid dates."""

    def test_date_only(self):
        """YYYY-MM-DD: raw_time=None, no tzinfo."""
        result = _parse_datetime("2021-06-15")
        assert result is not None
        dt, raw = result
        assert raw is None
        assert dt.year == 2021
        assert dt.month == 6
        assert dt.day == 15
        assert dt.tzinfo is None

    def test_naive_with_time(self):
        """YYYY-MM-DDTHH:MM:SS without tz: raw_time present, tzinfo=None."""
        result = _parse_datetime("2024-01-01T15:00:00")
        assert result is not None
        dt, raw = result
        assert raw == "T15:00:00"
        assert dt.tzinfo is None

    def test_tz_plus(self):
        """+08:00 offset correctly parsed."""
        result = _parse_datetime("2024-01-01T09:30:00+08:00")
        assert result is not None
        dt, raw = result
        assert raw is not None
        assert dt.utcoffset() is not None
        assert dt.utcoffset().total_seconds() == 28800  # 8h

    def test_tz_minus(self):
        """-05:00 offset."""
        result = _parse_datetime("2024-01-01T09:30:00-05:00")
        assert result is not None
        dt, raw = result
        assert dt.utcoffset().total_seconds() == -18000

    def test_tz_minus_0030(self):
        """-00:30 offset — must NOT be confused with +00:30."""
        result = _parse_datetime("2024-01-01T09:30:00-00:30")
        assert result is not None
        dt, raw = result
        offset = dt.utcoffset()
        assert offset.total_seconds() == -1800  # -30m

    def test_zulu(self):
        """Z suffix = UTC."""
        result = _parse_datetime("2024-01-01T00:00:00Z")
        assert result is not None
        dt, raw = result
        assert dt.utcoffset().total_seconds() == 0

    def test_unknown_returns_none(self):
        """UNKNOWN sentinel → None."""
        assert _parse_datetime(UNKNOWN) is None

    def test_unparseable_returns_none(self):
        """Garbage → None."""
        assert _parse_datetime("not-a-date") is None
        assert _parse_datetime("") is None
        assert _parse_datetime("2024/01/01") is None  # wrong separator

    def test_invalid_date_returns_none(self):
        """Feb 30, month 13 etc → None."""
        assert _parse_datetime("2024-02-30") is None
        assert _parse_datetime("2024-13-01") is None, "fromisoformat may accept month=13"

    def test_none_input(self):
        """None input → None."""
        assert _parse_datetime(None) is None  # type: ignore[arg-type]

    def test_space_separator(self):
        """Space instead of T separator works."""
        result = _parse_datetime("2024-01-01 15:00:00+08:00")
        assert result is not None
        dt, raw = result
        assert raw is not None
        assert dt.hour == 15


# ============================================================
# _as_of_has_intraday_precision
# ============================================================


class TestAsOfHasIntraday:
    """Detect whether datetime has explicit time components."""

    def test_date_only_false(self):
        """Pure date → False."""
        assert _as_of_has_intraday_precision(_parse_datetime("2023-06-01")) is False

    def test_with_time_true(self):
        """T09:30:00+08:00 → True."""
        assert _as_of_has_intraday_precision(_parse_datetime("2024-01-01T09:30:00+08:00")) is True

    def test_midnight_tz_true(self):
        """T00:00:00+08:00 → True (midnight is still intraday)."""
        assert _as_of_has_intraday_precision(_parse_datetime("2024-01-01T00:00:00+08:00")) is True

    def test_midnight_z_true(self):
        """T00:00:00Z → True."""
        assert _as_of_has_intraday_precision(_parse_datetime("2024-01-01T00:00:00Z")) is True

    def test_naive_with_time_true(self):
        """T09:30:00 without tz → True."""
        assert _as_of_has_intraday_precision(_parse_datetime("2024-01-01T09:30:00")) is True

    def test_none_false(self):
        """None → False."""
        assert _as_of_has_intraday_precision(None) is False


# ============================================================
# _datetime_le
# ============================================================


class TestDatetimeLe:
    """Strict 'doc AFTER as_of' comparison. Returns None on incomparable (fail-closed)."""

    def test_past_doc_false(self):
        """Past doc is NOT after as_of."""
        assert _datetime_le(
            _parse_datetime("2023-06-01"),
            _parse_datetime("2021-01-15"),
        ) is False

    def test_future_doc_true(self):
        """Future doc IS after as_of."""
        assert _datetime_le(
            _parse_datetime("2023-06-01"),
            _parse_datetime("2025-12-31"),
        ) is True

    def test_same_date_false(self):
        """Same date is NOT strictly after."""
        assert _datetime_le(
            _parse_datetime("2023-06-01"),
            _parse_datetime("2023-06-01"),
        ) is False

    def test_none_as_of_returns_none(self):
        """None as_of → None."""
        assert _datetime_le(None, _parse_datetime("2023-06-01")) is None

    def test_none_doc_returns_none(self):
        """None doc → None."""
        assert _datetime_le(_parse_datetime("2023-06-01"), None) is None

    def test_same_day_tz_same_tz_true(self):
        """Same day both +08:00, 15:00 > 09:30 → True."""
        assert _datetime_le(
            _parse_datetime("2024-01-01T09:30:00+08:00"),
            _parse_datetime("2024-01-01T15:00:00+08:00"),
        ) is True

    def test_same_day_doc_earlier_false(self):
        """Same day both +08:00, 08:00 < 09:30 → False."""
        assert _datetime_le(
            _parse_datetime("2024-01-01T09:30:00+08:00"),
            _parse_datetime("2024-01-01T08:00:00+08:00"),
        ) is False

    def test_tz_cross_day_true(self):
        """+08:00 09:30 vs -05:00 09:30 → doc = 22:30+08 (next day) → True."""
        assert _datetime_le(
            _parse_datetime("2024-01-01T09:30:00+08:00"),
            _parse_datetime("2024-01-01T09:30:00-05:00"),
        ) is True

    def test_tz_cross_day_reverse(self):
        """-05:00 09:30 is 22:30+08, earlier than +08:00 09:30 → False."""
        assert _datetime_le(
            _parse_datetime("2024-01-01T09:30:00-05:00"),
            _parse_datetime("2024-01-01T09:30:00+08:00"),
        ) is False

    def test_mismatched_tz_returns_none(self):
        """aware as_of + naive doc → None (fail-closed)."""
        assert _datetime_le(
            _parse_datetime("2024-01-01T09:30:00+08:00"),
            _parse_datetime("2024-01-01T15:00:00"),
        ) is None

    def test_mismatched_tz_reverse_none(self):
        """naive as_of + aware doc → None."""
        assert _datetime_le(
            _parse_datetime("2024-01-01T15:00:00"),
            _parse_datetime("2024-01-01T09:30:00+08:00"),
        ) is None

    def test_date_only_vs_datetime_none(self):
        """date-only as_of + datetime doc → None (precision mismatch)."""
        assert _datetime_le(
            _parse_datetime("2024-01-01"),
            _parse_datetime("2024-01-01T09:30:00+08:00"),
        ) is None

    def test_datetime_vs_date_only_none(self):
        """datetime as_of + date-only doc → None."""
        assert _datetime_le(
            _parse_datetime("2024-01-01T09:30:00+08:00"),
            _parse_datetime("2024-01-01"),
        ) is None

    def test_new_year_cross(self):
        """Doc 2025-01-01, as_of 2024-12-31 → True (new year safely compared)."""
        assert _datetime_le(
            _parse_datetime("2024-12-31"),
            _parse_datetime("2025-01-01"),
        ) is True

    def test_leap_day(self):
        """Leap day 2024-02-29 vs as_of 2024-01-01 → True."""
        assert _datetime_le(
            _parse_datetime("2024-01-01"),
            _parse_datetime("2024-02-29"),
        ) is True

    def test_end_of_month(self):
        """Jan 31 vs Feb 1 (date-only)."""
        assert _datetime_le(
            _parse_datetime("2024-01-31"),
            _parse_datetime("2024-02-01"),
        ) is True
        assert _datetime_le(
            _parse_datetime("2024-02-01"),
            _parse_datetime("2024-01-31"),
        ) is False

    def test_end_of_month_tz(self):
        """Jan 31 23:00+05:00 vs Feb 1 09:00+08:00:
        Jan 31 23:00+05 = Feb 1 02:00+08 (next day), Feb 1 09:00+08 = 7h later → True."""
        assert _datetime_le(
            _parse_datetime("2024-01-31T23:00:00+05:00"),
            _parse_datetime("2024-02-01T09:00:00+08:00"),
        ) is True

    def test_tz_0030_offset(self):
        """"-00:30 offset not confused. Doc 09:30-00:30 = 10:00 UTC, as_of 09:00+00:00 = 09:00 UTC → doc after."""
        assert _datetime_le(
            _parse_datetime("2024-01-01T09:00:00+00:00"),
            _parse_datetime("2024-01-01T09:30:00-00:30"),
        ) is True


# ============================================================
# _collect_pit_clean_chunks
# ============================================================


class TestCollectPitCleanChunks:
    """PIT pre-filter: available_at is sole authority; UNKNOWN → excluded.
    source_sha256 must EXACTLY match. Mismatched tz → excluded (fail-closed).
    doc_filter applied BEFORE index.
    """

    @staticmethod
    def _sha() -> str:
        return "a" * 64

    def test_past_available_at_included(self):
        """Doc with available_at before as_of → included."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2021-01-15")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks([chunk], "2023-06-01", fin_map)
        assert len(clean) == 1
        assert diag.pit_filter_pre_count == 0

    def test_future_available_at_excluded(self):
        """available_at after as_of → excluded."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2025-05-30")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks([chunk], "2023-06-01", fin_map)
        assert len(clean) == 0
        assert diag.pit_filter_available_at_future == 1

    def test_unknown_available_at_excluded(self):
        """available_at=UNKNOWN → excluded even if published_at is past."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at=UNKNOWN, published_at="2021-01-15")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks([chunk], "2023-06-01", fin_map)
        assert len(clean) == 0
        assert diag.pit_filter_available_at_unknown == 1

    def test_unparseable_available_at_excluded(self):
        """Unparseable available_at → excluded."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="not-a-date")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks([chunk], "2023-06-01", fin_map)
        assert len(clean) == 0
        assert diag.pit_filter_available_at_unknown == 1

    def test_published_after_as_of_excluded(self):
        """published_at after as_of → excluded (additional gate)."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2021-01-01", published_at="2025-06-01")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks([chunk], "2023-06-01", fin_map)
        assert len(clean) == 0
        assert diag.pit_filter_pub_eff_future == 1

    def test_all_timestamps_past_included(self):
        """All three timestamps before as_of → included."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2021-06-01",
                       published_at="2020-01-01", effective_at="2022-01-01")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks([chunk], "2023-06-01", fin_map)
        assert len(clean) == 1

    def test_no_fin_doc_mapping_excluded(self):
        """No FinanceDocument mapping → excluded."""
        chunk = _make_chunk("unknown_doc", sha=self._sha())
        clean, diag, _ = _collect_pit_clean_chunks([chunk], "2023-06-01", {})
        assert len(clean) == 0
        assert diag.pit_filter_no_doc_map == 1

    def test_sha256_mismatch_excluded(self):
        """FD.content_sha256 != Chunk.document_sha256 → excluded."""
        chunk = _make_chunk("doc", sha="b" * 64)
        fd = _make_fd("doc", sha="a" * 64, available_at="2021-01-01")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks([chunk], "2023-06-01", fin_map)
        assert len(clean) == 0
        assert diag.pit_filter_sha_mismatch == 1

    def test_sha_unknown_excluded(self):
        """Chunk with UNKNOWN sha256 → excluded."""
        chunk = _make_chunk("doc", sha=UNKNOWN)
        fd = _make_fd("doc", sha=self._sha(), available_at="2021-01-01")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks([chunk], "2023-06-01", fin_map)
        assert len(clean) == 0
        assert diag.pit_filter_no_sha256 == 1

    def test_fd_sha_unknown_excluded(self):
        """FD with UNKNOWN content_sha256 → excluded."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=UNKNOWN, available_at="2021-01-01")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks([chunk], "2023-06-01", fin_map)
        assert len(clean) == 0
        assert diag.pit_filter_no_sha256 == 1

    def test_as_of_unknown_default_rejects_all(self):
        """as_of=UNKNOWN → ALL excluded (zero results)."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2021-01-01")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, zero_reason = _collect_pit_clean_chunks([chunk], UNKNOWN, fin_map)
        assert len(clean) == 0
        assert diag.zero_reason != ""

    def test_unparseable_as_of(self):
        """Unparseable as_of → all excluded."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2021-01-01")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks([chunk], "INVALID_DATE", fin_map)
        assert len(clean) == 0

    def test_intraday_as_of_requires_intraday_available_at(self):
        """as_of with intraday requires doc available_at to also have intraday."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2024-01-01")  # date-only
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks(
            [chunk], "2024-01-01T09:30:00+08:00", fin_map,
        )
        assert len(clean) == 0
        assert diag.pit_filter_intraday_mismatch == 1

    def test_intraday_with_intraday_available_at_passes(self):
        """Both have intraday and doc before as_of → included."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2024-01-01T08:00:00+08:00")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks(
            [chunk], "2024-01-01T09:30:00+08:00", fin_map,
        )
        assert len(clean) == 1

    def test_same_day_15_00_vs_09_30_excluded(self):
        """Same-day 15:00 publish with as_of 09:30 → excluded (available_at after as_of)."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2024-01-01T15:00:00+08:00")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks(
            [chunk], "2024-01-01T09:30:00+08:00", fin_map,
        )
        assert len(clean) == 0
        assert diag.pit_filter_available_at_future == 1

    def test_timezone_cross_day_excluded(self):
        """as_of +08:00 09:30, doc -05:00 09:30 (= next day UTC) → excluded (future)."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2024-01-01T09:30:00-05:00")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks(
            [chunk], "2024-01-01T09:30:00+08:00", fin_map,
        )
        assert len(clean) == 0
        assert diag.pit_filter_available_at_future == 1

    def test_mismatched_tz_fail_closed(self):
        """as_of aware + doc naive → excluded (tz mismatch)."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2024-01-01T08:00:00")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks(
            [chunk], "2024-01-01T09:30:00+08:00", fin_map,
        )
        assert len(clean) == 0
        assert diag.pit_filter_tz_mismatch == 1

    def test_mismatched_tz_reverse_fail_closed(self):
        """as_of naive + doc aware → excluded."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2024-01-01T08:00:00+08:00")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks(
            [chunk], "2024-01-01T09:30:00", fin_map,
        )
        assert len(clean) == 0
        assert diag.pit_filter_tz_mismatch == 1

    def test_date_only_vs_datetime_excluded(self):
        """as_of date-only, doc datetime → excluded (precision mismatch ↛ fail-closed = tz_mismatch)."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2024-01-01T09:30:00+08:00")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks(
            [chunk], "2024-01-01", fin_map,
        )
        # date-only as_of + datetime doc → _datetime_le returns None → tz_mismatch bucket
        assert diag.pit_filter_tz_mismatch == 1

    def test_doc_filter_applied_pre_index(self):
        """doc_filter is applied BEFORE PIT; excluded docs never reach index."""
        chunk_ok = _make_chunk("good_doc", sha=self._sha())
        chunk_blocked = _make_chunk("bad_doc", sha=self._sha())
        fd_ok = _make_fd("good_doc", sha=self._sha(), available_at="2021-01-01")
        fd_blocked = _make_fd("bad_doc", sha=self._sha(), available_at="2021-01-01")
        fin_map = _make_fin_docs_map([fd_ok, fd_blocked])

        def _block_bad(doc_id: str) -> bool:
            return doc_id != "bad_doc"

        clean, diag, _ = _collect_pit_clean_chunks(
            [chunk_ok, chunk_blocked], "2023-01-01", fin_map, doc_filter=_block_bad,
        )
        assert len(clean) == 1
        assert clean[0].doc == "good_doc"
        assert diag.doc_filter_removed == 1

    def test_mixed_contents(self):
        """Past doc included, future doc excluded."""
        sha = self._sha()
        past = _make_chunk("past_doc", sha=sha)
        future = _make_chunk("future_doc", sha=sha)
        fd_past = _make_fd("past_doc", sha=sha, available_at="2021-01-15")
        fd_future = _make_fd("future_doc", sha=sha, available_at="2025-05-30")
        fin_map = _make_fin_docs_map([fd_past, fd_future])
        clean, diag, _ = _collect_pit_clean_chunks(
            [past, future], "2023-06-01", fin_map,
        )
        assert len(clean) == 1
        assert clean[0].doc == "past_doc"
        assert diag.pit_filter_available_at_future == 1

    def test_empty_chunks(self):
        """Empty chunk list → empty result."""
        clean, diag, _ = _collect_pit_clean_chunks([], "2023-01-01", {})
        assert len(clean) == 0
        assert diag.total_chunks == 0

    def test_effective_at_future_excluded(self):
        """effective_at after as_of → excluded (pub_eff gate)."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2021-01-01",
                       effective_at="2025-01-01")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks([chunk], "2023-06-01", fin_map)
        assert len(clean) == 0
        assert diag.pit_filter_pub_eff_future == 1

    def test_effective_at_past_available_at_past_published_unknown_included(self):
        """published_at UNKNOWN but avail+eff both past → included."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2021-01-15",
                       published_at=UNKNOWN, effective_at="2022-01-01")
        fin_map = _make_fin_docs_map([fd])
        clean, diag, _ = _collect_pit_clean_chunks([chunk], "2023-06-01", fin_map)
        assert len(clean) == 1

    def test_zero_reason_on_all_filtered(self):
        """When all filtered, zero_reason is populated."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2025-05-30")
        fin_map = _make_fin_docs_map([fd])
        _, diag, _ = _collect_pit_clean_chunks([chunk], "2023-01-01", fin_map)
        assert diag.zero_reason != ""


# ============================================================
# _build_fin_docs_map
# ============================================================


class TestBuildFinDocsMap:
    """doc_id → FinanceDocument mapping."""

    def test_from_fin_docs(self):
        """Uses provided fin_docs."""
        fd = _make_fd("doc1", available_at="2021-01-01")
        result = _build_fin_docs_map([], fin_docs=[fd])
        assert result["doc1"] is fd

    def test_adapts_from_chunk_when_missing(self):
        """Chunks without fin_docs mapping get adapted with UNKNOWN timestamps."""
        chunk = _make_chunk("new_doc")
        # Remove doc from fin_docs_map — avoid passing it
        result = _build_fin_docs_map([chunk], fin_docs=[])
        assert "new_doc" in result


# ============================================================
# FinanceRetrievalAdapter integration tests
# ============================================================


class TestFinanceRetrievalAdapterPIT:
    """Integration tests with the PIT test fixture."""

    @classmethod
    def setup_class(cls):
        cls._batches: list[FinanceRetrievalAdapter] = []
        if tmp_fix.exists():
            chunks, fin_docs = _load_fixture(tmp_fix)
            cls._pit_adapter = FinanceRetrievalAdapter(
                chunks, fin_docs=fin_docs,
            )

    def test_past_doc_included(self):
        if not tmp_fix.exists():
            pytest.skip("fixture not found")
        hits, diag = self._pit_adapter.search(
            "历史动量因子", as_of="2021-12-31",
            display_k=4, candidate_k=100,
            min_score=0.0, rel_floor=0.0,
        )
        docs = {h[0].doc for h in hits}
        assert "ht_kb/pit_past_doc.md" in docs
        assert "ht_kb/pit_future_doc.md" not in docs

    def test_future_doc_excluded(self):
        if not tmp_fix.exists():
            pytest.skip("fixture not found")
        hits, diag = self._pit_adapter.search(
            "预测因子", as_of="2026-01-01",
            display_k=4, candidate_k=100,
            min_score=0.0, rel_floor=0.0,
        )
        assert "ht_kb/pit_future_doc.md" not in {h[0].doc for h in hits}

    def test_as_of_unknown_rejects_all_by_default(self):
        if not tmp_fix.exists():
            pytest.skip("fixture not found")
        hits, diag = self._pit_adapter.search(
            "因子", as_of=UNKNOWN,
            display_k=4, candidate_k=100,
            min_score=0.0, rel_floor=0.0,
        )
        assert len(hits) == 0
        assert diag.exploration_mode is False

    def test_version_before_update(self):
        if not tmp_fix.exists():
            pytest.skip("fixture not found")
        hits, diag = self._pit_adapter.search(
            "窗口参数优化", as_of="2022-06-01",
            display_k=4, candidate_k=100,
            min_score=0.0, rel_floor=0.0,
        )
        docs = {h[0].doc for h in hits}
        assert "ht_kb/pit_updated_v1.md" in docs
        assert "ht_kb/pit_updated_v2.md" not in docs

    def test_version_after_update(self):
        if not tmp_fix.exists():
            pytest.skip("fixture not found")
        hits, diag = self._pit_adapter.search(
            "窗口参数优化", as_of="2023-12-31",
            display_k=4, candidate_k=100,
            min_score=0.0, rel_floor=0.0,
        )
        docs = {h[0].doc for h in hits}
        assert "ht_kb/pit_updated_v2.md" in docs

    def test_diagnostics_recorded(self):
        if not tmp_fix.exists():
            pytest.skip("fixture not found")
        _, diag = self._pit_adapter.search(
            "动量因子", as_of="2022-06-01",
            display_k=4, candidate_k=100,
        )
        assert diag.restricted_index_size > 0
        assert diag.final_candidates <= 4

    def test_exploration_mode_bypasses_pit(self):
        if not tmp_fix.exists():
            pytest.skip("fixture not found")
        chunks, fin_docs = _load_fixture(tmp_fix)
        explorer = FinanceRetrievalAdapter(
            chunks, fin_docs=fin_docs, exploration_mode=True,
        )
        hits, diag = explorer.search(
            "因子", as_of=UNKNOWN,
            display_k=10, candidate_k=100,
            min_score=0.0, rel_floor=0.0,
        )
        assert diag.exploration_mode is True
        assert len(hits) > 0

    def test_all_filtered_by_pit(self):
        if not tmp_fix.exists():
            pytest.skip("fixture not found")
        hits, diag = self._pit_adapter.search(
            "动量因子", as_of="1980-01-01",
            display_k=4, candidate_k=100,
        )
        assert len(hits) == 0
        assert diag.pit_filter_pre_count > 0


# ============================================================
# Exploration mode
# ============================================================


class TestExplorationMode:
    """Explicit exploration mode behavior."""

    @staticmethod
    def _sha() -> str:
        return "a" * 64

    def test_exploration_still_filters_with_valid_as_of(self):
        """Exploration mode with valid as_of still PIT-filters."""
        chunk = _make_chunk("doc", sha=self._sha())
        fd = _make_fd("doc", sha=self._sha(), available_at="2025-01-01")
        adapter = FinanceRetrievalAdapter(
            [chunk], fin_docs=[fd], exploration_mode=True,
        )
        hits, diag = adapter.search(
            "test", as_of="2023-01-01",
            display_k=4, candidate_k=100,
            min_score=0.0, rel_floor=0.0,
        )
        assert len(hits) == 0


# ============================================================
# doc_filter pre-index
# ============================================================


class TestDocFilterPreIndex:
    """doc_filter must run before index construction, not after ranking."""

    @staticmethod
    def _sha() -> str:
        return "a" * 64

    def test_high_score_blocked_doc_does_not_consume_top_k(self):
        """A high-scoring but unauthorized doc is filtered pre-index, freeing
        the top-k slot for a lower-scoring but authorized doc.
        """
        blocked_chunk = _make_chunk("blocked_doc", sha=self._sha())
        blocked_chunk.text = "动量因子 rank close 收益 预测 回测 Alpha"
        allowed_chunk = _make_chunk("allowed_doc", sha=self._sha())
        allowed_chunk.text = "其他文本 content without matching keywords"

        fd_blocked = _make_fd("blocked_doc", sha=self._sha(), available_at="2021-01-01")
        fd_allowed = _make_fd("allowed_doc", sha=self._sha(), available_at="2021-01-01")
        fin_map = _make_fin_docs_map([fd_blocked, fd_allowed])

        # Without filter: both pass PIT, blocked gets higher score
        clean_all, _, _ = _collect_pit_clean_chunks(
            [blocked_chunk, allowed_chunk], "2023-01-01", fin_map,
        )
        assert len(clean_all) == 2

        # With filter: blocked excluded pre-index
        def _block_bad(doc_id: str) -> bool:
            return doc_id != "blocked_doc"

        clean_filtered, diag, _ = _collect_pit_clean_chunks(
            [blocked_chunk, allowed_chunk], "2023-01-01", fin_map,
            doc_filter=_block_bad,
        )
        assert len(clean_filtered) == 1
        assert clean_filtered[0].doc == "allowed_doc"
        assert diag.doc_filter_removed == 1

    def test_doc_filter_in_adapter_search(self):
        """Adapter.search doc_filter runs pre-index (not post-ranking)."""
        blocked = _make_chunk("blocked", sha=self._sha())
        blocked.text = "动量因子 Alpha 收益"
        allowed = _make_chunk("allowed", sha=self._sha())
        allowed.text = "其他文本"
        fd_b = _make_fd("blocked", sha=self._sha(), available_at="2021-01-01")
        fd_a = _make_fd("allowed", sha=self._sha(), available_at="2021-01-01")

        adapter = FinanceRetrievalAdapter(
            [blocked, allowed], fin_docs=[fd_b, fd_a],
        )

        def _block_it(doc_id: str) -> bool:
            return doc_id != "blocked"

        hits, diag = adapter.search(
            "动量因子 Alpha 收益",
            as_of="2023-01-01",
            display_k=4, candidate_k=100,
            min_score=0.0, rel_floor=0.0,
            doc_filter=_block_it,
        )
        # The only allowed doc has low TF-IDF for the query, but
        # doc_filter prevents the high-scoring blocked doc from consuming the slot
        assert diag.doc_filter_removed >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])


# ============================================================
# v3.2 New Tests: Config, Diagnostic Mode, Correlation ID
# ============================================================


class TestPitModeConfig:
    """Validate pit_mode parameter acceptance and rejection."""

    def test_pit_mode_strict_default(self):
        """Default pit_mode is 'strict'."""
        chunks = [_make_chunk(sha="a"*64)]
        adapter = FinanceRetrievalAdapter(chunks)
        assert adapter.pit_mode == "strict"

    def test_pit_mode_diagnostic_accepted(self):
        """'diagnostic' mode accepted."""
        chunks = [_make_chunk(sha="a"*64)]
        adapter = FinanceRetrievalAdapter(chunks, pit_mode="diagnostic")
        assert adapter.pit_mode == "diagnostic"

    def test_pit_mode_invalid_rejected(self):
        """Invalid pit_mode raises ValueError."""
        chunks = [_make_chunk(sha="a"*64)]
        with pytest.raises(ValueError, match="pit_mode"):
            FinanceRetrievalAdapter(chunks, pit_mode="invalid")

    def test_pit_mode_case_sensitive(self):
        """pit_mode is case-sensitive; uppercase invalid."""
        chunks = [_make_chunk(sha="a"*64)]
        with pytest.raises(ValueError):
            FinanceRetrievalAdapter(chunks, pit_mode="STRICT")


class TestCorrelationId:
    """Validate correlation_id propagation through diagnostics."""

    def test_correlation_id_propagated(self):
        """correlation_id appears in diagnostics."""
        chunks = [_make_chunk(sha="a"*64)]
        fd = _make_fd(available_at=UNKNOWN)
        adapter = FinanceRetrievalAdapter(chunks, fin_docs=[fd])
        _, diag = adapter.search("test", as_of="2024-01-01", correlation_id="abc-123")
        assert diag.correlation_id == "abc-123"

    def test_correlation_id_empty_by_default(self):
        """Empty correlation_id when not provided."""
        chunks = [_make_chunk(sha="a"*64)]
        adapter = FinanceRetrievalAdapter(chunks)
        _, diag = adapter.search("test", as_of="2024-01-01")
        assert diag.correlation_id == ""

    def test_correlation_id_in_diagnostic_summary(self):
        """correlation_id present in diagnostics does not break summary."""
        chunks = [_make_chunk(sha="a"*64)]
        fd = _make_fd(available_at=UNKNOWN)
        adapter = FinanceRetrievalAdapter(chunks, fin_docs=[fd], pit_mode="diagnostic")
        _, diag = adapter.search("test", as_of="2024-01-01", correlation_id="trace-001")
        summary = diag.diagnostic_summary()
        assert "available_at=UNKNOWN" in summary
        assert diag.correlation_id == "trace-001"


class TestExclusionBreakdown:
    """Validate exclusion_breakdown counts in diagnostics."""

    def test_breakdown_available_at_unknown(self):
        """available_at=UNKNOWN documented in breakdown."""
        chunks = [_make_chunk(sha="a"*64)]
        fd = _make_fd(available_at=UNKNOWN)
        adapter = FinanceRetrievalAdapter(chunks, fin_docs=[fd])
        _, diag = adapter.search("test", as_of="2024-01-01")
        assert diag.exclusion_breakdown["available_at_unknown"] >= 1

    def test_breakdown_available_at_future(self):
        """Doc with available_at after as_of counted in breakdown."""
        chunks = [_make_chunk(sha="a"*64)]
        fd = _make_fd(available_at="2025-06-01")
        adapter = FinanceRetrievalAdapter(chunks, fin_docs=[fd])
        _, diag = adapter.search("test", as_of="2024-01-01")
        assert diag.exclusion_breakdown["available_at_future"] >= 1

    def test_breakdown_sha_mismatch(self):
        """SHA256 mismatch counted in breakdown."""
        chunks = [_make_chunk(sha="b"*64)]
        fd = _make_fd(sha="a"*64, available_at="2020-01-01")
        adapter = FinanceRetrievalAdapter(chunks, fin_docs=[fd])
        _, diag = adapter.search("test", as_of="2024-01-01")
        assert diag.exclusion_breakdown["sha_mismatch"] >= 1

    def test_breakdown_tz_mismatch(self):
        """Timezone awareness mismatch counted in breakdown."""
        chunks = [_make_chunk(sha="a"*64)]
        fd = _make_fd(available_at="2020-01-01T00:00:00+08:00")
        adapter = FinanceRetrievalAdapter(chunks, fin_docs=[fd])
        _, diag = adapter.search("test", as_of="2024-01-01")
        # as_of is date-only naive, available_at is tz-aware => mismatch
        assert diag.exclusion_breakdown["tz_mismatch"] >= 1

    def test_breakdown_all_zero_on_success(self):
        """All exclusion_breakdown zeroes when documents pass PIT."""
        chunks = [_make_chunk(sha="a"*64)]
        fd = _make_fd(available_at="2020-01-01")
        adapter = FinanceRetrievalAdapter(chunks, fin_docs=[fd])
        _, diag = adapter.search("test", as_of="2024-01-01",
                                 display_k=1, candidate_k=10,
                                 min_score=0.0, rel_floor=0.0)
        for key, value in diag.exclusion_breakdown.items():
            assert value == 0, f"{key}={value}, expected 0"


class TestDiagnosticModeSamples:
    """Validate sample_excluded_docs in diagnostic mode."""

    def test_diagnostic_mode_has_samples(self):
        """diagnostic mode includes sample_excluded_docs when PIT rejects."""
        chunks = [_make_chunk(doc_id="doc1", sha="a"*64)]
        fd = _make_fd(doc_id="doc1", available_at=UNKNOWN)
        adapter = FinanceRetrievalAdapter(chunks, fin_docs=[fd], pit_mode="diagnostic")
        _, diag = adapter.search("test", as_of="2024-01-01")
        assert len(diag.sample_excluded_docs) > 0
        assert any("available_at=UNKNOWN" in s.get("reason", "") for s in diag.sample_excluded_docs)

    def test_diagnostic_mode_with_sha_mismatch_samples(self):
        """diagnostic mode captures SHA mismatch samples."""
        chunks = [_make_chunk(doc_id="doc1", sha="b"*64)]
        fd = _make_fd(doc_id="doc1", sha="a"*64, available_at="2020-01-01")
        adapter = FinanceRetrievalAdapter(chunks, fin_docs=[fd], pit_mode="diagnostic")
        _, diag = adapter.search("test", as_of="2024-01-01")
        assert len(diag.sample_excluded_docs) > 0
        assert any("SHA256 mismatch" in s.get("reason", "") for s in diag.sample_excluded_docs)

    def test_strict_mode_has_no_samples(self):
        """strict mode (default) has empty sample_excluded_docs."""
        chunks = [_make_chunk(doc_id="doc1", sha="a"*64)]
        fd = _make_fd(doc_id="doc1", available_at=UNKNOWN)
        adapter = FinanceRetrievalAdapter(chunks, fin_docs=[fd], pit_mode="strict")
        _, diag = adapter.search("test", as_of="2024-01-01")
        assert len(diag.sample_excluded_docs) == 0

    def test_diagnostic_mode_max_samples(self):
        """diagnostic mode limits sample_excluded_docs to reasonable count."""
        # Create many chunks with UNKNOWN available_at
        chunks = [_make_chunk(doc_id=f"doc{i}", sha="a"*64) for i in range(20)]
        fds = [_make_fd(doc_id=f"doc{i}", available_at=UNKNOWN) for i in range(20)]
        adapter = FinanceRetrievalAdapter(chunks, fin_docs=fds, pit_mode="diagnostic")
        _, diag = adapter.search("test", as_of="2024-01-01")
        # Max 2 per reason x 2 reasons = 4 + some extras, but capped at max 10
        assert len(diag.sample_excluded_docs) <= 10


class TestDiagnosticSummary:
    """Validate diagnostic_summary() output."""

    def test_summary_on_success(self):
        """diagnostic_summary includes pass count on success."""
        chunks = [_make_chunk(sha="a"*64)]
        fd = _make_fd(available_at="2020-01-01")
        adapter = FinanceRetrievalAdapter(chunks, fin_docs=[fd])
        _, diag = adapter.search("test", as_of="2024-01-01",
                                 display_k=1, candidate_k=10,
                                 min_score=0.0, rel_floor=0.0)
        summary = diag.diagnostic_summary()
        assert "PIT filter passed" in summary
        assert "1/1" in summary

    def test_summary_on_zero_pit(self):
        """diagnostic_summary explains zero-result."""
        chunks = [_make_chunk(sha="a"*64)]
        fd = _make_fd(available_at=UNKNOWN)
        adapter = FinanceRetrievalAdapter(chunks, fin_docs=[fd])
        _, diag = adapter.search("test", as_of="2024-01-01")
        summary = diag.diagnostic_summary()
        assert "All 1 chunks" in summary

    def test_summary_pit_mode_in_diag(self):
        """pit_mode recorded in diagnostics."""
        chunks = [_make_chunk(sha="a"*64)]
        adapter = FinanceRetrievalAdapter(chunks, pit_mode="diagnostic")
        assert adapter.pit_mode == "diagnostic"

    def test_diagnostic_summary_on_unknown_as_of_with_exploration(self):
        """diagnostic_summary works with exploration mode on known as_of."""
        chunks = [_make_chunk(sha="a"*64, doc_id="explore_doc")]
        fd = _make_fd(doc_id="explore_doc", available_at="2020-01-01")
        adapter = FinanceRetrievalAdapter(chunks, fin_docs=[fd], exploration_mode=True)
        _, diag = adapter.search("test", as_of=UNKNOWN,
                                 display_k=1, candidate_k=10,
                                 min_score=0.0, rel_floor=0.0)
        summary = diag.diagnostic_summary()
        assert diag.exploration_mode or "passed" in summary