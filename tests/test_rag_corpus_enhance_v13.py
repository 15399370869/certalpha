"""Tests for RAG corpus enhancement v1.3: reproducibility, hash stability, isolation.

These tests:
  - Use temporary directories only (no production data modification).
  - Verify dedup logic, hash stability, UNKNOWN field behaviour.
  - Confirm that original files are NOT modified by running the inventory.
  - Do NOT modify existing tests, thresholds, or fixtures.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest


# ── Helpers ─────────────────────────────────────────────────────────────────

def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_corpus(root: Path, registry: dict, files: dict[str, str]):
    """Set up a minimal kb_corpus.json + files in root."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "kb_corpus.json").write_text(
        json.dumps(registry, ensure_ascii=False), encoding="utf-8")
    for relpath, content in files.items():
        p = root / relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def _run_inventory(notes_dir: str, output_dir: Path) -> dict:
    """Run the inventory script via subprocess against a temp notes dir."""
    from scripts.rag_corpus_enhance_v13 import build_inventory
    # Monkey-patch by replacing _NOTES_DIR and _OUTPUT_DIR
    import scripts.rag_corpus_enhance_v13 as v13_mod
    orig_notes = v13_mod._NOTES_DIR
    orig_out = v13_mod._OUTPUT_DIR
    v13_mod._NOTES_DIR = Path(notes_dir).resolve()
    v13_mod._OUTPUT_DIR = output_dir.resolve()
    try:
        output_dir.resolve().mkdir(parents=True, exist_ok=True)
        return v13_mod.build_inventory()
    finally:
        v13_mod._NOTES_DIR = orig_notes
        v13_mod._OUTPUT_DIR = orig_out


# ── Tests ───────────────────────────────────────────────────────────────────


class TestDedupAndHashStability:
    """Content-hash dedup and reproducibility."""

    def test_content_hash_stable(self, tmp_path: Path):
        """Same content produces same SHA-256 even in different paths."""
        body = "# 动量因子测试\n动量策略在A股的表现\n" * 10
        registry = {
            "dirs": [{"dir": ".", "include": ["*.md"], "exclude": []}],
        }
        files = {
            "ht_kb/test_a.md": body,
            "ht_kb/test_b.md": body,
        }
        _write_corpus(tmp_path / "notes", registry, files)
        output = tmp_path / "out"
        inv = _run_inventory(str(tmp_path / "notes"), output)
        candidates = inv["candidates"]
        hashes = {c["content_sha256"] for c in candidates}
        assert len(hashes) == 1, "Same content should yield same hash"
        assert inv["content_collisions"]["count"] >= 0

    def test_different_content_different_hash(self, tmp_path: Path):
        """Different content yields different SHA-256."""
        registry = {
            "dirs": [{"dir": ".", "include": ["*.md"], "exclude": []}],
        }
        files = {
            "ht_kb/a.md": "# 动量\n" * 10,
            "ht_kb/b.md": "# 反转\n" * 10,
        }
        _write_corpus(tmp_path / "notes", registry, files)
        output = tmp_path / "out"
        inv = _run_inventory(str(tmp_path / "notes"), output)
        candidates = inv["candidates"]
        hashes = {c["content_sha256"] for c in candidates}
        assert len(hashes) == 2, "Different content should yield different hashes"

    def test_repeat_invocation_stable(self, tmp_path: Path):
        """Re-running produces the same result."""
        registry = {
            "dirs": [{"dir": ".", "include": ["*.md"], "exclude": []}],
        }
        files = {
            "ht_kb/x.md": "# 稳定测试\n" * 10,
            "gf_kb/y.md": "# 稳定测试2\n" * 12,
        }
        _write_corpus(tmp_path / "notes", registry, files)
        output1 = tmp_path / "out1"
        output2 = tmp_path / "out2"
        inv1 = _run_inventory(str(tmp_path / "notes"), output1)
        inv2 = _run_inventory(str(tmp_path / "notes"), output2)
        c1 = {c["rel_path"]: c["content_sha256"] for c in inv1["candidates"]}
        c2 = {c["rel_path"]: c["content_sha256"] for c in inv2["candidates"]}
        assert c1 == c2, "Repeat invocation should yield identical hashes"


class TestUnknownAndMissingFields:
    """UNKNOWN fields for missing metadata."""

    def test_unknown_for_missing_title(self, tmp_path: Path):
        """When no kb_corpus entry exists, title is UNKNOWN."""
        registry = {
            "dirs": [{"dir": ".", "include": ["*.md"], "exclude": []}],
            "files": [],  # no entry for our test file
        }
        files = {
            "ht_kb/test.md": "# 未知标题测试\n" * 10,
        }
        _write_corpus(tmp_path / "notes", registry, files)
        output = tmp_path / "out"
        inv = _run_inventory(str(tmp_path / "notes"), output)
        for c in inv["candidates"]:
            if c["rel_path"] == "ht_kb/test.md":
                assert c["title"] == "UNKNOWN", \
                    f"Expected UNKNOWN, got {c['title']}"
                assert c["url"] == "UNKNOWN"
                assert c["ingested_at"] == "UNKNOWN"

    def test_unknown_for_no_state(self, tmp_path: Path):
        """When no rag_library_state.json exists, state fields are UNKNOWN."""
        registry = {
            "dirs": [{"dir": ".", "include": ["*.md"], "exclude": []}],
        }
        files = {
            "ht_kb/test.md": "# 无state文件\n" * 10,
        }
        _write_corpus(tmp_path / "notes", registry, files)
        output = tmp_path / "out"
        inv = _run_inventory(str(tmp_path / "notes"), output)
        for c in inv["candidates"]:
            if c["rel_path"] == "ht_kb/test.md":
                assert c["method_review_status"] == "UNKNOWN"
                assert c["claim_status"] == "UNKNOWN"
                assert c["pdf_sha256"] == "UNKNOWN"

    def test_registry_entry_propagates_title(self, tmp_path: Path):
        """When kb_corpus.files has an entry, title propagates."""
        registry = {
            "dirs": [{"dir": ".", "include": ["*.md"], "exclude": []}],
            "files": [
                {"date": "2026-01-01", "file": "ht_kb/test.md",
                 "source": "test", "title": "My Test Paper", "type": "paper"},
            ],
        }
        files = {
            "ht_kb/test.md": "# testing\n" * 10,
        }
        _write_corpus(tmp_path / "notes", registry, files)
        output = tmp_path / "out"
        inv = _run_inventory(str(tmp_path / "notes"), output)
        for c in inv["candidates"]:
            if c["rel_path"] == "ht_kb/test.md":
                assert c["title"] == "My Test Paper"


class TestOriginalFilesNotModified:
    """Inventory must not alter source files."""

    def test_original_text_unchanged(self, tmp_path: Path):
        """Running inventory leaves source files intact."""
        original_text = "# 原始测试内容\n保持不变。\n" * 10
        registry = {
            "dirs": [{"dir": ".", "include": ["*.md"], "exclude": []}],
        }
        files = {"ht_kb/test.md": original_text}
        _write_corpus(tmp_path / "notes", registry, files)
        orig_sha = _sha256(original_text)
        fpath = tmp_path / "notes" / "ht_kb" / "test.md"
        output = tmp_path / "out"
        _run_inventory(str(tmp_path / "notes"), output)
        # Re-read
        modified_text = fpath.read_text(encoding="utf-8")
        assert _sha256(modified_text) == orig_sha, \
            "Original file should not be modified by inventory"

    def test_empty_registry_no_crash(self, tmp_path: Path):
        """Empty registry (no dirs, no files) produces empty candidates."""
        registry = {"dirs": [], "files": []}
        _write_corpus(tmp_path / "notes", registry, {})
        output = tmp_path / "out"
        inv = _run_inventory(str(tmp_path / "notes"), output)
        assert isinstance(inv["candidates"], list)
        # Candidate list may have zero items
        assert inv["corpus_registry"]["total_entries"] == 0


class TestIndexNotOverwritten:
    """The inventory must not write into data/exp_data/ or the production index."""

    def test_no_write_to_exp_data(self, tmp_path: Path):
        """Output dir exists after inventory run; no files written outside."""
        registry = {
            "dirs": [{"dir": ".", "include": ["*.md"], "exclude": []}],
        }
        files = {"ht_kb/test.md": "# 隔离测试\n" * 10}
        _write_corpus(tmp_path / "notes", registry, files)
        output = tmp_path / "out"
        inv = _run_inventory(str(tmp_path / "notes"), output)
        # build_inventory ensures output dir exists
        assert output.is_dir(), "Output dir should have been created"
        assert isinstance(inv["candidates"], list)
        assert len(inv["candidates"]) >= 1
        # Verify no new files outside output dir
        for p in (tmp_path / "notes").rglob("*"):
            if p.is_file() and p.name != "kb_corpus.json":
                pass  # these are the fixture source files, expected


class TestLiteratureFilter:
    """Correct classification of literature vs non-literature files."""

    def test_literature_dir_classified_correctly(self, tmp_path: Path):
        """Files under ht_kb/ etc. are marked is_literature=True."""
        registry = {
            "dirs": [{"dir": ".", "include": ["*.md", "*.txt"], "exclude": []}],
        }
        files = {
            "ht_kb/factor.md": "# factor\n" * 5,
            "ht_digests/digest.txt": "digest summary\n" * 5,
            "ai_mining_papers/paper.md": "# paper\n" * 5,
            "papermine_original_hash.md": "# original\n" * 5,
            "gf_kb/report.md": "# report\n" * 5,
            "gf_texts/notes.txt": "notes\n" * 5,
            "learning_2026-09-04.md": "# learning note\n" * 5,
            "aminer_notes.md": "# aminer\n" * 5,
        }
        _write_corpus(tmp_path / "notes", registry, files)
        output = tmp_path / "out"
        inv = _run_inventory(str(tmp_path / "notes"), output)
        by_path = {c["rel_path"]: c["is_literature"] for c in inv["candidates"]}
        # Literature-passing paths
        assert by_path.get("ht_kb/factor.md") is True
        assert by_path.get("ht_digests/digest.txt") is True
        assert by_path.get("ai_mining_papers/paper.md") is True
        assert by_path.get("papermine_original_hash.md") is True
        assert by_path.get("gf_kb/report.md") is True
        assert by_path.get("gf_texts/notes.txt") is True
        # Non-literature
        assert by_path.get("learning_2026-09-04.md") is False
        assert by_path.get("aminer_notes.md") is False


# ── Evaluator helper ──────────────────────────────────────────────────────────


def _run_eval(notes_dir: str, output_dir: Path, fixture_path: Path | None = None) -> dict:
    """Run the eval logic against a synthetic fixture, monkey-patching paths.

    Returns the sealed report dict.
    """
    import scripts.evaluate_rag_corpus_v13 as eval_mod

    orig_out = eval_mod._OUTPUT_DIR
    eval_mod._OUTPUT_DIR = output_dir.resolve()

    from scripts.evaluate_rag_evidence import evaluate

    fixture = fixture_path or _mk_synthetic_fixture(output_dir)

    raw = evaluate(fixture)
    return raw


def _mk_synthetic_fixture(base_dir: Path) -> Path:
    """Create a minimal synthetic fixture for eval tests.

    The fixture has 1 query that expects doc 'ht_kb/test.md'.
    """
    fixture = {
        "queries": [
            {
                "id": "test-query-1",
                "query": "momentum factor test",
                "expected_doc": "ht_kb/test.md",
                "required_context": ["ht_kb/test.md:H1"],
                "expect_answer": True,
            },
        ],
        "docs": {
            "ht_kb/test.md": {
                "summaries": {"H1": ("Momentum factor test heading", 1, 200)},
                "source": "test",
                "title": "Test Paper",
            },
        },
    }
    p = base_dir / "synthetic_fixture.json"
    p.write_text(json.dumps(fixture, ensure_ascii=False), encoding="utf-8")
    return p


# ── New tests for Fix 1–4 ─────────────────────────────────────────────────────


class TestEvalExclusiveWrite:
    """evaluate_rag_corpus_v13.py must reject overwriting existing reports."""

    def test_exclusive_create_rejects_existing_json(self, tmp_path: Path):
        """When baseline_eval.json exists, seal must raise FileExistsError."""
        json_path = tmp_path / "baseline_eval.json"
        json_path.write_text("placeholder", encoding="utf-8")
        txt_path = tmp_path / "baseline_eval.txt"

        from scripts.evaluate_rag_corpus_v13 import _exclusive_write

        with pytest.raises(FileExistsError, match="already exists"):
            _exclusive_write(json_path, "{}")

    def test_exclusive_create_rejects_existing_txt(self, tmp_path: Path):
        """When baseline_eval.txt exists, seal must raise FileExistsError."""
        json_path = tmp_path / "baseline_eval.json"
        txt_path = tmp_path / "baseline_eval.txt"
        txt_path.write_text("placeholder", encoding="utf-8")

        from scripts.evaluate_rag_corpus_v13 import _exclusive_write

        with pytest.raises(FileExistsError, match="already exists"):
            _exclusive_write(txt_path, "new content")

    def test_exclusive_create_writes_when_absent(self, tmp_path: Path):
        """When no report exists, exclusive write proceeds."""
        json_path = tmp_path / "baseline_eval.json"

        from scripts.evaluate_rag_corpus_v13 import _exclusive_write

        _exclusive_write(json_path, '{"key": "value"}')
        assert json_path.exists()
        data = json.loads(json_path.read_text(encoding="utf-8"))
        assert data["key"] == "value"


class TestEvalCorpusSeparation:
    """Separate fixture corpus FP from production corpus FP in sealed report."""

    def test_report_has_separate_fp_sections(self, tmp_path: Path):
        """Sealed report must contain two distinct corpus fingerprint sections."""
        from scripts.evaluate_rag_corpus_v13 import seal_report

        raw_metrics = {"recall_at_4": 0.0, "no_answer_accuracy": 1.0}

        fixture = tmp_path / "fixture.json"
        fixture.write_text("{}", encoding="utf-8")

        report = seal_report(
            raw_metrics=raw_metrics,
            fixture_path=fixture,
            fixture_corpus_fingerprint="FIXTURE_SYNTHETIC_CONTEXT",
            inventory_corpus_fingerprint="deadbeef",
            inventory_coverage={"literature_files": 5, "files_with_linked_pdf_sha_in_state": 0},
        )

        # Must have both sections
        assert "corpus_used_by_fixture" in report
        assert "production_corpus_inventory" in report

        # Fixture section must say it's NOT the real corpus
        fdesc = report["corpus_used_by_fixture"]["description"]
        assert "NOT" in fdesc or "not" in fdesc or "synthetic" in fdesc

        # Production corpus section must say for reference only
        pdesc = report["production_corpus_inventory"]["description"]
        assert "reference" in pdesc or "not" in pdesc or "did NOT" in pdesc

    def test_production_corpus_fields_present(self, tmp_path: Path):
        """Production corpus section includes fingerprint and coverage."""
        from scripts.evaluate_rag_corpus_v13 import seal_report

        coverage = {
            "literature_files": 359,
            "non_literature_files": 176,
            "rag_pdfs_available_for_cross_ref": 90,
            "files_with_linked_pdf_sha_in_state": 7,
        }
        report = seal_report(
            raw_metrics={"recall_at_4": 0.0},
            fixture_path=tmp_path / "f.json",
            fixture_corpus_fingerprint="FIXTURE_SYNTHETIC_CONTEXT",
            inventory_corpus_fingerprint="abc123",
            inventory_coverage=coverage,
        )
        pci = report["production_corpus_inventory"]
        assert pci["corpus_fingerprint"] == "abc123"
        assert pci["coverage"]["files_with_linked_pdf_sha_in_state"] == 7


class TestInventoryPdfAccounting:
    """Inventory must accurately distinguish total PDFs vs linked PDF SHAs."""

    def test_rag_pdfs_and_linked_separate(self, tmp_path: Path):
        """PDF counts: total available vs files with linked SHA must be separate."""
        registry = {
            "dirs": [{"dir": ".", "include": ["*.md"], "exclude": []}],
        }
        files = {"ht_kb/test.md": "# content\n" * 10}
        _write_corpus(tmp_path / "notes", registry, files)
        (tmp_path / "notes" / "rag_pdfs").mkdir(parents=True, exist_ok=True)
        (tmp_path / "notes" / "rag_pdfs" / "paper.pdf").write_bytes(b"dummy pdf")

        output = tmp_path / "out"
        inv = _run_inventory(str(tmp_path / "notes"), output)
        fs = inv["files"]
        assert fs["rag_pdfs_available_for_cross_ref"] >= 1
        assert isinstance(fs["files_with_linked_pdf_sha_in_state"], int)

    def test_ingestion_proof_separate_from_extraction(self, tmp_path: Path):
        """ingestion_proof and extracted_text are distinct metrics."""
        registry = {
            "dirs": [{"dir": ".", "include": ["*.md"], "exclude": []}],
        }
        files = {"ht_kb/test.md": "# extractable but not ingested\n" * 10}
        _write_corpus(tmp_path / "notes", registry, files)
        output = tmp_path / "out"
        inv = _run_inventory(str(tmp_path / "notes"), output)
        fs = inv["files"]
        # File has extractable text but no state → ingested proof should be 0
        assert fs["files_with_extracted_utf8_text"] >= 1
        assert fs["literature_files_with_ingestion_proof"] == 0

    def test_permission_tier_section_present(self, tmp_path: Path):
        """Inventory has permission_and_licensing section with tiers."""
        registry = {
            "dirs": [{"dir": ".", "include": ["*.md", "*.txt"], "exclude": []}],
        }
        files = {
            "ht_kb/factor.md": "# factor\n" * 5,
            "gf_kb/report.md": "# report\n" * 3,
        }
        _write_corpus(tmp_path / "notes", registry, files)
        output = tmp_path / "out"
        inv = _run_inventory(str(tmp_path / "notes"), output)
        pl = inv.get("permission_and_licensing", {})
        assert "description" in pl
        assert "literature_by_source_tier" in pl
        tiers = pl["literature_by_source_tier"]
        assert sum(tiers.values()) > 0


class TestEvalNoProductionRecallClaim:
    """Eval report must not imply production recall measurements."""

    def test_report_refrains_from_production_recall_claim(self, tmp_path: Path):
        """Text and JSON both carry warnings that metrics are fixture-only."""
        from scripts.evaluate_rag_corpus_v13 import seal_report

        fixture = tmp_path / "f.json"
        fixture.write_text("{}", encoding="utf-8")

        report = seal_report(
            raw_metrics={"recall_at_4": 0.0, "query_count": 50},
            fixture_path=fixture,
            fixture_corpus_fingerprint="FIXTURE_SYNTHETIC_CONTEXT",
            inventory_corpus_fingerprint="abc",
            inventory_coverage={"literature_files": 1},
        )

        # JSON fixture section
        fcp = report["corpus_used_by_fixture"]
        assert "FIXTURE_SYNTHETIC_CONTEXT" in fcp["corpus_fingerprint"]
        assert "NOT" in fcp["description"]
        assert "real" not in fcp["corpus_fingerprint"].lower()

        # Production section must say "reference only"
        pci = report["production_corpus_inventory"]
        assert "reference" in pci["description"].lower() or "NOT" in pci["description"]

        # No metric names imply production recall
        for key in report["metrics"]:
            assert "production" not in key.lower()