#!/usr/bin/env python3
"""RAG evaluation baseline v1.3 — reproducible, read-only, non-modifying.

LIFECYCLE (v1.3 step 3):
  - Runs existing evaluate_rag_evidence.py (extended) against the frozen v1 fixture.
  - Reads existing kb_rag TfidfIndex with production thresholds.
  - Outputs a sealed report with environment/code/corpus fingerprints.
  - Does NOT modify thresholds, tests, fixtures, rag_evidence.py, kb_rag.py,
    workspace_server.py, existing corpora, or historical outputs.
  - Same fixture is NOT used for both parameter tuning AND independent validation.

OUTPUT:
  certalpha_runs/rag_enhancement_v13/baseline_eval.json
  certalpha_runs/rag_enhancement_v13/baseline_eval.txt
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
sys.path.insert(0, str(_REPO))

_OUTPUT_DIR = _REPO / "certalpha_runs" / "rag_enhancement_v13"

# ── Environment fingerprint ────────────────────────────────────────────────


def environ_fingerprint() -> str:
    """Stable hash of selected env vars affecting Python/runtime behaviour."""
    keys = sorted(k for k in os.environ
                  if k in ("PATH", "PYTHONPATH", "CERTALPHA_DATA",
                           "CONDA_PREFIX", "VIRTUAL_ENV", "PYTHONHOME"))
    snapshot = {k: os.environ[k] for k in keys}
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()


def code_fingerprint(paths: list[Path]) -> str:
    """Compute a manifest hash from key source files. Order-independent."""
    hashes: dict[str, str] = {}
    for p in paths:
        if p.exists():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            hashes[str(p.resolve())] = h
    return hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode()
    ).hexdigest()


def fixture_fingerprint(fixture_path: Path) -> str:
    """Content hash for the fixture file."""
    if not fixture_path.exists():
        return "FILE_NOT_FOUND"
    return hashlib.sha256(fixture_path.read_bytes()).hexdigest()


# ── Exclusive-create output files — reject overwrites ──────────────────────

_EXCLUSIVE_SUFFIX = ".v13-seal"


def _exclusive_write(target_path: Path, content: str) -> None:
    """Write content to target_path only if it does not exist.
    
    Raises FileExistsError preserving any existing report.
    """
    if target_path.exists():
        raise FileExistsError(
            f"Report already exists ({target_path.resolve()}); "
            f"remove manually to regenerate. "
            f"Existing outputs are preserved."
        )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(content, encoding="utf-8")


def run_baseline_eval(fixture_path: Path) -> dict:
    """Import and run the existing evaluation, then wrap with metadata."""
    from scripts.evaluate_rag_evidence import evaluate  # noqa: E402

    raw = evaluate(fixture_path)
    return raw


# ── Seal the report ─────────────────────────────────────────────────────────


def seal_report(
    raw_metrics: dict,
    fixture_path: Path,
    fixture_corpus_fingerprint: str,
    inventory_corpus_fingerprint: str,
    inventory_coverage: dict,
) -> dict:
    """Build a sealed, reproducible baseline report.

    Parameters
    ----------
    fixture_corpus_fingerprint : str
        Fingerprint of the corpus used BY THE FIXTURE (synthetic fixture context).
        This is NOT the full production corpus.
    inventory_corpus_fingerprint : str
        Fingerprint of the real production corpus as captured by the inventory scan.
        Provided for reference — it did NOT participate in this synthetic eval.
    inventory_coverage : dict
        Summary of the real corpus inventory (literature count, PDFs, etc.)
        to distinguish from synthetic fixture evaluation scope.
    """
    now_utc = datetime.now(timezone.utc)
    now_cn = datetime.now(timezone.utc).astimezone()  # local timezone

    # Key source files for code fingerprint
    code_sources = [
        _REPO / "scripts" / "evaluate_rag_evidence.py",
        _REPO / "scripts" / "evaluate_rag_corpus_v13.py",
        _REPO / "certalpha" / "rag_evidence.py",
        _REPO / "certalpha" / "kb_rag.py",
    ]

    report = {
        "report_schema": "rag-baseline-eval-v1",
        "report_generated_utc": now_utc.isoformat(),
        "report_generated_local": now_cn.isoformat(),
        "fixture": {
            "path": str(fixture_path.resolve()),
            "sha256": fixture_fingerprint(fixture_path),
        },
        "environment": {
            "python_version": sys.version,
            "python_executable": sys.executable,
            "environ_fingerprint": environ_fingerprint(),
            "code_manifest_fingerprint": code_fingerprint(code_sources),
        },
        "corpus_used_by_fixture": {
            "description": (
                "Fingerprint of the synthetic corpus context created by the fixture's "
                "own setUp. This is NOT the real production corpus. The fixture fabricates "
                "controlled documents and queries for engineering reproducibility; it does "
                "not represent production retrieval performance."
            ),
            "corpus_fingerprint": fixture_corpus_fingerprint,
        },
        "production_corpus_inventory": {
            "description": (
                "Fingerprint and coverage of the real production corpus, captured by the "
                "v1.3 inventory scan. Provided for reference only — this corpus did NOT "
                "participate in the synthetic fixture evaluation. Its metrics are recorded "
                "separately in the inventory report."
            ),
            "corpus_fingerprint": inventory_corpus_fingerprint,
            "coverage": inventory_coverage,
        },
        "production_thresholds": {
            "index_type": "TfidfIndex",
            "min_score": 0.18,
            "rel_floor": 0.5,
            "top_k": 4,
        },
        "metrics": raw_metrics,
    }
    return report


def load_inventory_coverage(inventory_path: Path) -> tuple[str, dict]:
    """Load the candidate_inventory.json and extract both fingerprint and coverage.

    Returns
    -------
    (fixture_corpus_fp, inventory_coverage_summary)
    """
    if not inventory_path.exists():
        return ("INVENTORY_NOT_FOUND", {})

    inv = json.loads(inventory_path.read_bytes())
    candidates = inv.get("candidates", [])
    lit = [c for c in candidates if c.get("is_literature")]
    digest_src = json.dumps(
        [(c["rel_path"], c["content_sha256"]) for c in sorted(lit, key=lambda x: x["rel_path"])],
        sort_keys=True,
    )
    inv_fingerprint = hashlib.sha256(digest_src.encode()).hexdigest()

    fs = inv.get("files", {})
    cr = inv.get("corpus_registry", {})
    coverage = {
        "literature_files": fs.get("literature_files_in_rag_pipeline", 0),
        "non_literature_files": fs.get("non_literature_files_skipped_by_literature_only", 0),
        "rag_pdfs_available": fs.get("rag_pdfs_available_for_cross_ref", 0),
        "files_with_linked_pdf_sha_in_state": fs.get("files_with_linked_pdf_sha_in_state", 0),
        "files_with_extracted_text": fs.get("files_with_extracted_utf8_text", 0),
        "total_files_scanned": fs.get("total_files_scanned", 0),
        "corpus_registry_entries": cr.get("total_entries", 0),
    }
    return inv_fingerprint, coverage


def main() -> None:
    """Entry point."""
    # ── Pre-checks ─────────────────────────────────────────────────────────
    if not _OUTPUT_DIR.exists():
        print(
            f"FATAL: Output directory missing; run inventory script first: {_OUTPUT_DIR}",
            file=sys.stderr,
        )
        sys.exit(1)

    fixture_path = _REPO / "tests" / "fixtures" / "rag_evidence_v1.json"
    if not fixture_path.exists():
        print(f"FATAL: Fixture not found: {fixture_path}", file=sys.stderr)
        sys.exit(1)

    inventory_path = _OUTPUT_DIR / "candidate_inventory.json"
    if not inventory_path.exists():
        print(f"FATAL: Inventory not found; run inventory script first: {inventory_path}",
              file=sys.stderr)
        sys.exit(1)

    # ── Pre-check: reject overwrite of existing baseline reports ──────────
    json_path = _OUTPUT_DIR / "baseline_eval.json"
    txt_path = _OUTPUT_DIR / "baseline_eval.txt"
    for p in (json_path, txt_path):
        if p.exists():
            print(
                f"FATAL: Sealed report already exists ({p.resolve()}); "
                f"remove manually to regenerate.",
                file=sys.stderr,
            )
            sys.exit(1)

    # ── Load inventory fingerprint (for reference only) ───────────────────
    inv_fingerprint, inv_coverage = load_inventory_coverage(inventory_path)

    # ── Compute fixture's own corpus fingerprint ──────────────────────────
    # The fixture setUp fabricates its own kb_corpus.json and ephemeral files
    # inside a temp directory.  No effective fixture-level corpus fingerprint
    # is available at this point, so we record the fixture content hash and
    # mark the synthetic corpus FP as "FIXTURE_SYNTHETIC_CONTEXT" — the
    # fixture's SHA256 already encodes what documents it uses.
    fixture_corpus_fp = "FIXTURE_SYNTHETIC_CONTEXT"

    # ── Run evaluation ─────────────────────────────────────────────────────
    t0 = time.time()
    print(f"[v13-eval] Running baseline evaluation against {fixture_path.name}...")
    raw = run_baseline_eval(fixture_path)
    elapsed = time.time() - t0
    print(f"[v13-eval] Evaluation completed in {elapsed:.2f}s")

    # ── Seal ───────────────────────────────────────────────────────────────
    report = seal_report(raw, fixture_path, fixture_corpus_fp, inv_fingerprint, inv_coverage)
    report["timing_seconds"] = round(elapsed, 2)

    # ── Write JSON (exclusive-create, never overwrite) ────────────────────
    _exclusive_write(
        json_path,
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
    )
    print(f"[v13-eval] Written to {json_path}")

    # ── Write text report (exclusive-create, never overwrite) ──────────────
    lines = []
    lines.append("=" * 72)
    lines.append("CertAlpha RAG Corpus Enhancement v1.3 — Baseline Eval Report")
    lines.append(f"Generated at: {report['report_generated_utc']}")
    lines.append("=" * 72)
    lines.append("")
    lines.append("── Fixture ────────────────────────────────────────────────")
    lines.append(f"  Path:   {report['fixture']['path']}")
    lines.append(f"  SHA256: {report['fixture']['sha256']}")
    lines.append(f"  Type:   synthetic engineering fixture (not production query)")
    lines.append("")
    lines.append("── Corpus Used by Fixture ────────────────────────────────")
    fcp = report["corpus_used_by_fixture"]
    lines.append(f"  Corpus FP:  {fcp['corpus_fingerprint']}")
    lines.append(f"  NOTE: This is NOT the real production corpus.")
    lines.append(f"  {fcp['description']}")
    lines.append("")
    lines.append("── Production Corpus (for reference only, NOT evaluated) ──")
    pci = report["production_corpus_inventory"]
    lines.append(f"  Corpus FP:  {pci['corpus_fingerprint']}")
    lines.append(f"  {pci['description']}")
    lines.append(f"  Coverage:")
    for k, v in pci["coverage"].items():
        lines.append(f"    {k}: {v}")
    lines.append("")
    lines.append("── Environment ────────────────────────────────────────────")
    lines.append(f"  Python:            {report['environment']['python_version']}")
    lines.append(f"  Executable:        {report['environment']['python_executable']}")
    lines.append(f"  Environ FP:        {report['environment']['environ_fingerprint']}")
    lines.append(f"  Code Manifest FP:  {report['environment']['code_manifest_fingerprint']}")
    lines.append("")
    lines.append("── Production Thresholds ──────────────────────────────────")
    for k, v in report["production_thresholds"].items():
        lines.append(f"  {k}: {v}")
    lines.append("")
    lines.append(f"── Metrics (fixture v1) [{report['timing_seconds']}s] ───────")
    metrics = report["metrics"]
    for k, v in sorted(metrics.items()):
        lines.append(f"  {k}: {v}")
    lines.append("")
    lines.append("── Caveats ────────────────────────────────────────────────")
    lines.append("  - recall_at_4 vs no_answer_accuracy : these are outcomes of")
    lines.append(f"    min_score=0.18 + rel_floor=0.5 on an artificial 50-query fixture.")
    lines.append("  - Negative queries (no-answer-1..10) are trivial keyword non-matches.")
    lines.append("  - A realistic tradeoff requires distractor negatives not in v1 fixture.")
    lines.append("  - V1 fixture and production thresholds define this reference point.")
    lines.append("  - This eval: READ ONLY. Does not adjust thresholds or modify code.")
    lines.append("  - CRITICAL: The fixture uses a FAKE synthetic corpus, NOT the real")
    lines.append("    production corpus.  These metrics reflect neither the number nor")
    lines.append("    the semantic diversity of production documents.  Do NOT cite them")
    lines.append("    as evidence of production retrieval performance.")
    lines.append("")
    lines.append("── Tradeoff Note ───────────────────────────────────────────")
    lines.append(f"  recall_at_4 (top-4 thresholded)  = {metrics.get('recall_at_4','?')}")
    lines.append(f"  no_answer_accuracy               = {metrics.get('no_answer_accuracy','?')}")
    lines.append("  Lowering thresholds would increase recall but potentially")
    lines.append("  misclassify semantic near-matches. No threshold adjustment")
    lines.append("  performed in this task.")
    lines.append("")
    lines.append("── Output Protection Notice ────────────────────────────────")
    lines.append("  Both baseline_eval.json and baseline_eval.txt use exclusive-create")
    lines.append("  semantics.  Existing reports are NEVER overwritten.  Remove them")
    lines.append("  manually to regenerate.")
    lines.append("")
    lines.append("=" * 72)

    _exclusive_write(txt_path, "\n".join(lines) + "\n")
    print(f"[v13-eval] Written to {txt_path}")

    # ── Summary ────────────────────────────────────────────────────────────
    print()
    print("=== BASELINE SUMMARY ===")
    for k in ("recall_at_4", "unfiltered_rank_recall_at_4", "no_answer_accuracy",
              "oracle_context_retention", "query_count"):
        print(f"  {k}: {metrics.get(k, '?')}")
    print()
    print("  WARNING: These metrics apply only to the synthetic fixture corpus.")
    print("  They do NOT represent production retrieval performance.")
    print("  See the full report for corpus separation details.")


if __name__ == "__main__":
    main()