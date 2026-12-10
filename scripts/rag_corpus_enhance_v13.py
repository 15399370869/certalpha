#!/usr/bin/env python3
"""RAG corpus enhancement v1.3 — read-only candidate inventory + quality snapshot.

SCOPE LIMIT (v1.3 step 2):
  - Reads only existing project materials, no network, no model download.
  - Produces candidate inventory listing every file the existing RAG pipeline
    would ingest, plus its metadata / hash / extract status.
  - Does NOT modify rag_evidence.py, kb_rag.py, workspace_server.py,
    existing corpora, fixtures, or historical outputs.
  - Does NOT auto-import anything into the production index.
  - Missing metadata fields → "UNKNOWN" (no inference).
  - Files without read/license access → metadata-only registration.

OUTPUT:
  certalpha_runs/rag_enhancement_v13/candidate_inventory.json
  certalpha_runs/rag_enhancement_v13/inventory_report.txt
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ── Bootstrap ──────────────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
sys.path.insert(0, str(_REPO))

# ── Imports from the existing project ──────────────────────────────────────
from certalpha._paths import NOTES_DIR as _NOTES_DIR_STR
from certalpha.kb_rag import _iter_corpus_files, source_tier_of, ST_SELF
from certalpha.rag_evidence import _literature_doc

# ── Registration keys ──────────────────────────────────────────────────────
_NOTES_DIR = Path(_NOTES_DIR_STR).resolve()
_REGISTRY = _NOTES_DIR / "kb_corpus.json"
_STATE_FILE = _NOTES_DIR / "rag_library_state.json"
_BACKFILL = _NOTES_DIR / "kb_source_backfills.jsonl"
_OUTPUT_DIR = _REPO / "certalpha_runs" / "rag_enhancement_v13"
SCHEMA = "rag-corpus-inventory/v1"


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 of a file, or '' if unreadable."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except (OSError, PermissionError):
        return ""


def corpus_entry_stats(kb_corpus: dict) -> dict:
    """Summary of the kb_corpus.json registry."""
    files_raw = kb_corpus.get("files", [])
    types: dict[str, int] = {}
    sources: dict[str, int] = {}
    statuses: dict[str, int] = {}
    missing_date = 0
    missing_source = 0
    missing_title = 0
    for entry in files_raw:
        t = entry.get("type", "UNKNOWN")
        types[t] = types.get(t, 0) + 1
        s = entry.get("source", "UNKNOWN")
        sources[s] = sources.get(s, 0) + 1
        st = entry.get("status", "UNKNOWN")
        statuses[st] = statuses.get(st, 0) + 1
        if not entry.get("date"):
            missing_date += 1
        if not entry.get("source"):
            missing_source += 1
        if not entry.get("title"):
            missing_title += 1
    return {
        "total_entries": len(files_raw),
        "dir_count": len(kb_corpus.get("dirs", [])),
        "by_type": dict(sorted(types.items())),
        "by_source": dict(sorted(sources.items())),
        "by_status": dict(sorted(statuses.items())),
        "missing_date": missing_date,
        "missing_source": missing_source,
        "missing_title": missing_title,
    }


def scan_literature_files(notes_dir: Path) -> list[dict]:
    """Scan all files the RAG pipeline can ingest, per _literature_doc + _iter_corpus_files.

    For each file register:
      - path (relative to notes_dir)
      - absolute path
      - SHA-256 content hash
      - file size
      - last modified (ISO UTC)
      - source_tier (from source_tier_of)
      - is_literature (passes _literature_doc)
      - extracted_status: whether we could decode UTF-8 text
      - text_sample_hash: SHA-256 of first 800 chars for tier classification
      - ingested_at: from rag_library_state.json if known, else UNKNOWN
      - url: from rag_library_state.json if known, else UNKNOWN
      - title: from rag_library_state.json or kb_corpus.json if known, else UNKNOWN
    """
    # Load state metadata for cross-reference
    state: dict = {}
    state_path = notes_dir / "rag_library_state.json"
    if state_path.exists():
        try:
            state = json.loads(state_path.read_bytes())
        except (json.JSONDecodeError, OSError):
            state = {}

    # Load kb_corpus entries for title/source metadata
    corpus_titles: dict[str, str] = {}
    corpus_path = notes_dir / "kb_corpus.json"
    if corpus_path.exists():
        try:
            kb = json.loads(corpus_path.read_bytes())
            for entry in kb.get("files", []):
                fname = entry.get("file", "")
                if fname:
                    corpus_titles[fname] = entry.get("title", "UNKNOWN")
        except (json.JSONDecodeError, OSError):
            pass

    from certalpha.rag_usage import Usage
    usage = Usage(notes_dir)
    files_raw = _iter_corpus_files(str(notes_dir), purpose="metadata_only", usage=usage)
    results: list[dict] = []
    seen_abs: set[str] = set()

    for abspath_str in sorted(files_raw):
        abs_path = Path(abspath_str).resolve()
        # Dedup by resolved absolute path
        abs_s = str(abs_posix(abs_path))
        if abs_s in seen_abs:
            continue
        seen_abs.add(abs_s)

        # Compute relative path like get_index() does for _literature_doc check
        try:
            rel_posix = abs_path.relative_to(notes_dir).as_posix()
        except ValueError:
            # File outside notes_dir; use basename
            rel_posix = abs_path.name

        raw = None
        raw_str = ""
        extract_status = "metadata_only"
        if usage.allows(rel_posix):
            try:
                raw = abs_path.read_bytes()
                raw_str = raw.decode("utf-8")
                extract_status = "extracted" if raw_str.strip() else "empty"
            except OSError:
                extract_status = "unreadable"
            except UnicodeDecodeError:
                extract_status = "invalid_utf8"
        content_hash = hashlib.sha256(raw).hexdigest() if raw is not None else ""
        is_lit = _literature_doc(rel_posix)
        text_sample = raw_str[:800]

        # source tier
        tier, tier_status = source_tier_of(rel_posix, text_sample)
        extracted = bool(raw_str.strip())

        # Cross-reference state
        state_key = None
        for sid, sdata in state.get("originals", {}).items():
            if sdata.get("doc", "").replace("\\", "/") == rel_posix:
                state_key = sid
                break
        if state_key:
            sdata = state["originals"][state_key]
            ingested_at = sdata.get("ingested_at", "UNKNOWN")
            url = sdata.get("url", "UNKNOWN")
            title = sdata.get("title", corpus_titles.get(rel_posix) or corpus_titles.get(rel_posix.split("/")[-1], "UNKNOWN"))
            method_review_status = sdata.get("method_review_status", "UNKNOWN")
            claim_status = sdata.get("claim_status", "UNKNOWN")
            pdf_sha = (
                sdata.get("files", {})
                .get(f"rag_pdfs/{sdata.get('pdf','')}", "UNKNOWN")
            )
        else:
            ingested_at = "UNKNOWN"
            url = "UNKNOWN"
            title = corpus_titles.get(rel_posix) or corpus_titles.get(rel_posix.split("/")[-1], "UNKNOWN")
            method_review_status = "UNKNOWN"
            claim_status = "UNKNOWN"
            pdf_sha = "UNKNOWN"

        # Check duplicate content
        duplicate_abs = None
        for existing in results:
            if existing.get("content_sha256") == content_hash and content_hash:
                duplicate_abs = existing.get("abs_path")
                break

        record = {
            "rel_path": rel_posix,
            "abs_path": abs_s,
            "content_sha256": content_hash,
            "size_bytes": abs_path.stat().st_size,
            "usage_level": usage.level(rel_posix),
            "extract_status": extract_status,
            "last_modified_utc": (
                datetime.fromtimestamp(abs_path.stat().st_mtime, tz=timezone.utc)
                .isoformat() if abs_path.exists() else "UNKNOWN"
            ),
            "is_literature": is_lit,
            "source_tier": tier,
            "tier_status": tier_status,
            "extracted_text": extracted,
            "text_length_chars": len(raw_str),
            "title": title,
            "url": url,
            "ingested_at": ingested_at,
            "method_review_status": method_review_status,
            "claim_status": claim_status,
            "pdf_sha256": pdf_sha,
            "duplicate_of": duplicate_abs,
        }
        results.append(record)

    return results


def abs_posix(p: Path) -> str:
    """Normalise a resolved path to POSIX separators."""
    return str(p).replace("\\", "/")


def scan_rag_pdfs(notes_dir: Path) -> list[dict]:
    """List PDF files in rag_pdfs/ (metadata only)."""
    pdf_dir = notes_dir / "rag_pdfs"
    if not pdf_dir.is_dir():
        return []
    results = []
    from certalpha.rag_usage import Usage
    usage = Usage(notes_dir)
    for p in sorted(pdf_dir.glob("*.pdf")):
        results.append({
            "filename": p.name,
            "abs_path": abs_posix(p.resolve()),
            "size_bytes": p.stat().st_size,
            "content_sha256": sha256_file(p) if usage.allows(p.relative_to(notes_dir)) else "",
            "last_modified_utc": datetime.fromtimestamp(
                p.stat().st_mtime, tz=timezone.utc
            ).isoformat(),
        })
    return results


def build_inventory() -> dict:
    """Main inventory builder."""
    notes = _NOTES_DIR
    if not notes.is_dir():
        print(f"FATAL: NOTES_DIR not found: {notes}", file=sys.stderr)
        sys.exit(1)

    print(f"[v13] Notes directory: {notes}")
    print(f"[v13] Output directory: {_OUTPUT_DIR}")

    # Ensure output dir exists so callers (tests) can find generated files
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Corpus registry ────────────────────────────────────────────────────
    kb_corpus_raw: dict = {}
    if (notes / "kb_corpus.json").exists():
        try:
            kb_corpus_raw = json.loads((notes / "kb_corpus.json").read_bytes())
        except (json.JSONDecodeError, OSError) as e:
            print(f"[v13] WARNING: Cannot parse kb_corpus.json: {e}")
    corpus_stats = corpus_entry_stats(kb_corpus_raw)

    # ── File scan ───────────────────────────────────────────────────────────
    lit_files = scan_literature_files(notes)
    pdf_files = scan_rag_pdfs(notes)

    # Deduplicate content
    dedup_map: dict[str, list[dict]] = {}
    for f in lit_files:
        h = f["content_sha256"]
        if h:
            dedup_map.setdefault(h, []).append(f)

    content_duplicates = {h: items for h, items in dedup_map.items() if len(items) > 1}

    # Coverage summary
    lit_count = sum(1 for f in lit_files if f["is_literature"])
    non_lit_count = len(lit_files) - lit_count
    has_pdf_state = sum(1 for f in lit_files if f["pdf_sha256"] != "UNKNOWN")
    extracted_count = sum(1 for f in lit_files if f["extracted_text"])

    # Segment/chunk status: track whether the file was ingested into the production
    # index (ingested_at != "UNKNOWN") and whether it has been segmented/chunked.
    # Both are "UNKNOWN" unless there is explicit evidence in state.
    ingested_count = sum(1 for f in lit_files if f["ingested_at"] != "UNKNOWN")
    has_segments = sum(
        1 for f in lit_files
        if f.get("method_review_status", "UNKNOWN") != "UNKNOWN"
        or f.get("claim_status", "UNKNOWN") != "UNKNOWN"
    )

    # License/permission status: source_tier and tier_status capture the existing
    # classification.  Explicit permission evidence is "UNKNOWN" unless the state
    # records it.  No inference of "proven extractable" or "proven indexed".
    tier_counts: dict[str, int] = {}
    for f in lit_files:
        t = f.get("source_tier", "UNKNOWN")
        tier_counts[t] = tier_counts.get(t, 0) + 1

    inventory = {
        "schema": SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "notes_dir": abs_posix(notes),
        "corpus_registry": corpus_stats,
        "files": {
            "literature_files_in_rag_pipeline": lit_count,
            "non_literature_files_skipped_by_literature_only": non_lit_count,
            "rag_pdfs_available_for_cross_ref": len(pdf_files),
            "files_with_linked_pdf_sha_in_state": has_pdf_state,
            "files_with_extracted_utf8_text": extracted_count,
            "literature_files_with_ingestion_proof": ingested_count,
            "files_with_cited_segments_or_claims": has_segments,
            "total_files_scanned": len(lit_files),
        },
        "permission_and_licensing": {
            "description": (
                "Tier classification from source_tier_of().  'UNKNOWN' means no "
                "licensing/permission evidence was found in state files.  No inference "
                "of 'proven extractable' or 'proven indexed' is made here."
            ),
            "literature_by_source_tier": tier_counts,
        },
        "content_collisions": {
            "count": len(content_duplicates),
            "details": {
                h: [item["rel_path"] for item in items]
                for h, items in content_duplicates.items()
            },
        },
        "candidates": lit_files,
        "pdf_inventory": pdf_files,
    }
    return inventory


def write_report(inv: dict, out_dir: Path) -> None:
    """Write human-readable inventory report."""
    lines = []
    lines.append("=" * 72)
    lines.append("CertAlpha RAG Corpus Enhancement v1.3 — Inventory Report")
    lines.append(f"Generated at: {inv['generated_at_utc']}")
    lines.append(f"Notes dir:    {inv['notes_dir']}")
    lines.append("=" * 72)
    lines.append("")

    cr = inv["corpus_registry"]
    lines.append("── Corpus Registry ──────────────────────────────────────")
    lines.append(f"  Total kb_corpus entries: {cr['total_entries']}")
    lines.append(f"  Directory directives:    {cr['dir_count']}")
    lines.append(f"  By type: {cr['by_type']}")
    lines.append(f"  By source: {cr['by_source']}")
    lines.append(f"  By status: {cr['by_status']}")
    lines.append(f"  Missing date:   {cr['missing_date']}")
    lines.append(f"  Missing source: {cr['missing_source']}")
    lines.append(f"  Missing title:  {cr['missing_title']}")
    lines.append("")

    fs = inv["files"]
    lines.append("── File Scan Coverage ────────────────────────────────────")
    lines.append(f"  Literature files (passes _literature_doc filter):  {fs['literature_files_in_rag_pipeline']}")
    lines.append(f"  Non-literature files (excluded by filter):         {fs['non_literature_files_skipped_by_literature_only']}")
    lines.append(f"  RAG PDFs available for cross-ref:                 {fs['rag_pdfs_available_for_cross_ref']}")
    lines.append(f"  Files with linked PDF SHA in state (evidence):    {fs['files_with_linked_pdf_sha_in_state']}")
    lines.append(f"  Files with extractable UTF-8 text:                {fs['files_with_extracted_utf8_text']}")
    lines.append(f"  Literature files with ingestion timestamp proof:  {fs['literature_files_with_ingestion_proof']}")
    lines.append(f"  Files with cited segments or claims:              {fs['files_with_cited_segments_or_claims']}")
    lines.append(f"  Total files scanned across all dirs:              {fs['total_files_scanned']}")
    lines.append("")
    lines.append("── Interpret ⚠ ─────────────────────────────────────────────")
    lines.append(f"  {fs['rag_pdfs_available_for_cross_ref']} = physical PDFs in rag_pdfs/ directory.")
    lines.append(f"  This is NOT the count of literature files linked to PDFs.")
    lines.append(f"  Only {fs['files_with_linked_pdf_sha_in_state']} literature files have evidence of a linked PDF")
    lines.append(f"  SHA256 in rag_library_state.json.")
    lines.append(f"  {fs['files_with_extracted_utf8_text']} = all scanned files whose bytes decode as UTF-8;")
    lines.append(f"  this includes non-literature files.  'Extractable text' does NOT")
    lines.append(f"  imply the file has been ingested or indexed.")
    lines.append(f"  {fs['literature_files_with_ingestion_proof']} literature files have a non-UNKNOWN ingested_at.")
    lines.append(f"  {fs['files_with_cited_segments_or_claims']} have non-UNKNOWN segment/claim status.")
    lines.append("")

    lines.append("── Permission / Licensing ─────────────────────────────────")
    pl = inv.get("permission_and_licensing", {})
    lines.append(f"  {pl.get('description', '')}")
    for tier, cnt in sorted(pl.get("literature_by_source_tier", {}).items()):
        lines.append(f"    {tier}: {cnt} files")
    lines.append("  NOTE: 'UNKNOWN' means no licensing evidence was found in state.")
    lines.append("  This classification reflects only the heuristic source_tier_of()")
    lines.append("  function, NOT verified permission grants.")
    lines.append("")

    dups = inv["content_collisions"]
    lines.append(f"── Content Collisions (same SHA-256) ───────────────────")
    lines.append(f"  Collisions detected: {dups['count']}")
    if dups["details"]:
        for h, paths in dups["details"].items():
            lines.append(f"  [{h[:12]}...]")
            for p in paths:
                lines.append(f"      {p}")
    else:
        lines.append("  (none)")
    lines.append("")

    lines.append("── Candidate File Details (first 20 literature only) ────")
    shown = 0
    for f in inv["candidates"]:
        if not f["is_literature"]:
            continue
        if shown >= 20:
            lines.append(f"  ... and {sum(1 for f2 in inv['candidates'] if f2['is_literature']) - 20} more")
            break
        shown += 1
        lines.append(f"  [{shown:3d}] {f['rel_path']}")
        lines.append(f"        SHA256: {f['content_sha256'][:16]}...")
        lines.append(f"        Size:   {f['size_bytes']} bytes")
        lines.append(f"        Tier:   {f['source_tier']} / {f['tier_status']}")
        lines.append(f"        Title:  {f['title'][:60]}")
        lines.append(f"        URL:    {f['url'][:60]}")
        lines.append(f"        PDF:    {'yes' if f['pdf_sha256'] != 'UNKNOWN' else 'no'}")
        lines.append(f"        Extracted: {f['extracted_text']} ({f['text_length_chars']} chars)")
        lines.append(f"        Ingested: {f['ingested_at']}")
        lines.append(f"        MethodReview: {f['method_review_status']}")
        lines.append(f"        Claim: {f['claim_status']}")
        lines.append(f"        Duplicate: {f['duplicate_of'] or 'none'}")
        lines.append("")

    lines.append("── PDF Inventory (rag_pdfs/ — first 20) ──────────────────")
    for i, pdf in enumerate(inv["pdf_inventory"][:20]):
        lines.append(f"  [{i+1:3d}] {pdf['filename']}")
        lines.append(f"        SHA256: {pdf['content_sha256'][:16]}...")
        lines.append(f"        Size:   {pdf['size_bytes']} bytes")
    remaining = max(0, len(inv["pdf_inventory"]) - 20)
    if remaining:
        lines.append(f"  ... and {remaining} more PDFs")
    lines.append("")

    lines.append("── SAMPLING NOTICE ───────────────────────────────────────")
    lines.append("  This report samples first 20 literature files and 20 PDFs.")
    lines.append("  Full listing is in candidate_inventory.json.")
    lines.append("  Coverage reflects files present at scan time only;")
    lines.append("  any files added/modified after scan are not captured.")
    lines.append("")

    lines.append("── UNDOCUMENTED INTENT ───────────────────────────────────")
    lines.append("  No changes to existing corpora, indexes, or thresholds.")
    lines.append("  This is a metadata inventory only.")
    lines.append("=" * 72)

    report_path = out_dir / "inventory_report.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[v13] Report written to {report_path}")


def main() -> None:
    """Entry point."""
    # ── Pre-checks ─────────────────────────────────────────────────────────
    if _OUTPUT_DIR.exists():
        print(
            f"FATAL: Output directory already exists: {_OUTPUT_DIR.resolve()}",
            file=sys.stderr,
        )
        print("Remove it manually or specify a different target.", file=sys.stderr)
        sys.exit(1)

    _OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    # ── Build inventory ─────────────────────────────────────────────────────
    t0 = time.time()
    inventory = build_inventory()
    elapsed = time.time() - t0

    # ── Write JSON ─────────────────────────────────────────────────────────
    json_path = _OUTPUT_DIR / "candidate_inventory.json"
    json_path.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"[v13] Inventory written to {json_path}")
    print(f"[v13] Elapsed: {elapsed:.2f}s")

    # ── Write report ───────────────────────────────────────────────────────
    write_report(inventory, _OUTPUT_DIR)

    # ── Summary to stdout ──────────────────────────────────────────────────
    fs = inventory["files"]
    print()
    print("=== INVENTORY SUMMARY ===")
    print(f"  Literature files:         {fs['literature_files_in_rag_pipeline']}")
    print(f"  Non-literature:           {fs['non_literature_files_skipped_by_literature_only']}")
    print(f"  PDFs available:           {fs['rag_pdfs_available_for_cross_ref']} (NOT all linked to lit files)")
    print(f"  Linked PDF SHA evidence:  {fs['files_with_linked_pdf_sha_in_state']}")
    print(f"  Ingestion proof:          {fs['literature_files_with_ingestion_proof']}")
    print(f"  Content collisions:       {inventory['content_collisions']['count']}")
    print(f"  Total scanned:            {fs['total_files_scanned']}")
    print(f"  Output dir:               {_OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()