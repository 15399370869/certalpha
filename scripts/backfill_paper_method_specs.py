"""Conservatively backfill method specs for legacy RAG paper cards.

Only cards whose recorded local PDF exists, passes the PDF verifier, and (when
present) matches the recorded digest are migrated.  The paper identity is
always ``pdf:<full SHA256>``; provider/source identifiers remain separate.
Cards that cannot be proven against local bytes are reported and left intact.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from certalpha._paths import NOTES_DIR
from certalpha.paper_miner import (
    DocMeta,
    _verify_pdf_file,
    ensure_paper_method_spec,
    ensure_pdf_page_store,
    pdf_dir,
)


_META_RE = re.compile(r"^- \*\*(?P<key>[^*]+)\*\*: ?(?P<value>.*)$", re.M)


def _metadata(text: str) -> dict[str, str]:
    return {m.group("key").strip(): m.group("value").strip()
            for m in _META_RE.finditer(text)}


def _title(text: str, fallback: str) -> str:
    match = re.search(r"^#\s+(?:\S+\s*:\s*)?(.*)$", text, re.M)
    return (match.group(1).strip() if match else fallback)


def _source_parts(raw: str) -> tuple[str, str]:
    for separator in (" — ", " · ", " - "):
        if separator in raw:
            source, url = raw.split(separator, 1)
            return source.strip(), url.strip()
    return "legacy", raw.strip()


def _derive_source_id(meta: dict[str, str], source: str, url: str) -> str:
    explicit = meta.get("Source ID", "").strip()
    if explicit:
        return explicit
    arxiv = re.search(r"arxiv\.org/(?:abs|pdf)/([^/?#]+)", url, re.I)
    if arxiv:
        return f"arxiv:{arxiv.group(1).removesuffix('.pdf')}"
    if source == "local_pdf" and url:
        return f"local:{url}"
    return ""


def _upsert_metadata(text: str, updates: dict[str, str]) -> str:
    lines = text.splitlines()
    found: set[str] = set()
    for idx, line in enumerate(lines):
        match = _META_RE.match(line)
        if match and match.group("key").strip() in updates:
            key = match.group("key").strip()
            lines[idx] = f"- **{key}**: {updates[key]}"
            found.add(key)
    missing = [key for key in updates if key not in found]
    if missing:
        insert_at = next((idx + 1 for idx, line in enumerate(lines)
                          if line.startswith("- **来源**:")), 1)
        lines[insert_at:insert_at] = [
            f"- **{key}**: {updates[key]}" for key in missing]
    suffix = "\n" if text.endswith("\n") else ""
    return "\n".join(lines) + suffix


def migrate_card(card: Path, notes_dir: Path, *, dry_run: bool = False) -> dict[str, Any]:
    text = card.read_text(encoding="utf-8")
    meta = _metadata(text)
    pdf_name = meta.get("PDF", "").strip()
    if not pdf_name or pdf_name in {"-", "missing", "None"}:
        return {"card": card.name, "status": "SKIPPED", "reason": "pdf_missing"}
    if Path(pdf_name).name != pdf_name:
        return {"card": card.name, "status": "SKIPPED", "reason": "pdf_name_unsafe"}
    root = Path(pdf_dir(str(notes_dir))).resolve()
    pdf_path = (root / pdf_name).resolve()
    if pdf_path.parent != root or not pdf_path.is_file():
        return {"card": card.name, "status": "SKIPPED", "reason": "pdf_not_found"}
    try:
        sha, size = _verify_pdf_file(str(pdf_path))
    except Exception as exc:  # noqa: BLE001
        return {"card": card.name, "status": "SKIPPED",
                "reason": f"pdf_invalid:{type(exc).__name__}"}
    recorded = meta.get("PDF SHA256", "").lower().strip()
    if recorded and recorded not in {"-", "none", "missing"} and recorded != sha:
        return {"card": card.name, "status": "SKIPPED",
                "reason": "recorded_pdf_sha256_mismatch"}
    source, source_url = _source_parts(meta.get("来源", ""))
    source_id = _derive_source_id(meta, source, source_url)
    if dry_run:
        return {"card": card.name, "status": "ELIGIBLE",
                "paper_id": f"pdf:{sha}", "source_id": source_id}
    doc = DocMeta(
        title=_title(text, card.stem), source=source, source_url=source_url,
        source_id=source_id, paper_id=f"pdf:{sha}", pdf_name=pdf_name,
        pdf_sha256=sha, pdf_bytes=size, pdf_verified=True,
    )
    try:
        ensure_pdf_page_store(doc, notes_dir=str(notes_dir), strict=True)
        ensure_paper_method_spec(doc, notes_dir=str(notes_dir), strict=True)
    except Exception as exc:  # noqa: BLE001
        return {"card": card.name, "status": "QUARANTINED",
                "reason": f"method_spec_failed:{type(exc).__name__}:{str(exc)[:160]}"}
    updated = _upsert_metadata(text, {
        "Source ID": doc.source_id,
        "Paper ID": doc.paper_id,
        "PDF SHA256": doc.pdf_sha256,
        "PDF字节数": str(doc.pdf_bytes),
        "页级原文侧车": doc.page_store_name,
        "页侧车 SHA256": doc.page_store_sha256,
        "论文方法规格": doc.method_spec_name,
        "方法规格 SHA256": doc.method_spec_sha256,
        "方法规格状态": doc.method_spec_status,
    })
    card.write_text(updated, encoding="utf-8")
    return {"card": card.name, "status": "MIGRATED",
            "paper_id": doc.paper_id, "source_id": doc.source_id,
            "method_spec_name": doc.method_spec_name}


def backfill_cards(notes_dir: str | Path, *, dry_run: bool = False) -> dict[str, Any]:
    root = Path(notes_dir)
    rows = []
    for card in sorted(root.glob("papermine_*.md")):
        try:
            rows.append(migrate_card(card, root, dry_run=dry_run))
        except Exception as exc:  # noqa: BLE001
            rows.append({"card": card.name, "status": "QUARANTINED",
                         "reason": f"unexpected:{type(exc).__name__}:{str(exc)[:160]}"})
    counts: dict[str, int] = {}
    for row in rows:
        status = str(row["status"])
        counts[status] = counts.get(status, 0) + 1
    return {"notes_dir": str(root.resolve()), "dry_run": dry_run,
            "counts": counts, "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Backfill hash-bound paper method specs into legacy RAG cards")
    parser.add_argument("--notes-dir", default=NOTES_DIR)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", default="")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    report = backfill_cards(args.notes_dir, dry_run=args.dry_run)
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        Path(args.report).write_text(payload + "\n", encoding="utf-8")
    if args.verbose:
        print(payload)
    else:
        print(json.dumps({"notes_dir": report["notes_dir"],
                          "dry_run": report["dry_run"],
                          "counts": report["counts"]},
                         ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
