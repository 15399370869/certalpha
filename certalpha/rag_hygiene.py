"""Corpus hygiene for the literature RAG: duplicate identity and orphan sidecars.

Two problems observed on the production corpus (2026-12-02 inventory):

* 90 PDFs on disk but only 80 unique SHA-256 values (8 duplicate groups).  The
  same paper is often stored as `1801.01777.pdf`, `1801_01777_pdf.pdf` and a
  renamed title copy.
* 179 `*.pages.json` / `*.method_spec.json` sidecars exist for 90 PDFs, leaving
  92 sidecars whose source PDF was deleted or renamed.

Duplicate content is not harmless: `build_evidence_packet` keeps at most one
chunk per document, so a duplicate document consumes a top-k slot that a
different paper could have used, and duplicate text shifts IDF.

This module is intentionally conservative:

* `dedupe_chunks` only removes exact duplicates (identical document bytes or
  identical whitespace-normalised chunk text).  Near-duplicates are reported,
  never silently dropped.
* `orphan_sidecars` only reports; `move_orphans_to_trash` moves files into a
  timestamped `_orphan_trash/` directory instead of deleting them.
* Nothing here changes source tiers or grants evidence permission.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

_WS = re.compile(r"\s+")
_SIDECAR_SUFFIXES = (".pages.json", ".method_spec.json")


def _sha256_file(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def _doc_priority(doc: str) -> tuple[int, int, str]:
    """Prefer curated cards over raw full-text dumps, then the shorter path.

    `papermine_original_*.md` is the raw PDF text extraction; the generated
    card (`papermine_<date>_<title>.md`) carries provenance and review fields.
    Keeping the card is therefore the better canonical document.
    """
    name = Path(doc).name
    return (1 if name.startswith("papermine_original_") else 0, len(doc), doc)


def _text_digest(chunk) -> str:
    norm = _WS.sub(" ", (getattr(chunk, "text", "") or "").lower()).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def dedupe_chunks(chunks: list) -> tuple[list, dict]:
    """Drop exact duplicate documents/texts, deterministically.

    Two passes keep the rule easy to audit:
      1. for identical document bytes choose one canonical document;
      2. for identical whitespace-normalised text choose one canonical document.

    Input order is preserved for surviving chunks so offsets and ranking stay
    stable.  Near-duplicates are deliberately left alone.
    """
    docs_by_sha: dict[str, set[str]] = defaultdict(set)
    docs_by_text: dict[str, set[str]] = defaultdict(set)
    for chunk in chunks:
        sha = getattr(chunk, "document_sha256", "") or ""
        if sha:
            docs_by_sha[sha].add(chunk.doc)
        docs_by_text[_text_digest(chunk)].add(chunk.doc)

    canonical_by_sha = {sha: min(docs, key=_doc_priority)
                        for sha, docs in docs_by_sha.items() if len(docs) > 1}
    canonical_by_text = {digest: min(docs, key=_doc_priority)
                         for digest, docs in docs_by_text.items() if len(docs) > 1}

    kept, duplicate_documents, duplicate_texts = [], 0, 0
    kept_docs: set[str] = set()
    for chunk in chunks:
        sha = getattr(chunk, "document_sha256", "") or ""
        canonical = canonical_by_sha.get(sha)
        if canonical is not None and chunk.doc != canonical:
            duplicate_documents += 1
            continue
        canonical_text = canonical_by_text.get(_text_digest(chunk))
        if canonical_text is not None and chunk.doc != canonical_text:
            duplicate_texts += 1
            continue
        kept.append(chunk)
        kept_docs.add(chunk.doc)

    return kept, {
        "chunks_in": len(chunks),
        "chunks_out": len(kept),
        "docs_out": len(kept_docs),
        "duplicate_documents": duplicate_documents,
        "duplicate_texts": duplicate_texts,
    }


@dataclass(frozen=True)
class PdfInventory:
    pdf_count: int
    unique_sha: int
    duplicate_groups: int
    duplicate_files: int
    sidecars: int
    pdf_with_page_store: int
    pdf_without_page_store: int
    orphan_page_stores: int
    orphan_method_specs: int

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def pdf_inventory(notes_dir: str | os.PathLike) -> PdfInventory:
    root = Path(notes_dir) / "rag_pdfs"
    pdfs = {p.name: p for p in root.glob("*.pdf")}
    pages = {p.name[:-len(".pages.json")]: p for p in root.glob("*.pages.json")}
    specs = {p.name[:-len(".method_spec.json")]: p
             for p in root.glob("*.method_spec.json")}
    by_sha: dict[str, list[str]] = defaultdict(list)
    from .rag_usage import Usage
    usage = Usage(notes_dir)
    for name, path in pdfs.items():
        if usage.allows("rag_pdfs/"+name):
            digest = _sha256_file(path)
            if digest:
                by_sha[digest].append(name)
    dup = {h: names for h, names in by_sha.items() if len(names) > 1}
    return PdfInventory(
        pdf_count=len(pdfs),
        unique_sha=len(by_sha),
        duplicate_groups=len(dup),
        duplicate_files=sum(len(v) - 1 for v in dup.values()),
        sidecars=len(pages) + len(specs),
        pdf_with_page_store=len(set(pdfs) & set(pages)),
        pdf_without_page_store=len(set(pdfs) - set(pages)),
        orphan_page_stores=len(set(pages) - set(pdfs)),
        orphan_method_specs=len(set(specs) - set(pdfs)),
    )


def orphan_sidecars(notes_dir: str | os.PathLike) -> list[Path]:
    root = Path(notes_dir) / "rag_pdfs"
    pdfs = {p.name for p in root.glob("*.pdf")}
    out = []
    for suffix in _SIDECAR_SUFFIXES:
        for path in root.glob(f"*{suffix}"):
            base = path.name[:-len(suffix)]
            if base not in pdfs:
                out.append(path)
    return sorted(out)


def move_orphans_to_trash(notes_dir: str | os.PathLike,
                          *, apply: bool = False) -> dict:
    """Move orphan sidecars into `rag_pdfs/_orphan_trash/<timestamp>/`.

    Dry-run by default.  Moving (not deleting) keeps the operation reversible,
    and the returned receipt lists every destination path.
    """
    orphans = orphan_sidecars(notes_dir)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    trash = Path(notes_dir) / "rag_pdfs" / "_orphan_trash" / stamp
    receipt = {"apply": bool(apply), "count": len(orphans),
               "trash_dir": str(trash), "moved": []}
    if not apply:
        receipt["candidates"] = [str(p) for p in orphans]
        return receipt
    for src in orphans:
        dest = trash / src.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest = trash / f"{src.stem}.{_sha256_file(src)[:8]}{src.suffix}"
        src.replace(dest)
        receipt["moved"].append({"from": str(src), "to": str(dest)})
    return receipt


def _shingle_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+", "", text)
    return re.sub(r"[^0-9a-z\u3400-\u4dbf\u4e00-\u9fff]+", "", text)


def near_duplicate_pairs(chunks: list, *, threshold: float = 0.85,
                         sample: int = 256, max_pairs: int = 200) -> dict:
    """Report near-duplicate documents; never drop them.

    Character 5-gram Jaccard is computed on a deterministic sample of at most
    ``sample`` shingles per document.  The result is explicitly approximate and
    is only an editorial report: the index still keeps these documents.
    """
    if not 0.5 <= threshold <= 1.0:
        raise ValueError("near-duplicate threshold must be in [0.5, 1.0]")
    texts: dict[str, str] = {}
    shas: dict[str, set[str]] = defaultdict(set)
    for chunk in chunks:
        texts[chunk.doc] = texts.get(chunk.doc, "") + "\n" + (chunk.text or "")
        if getattr(chunk, "document_sha256", ""):
            shas[chunk.doc].add(chunk.document_sha256)

    signatures: dict[str, tuple[set[str], int, bool]] = {}
    for doc, text in texts.items():
        normalised = _shingle_text(text)
        if len(normalised) < 50:
            continue
        grams = {normalised[i:i + 5] for i in range(len(normalised) - 4)}
        sampled = len(grams) > sample
        if sampled:
            # Sample by a content hash, not by position: two documents of
            # slightly different length must select the same shingles when
            # their content overlaps.  Positional stepping breaks that.
            grams = set(sorted(grams, key=lambda g: hashlib.sha256(
                g.encode("utf-8")).hexdigest())[:sample])
        signatures[doc] = (grams, len(normalised), sampled)

    docs = sorted(signatures)
    compared, pairs = 0, []
    for i, left in enumerate(docs):
        left_grams, left_len, left_sampled = signatures[left]
        for right in docs[i + 1:]:
            right_grams, right_len, right_sampled = signatures[right]
            if max(left_len, right_len) > min(left_len, right_len) * 1.6:
                continue
            compared += 1
            union = left_grams | right_grams
            if not union:
                continue
            jaccard = len(left_grams & right_grams) / len(union)
            if jaccard >= threshold:
                pairs.append({
                    "doc_a": left,
                    "doc_b": right,
                    "jaccard": round(jaccard, 4),
                    "same_sha256": bool(shas.get(left, set()) & shas.get(right, set())),
                    "chars_a": left_len,
                    "chars_b": right_len,
                    "sampled": bool(left_sampled or right_sampled),
                    "action": "report_only",
                })
    pairs.sort(key=lambda item: (-item["jaccard"], item["doc_a"], item["doc_b"]))
    return {
        "schema": "rag-near-duplicates/v1",
        "threshold": threshold,
        "sample_shingles": sample,
        "documents": len(signatures),
        "compared_pairs": compared,
        "pair_count": len(pairs),
        "truncated": len(pairs) > max_pairs,
        "pairs": pairs[:max_pairs],
        "note": "approximate shingle Jaccard; editorial report only, no deletion",
    }


def corpus_report(notes_dir: str | os.PathLike) -> dict:
    """Fast, read-only hygiene snapshot (no index build)."""
    root = Path(notes_dir)
    registry = root / "kb_corpus.json"
    entries = []
    if registry.exists():
        try:
            entries = json.loads(registry.read_text(encoding="utf-8")).get("files", [])
        except (json.JSONDecodeError, OSError):
            entries = []
    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "notes_dir": str(root),
        "pdf": pdf_inventory(root).to_dict(),
        "registry_file_entries": len(entries),
        "orphan_sidecars": len(orphan_sidecars(root)),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="RAG corpus hygiene (read-only by default)")
    parser.add_argument("--root", default=None, help="data directory (defaults to certalpha data)")
    parser.add_argument("--apply", action="store_true",
                        help="move orphan sidecars to _orphan_trash (default: dry-run)")
    args = parser.parse_args(argv)
    if args.root:
        root = args.root
    else:
        from ._paths import NOTES_DIR
        root = NOTES_DIR
    report = corpus_report(root)
    report["orphan_move"] = move_orphans_to_trash(root, apply=args.apply)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
