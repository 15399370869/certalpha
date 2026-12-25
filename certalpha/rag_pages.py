"""Page lookup for evidence excerpts (sidecar-derived, never authoritative).

The retrieval layer already records exact Markdown character offsets.  Those
offsets cannot be turned into PDF page numbers directly because the note is a
derived artefact.  Where a page-level text sidecar (`<pdf>.pages.json`) exists,
this module locates an excerpt by exact normalised text matching and reports
the page it came from.

Deliberate limits
-----------------
* Match full fragments after NFC and whitespace normalisation, preserving signs,
  decimals, units and punctuation and requiring a unique candidate page.  No fuzzy matching, so a paraphrase gets no page number.
* The sidecar is a cache, not an authority.  `page_verified` stays False until
  knowledge_model re-extracts the PDF and re-checks the byte hashes.
* A missing PDF, malformed sidecar or unmatched excerpt returns None.  It never
  guesses a page from position or heading order.
"""
from __future__ import annotations

import hashlib
import unicodedata
import json
import re
from collections import OrderedDict
from pathlib import Path

SCHEMA = "certalpha-pdf-page-store-v1"
_PDF_FIELD = re.compile(r"\*\*PDF\*\*\s*[:：]\s*([^\n]+)")
_CACHE: OrderedDict = OrderedDict()
_CACHE_MAX = 8


def normalise(text: str) -> str:
    s = " ".join(unicodedata.normalize("NFC", text or "").split())
    return re.sub(r"(?<=[\u3400-\u9fff]) (?=[\u3400-\u9fff])", "", s)


class PageLocator:
    """Normalised page texts with a conservative exact-match locator."""

    def __init__(self, pages: list[dict], pdf_name: str = ""):
        self.pdf_name = pdf_name
        self._pages: list[tuple[int, str]] = []
        for index, page in enumerate(pages, 1):
            number = int((page or {}).get("page_number") or index)
            self._pages.append((number, normalise(str((page or {}).get("text") or ""))))

    @classmethod
    def from_sidecar(cls, path: str | Path) -> "PageLocator | None":
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
            return None
        pages = payload.get("pages")
        if not isinstance(pages, list) or not pages:
            return None
        return cls(pages, str(payload.get("pdf_name") or ""))

    def locate(self, excerpt: str, *, min_chars: int = 16) -> tuple[int, int] | None:
        hits = self.matching_pages(excerpt, min_chars)
        return (hits[0], len(normalise(excerpt))) if len(hits) == 1 else None

    def matching_pages(self, excerpt, min_chars=16):
        value = normalise(excerpt)
        if len(value) < min_chars:
            return []
        # Numeric boundaries matter even in an otherwise verbatim phrase.
        before = r"(?<![0-9.,+%−-])" if value[0].isdigit() else ""
        after = r"(?![0-9A-Za-z%]|[.,][0-9])" if value[-1].isdigit() else r"(?![A-Za-z0-9])" if re.match(r"[A-Za-z]",value[-1]) else ""
        pattern = re.compile(before + re.escape(value) + after)
        return [number for number, text in self._pages if pattern.search(text)]


def _note_pdf_name(note_path: Path, expected_sha: str = "") -> str:
    try:
        raw = note_path.read_bytes()
        if re.fullmatch("[0-9a-f]{64}",expected_sha) and hashlib.sha256(raw).hexdigest() != expected_sha:
            return ""
        head = raw.decode("utf8",errors="replace")[:4000]
    except OSError:
        return ""
    match = _PDF_FIELD.search(head)
    if not match:
        return ""
    name = match.group(1).strip().strip("`").strip()
    if not name.lower().endswith(".pdf") or Path(name).name != name:
        return ""
    return name


def sidecar_for_doc(notes_dir: str | Path, doc: str,
                    document_sha256: str = "") -> PageLocator | None:
    """Load (and cache) the page locator for a paper-mine note, if present."""
    root = Path(notes_dir)
    note = root / doc
    from .rag_usage import Usage
    usage = Usage(root)
    if not usage.allows(doc):
        return None
    pdf_name = _note_pdf_name(note, document_sha256)
    if not pdf_name:
        return None
    sidecar = root / "rag_pdfs" / (pdf_name + ".pages.json")
    if not usage.allows(sidecar.relative_to(root)) or not sidecar.exists():
        return None
    raw = sidecar.read_bytes()
    key = (str(note.resolve()), document_sha256, hashlib.sha256(raw).hexdigest())
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    try:
        payload = json.loads(raw)
        if payload.get("schema") != SCHEMA or payload.get("pdf_name") != pdf_name:
            return None
        locator = PageLocator(payload["pages"], pdf_name)
    except (ValueError, TypeError, AttributeError, KeyError):
        return None
    if locator is None:
        return None
    _CACHE[key] = locator
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return locator


def locate_excerpt(notes_dir: str | Path, doc: str, document_sha256: str,
                   excerpt: str) -> dict:
    """Return page fields for an evidence entry; empty when unmatched."""
    locator = sidecar_for_doc(notes_dir, doc, document_sha256)
    if locator is None:
        return {"page_number": None, "page_locator": "", "page_verified": False}
    hit = locator.locate(excerpt)
    if hit is None:
        return {"page_number": None, "page_locator": "ambiguous" if len(locator.matching_pages(excerpt)) > 1 else "", "page_verified": False}
    page, chars = hit
    return {"page_number": page,
            "page_locator": f"pdf_sidecar_text_match:{chars}",
            "page_verified": False}
