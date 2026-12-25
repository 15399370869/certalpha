"""Local custody receipts. Never infer historical availability from publication metadata."""
from datetime import datetime
import hashlib
import json
import re


def original_receipts(root, state_bytes, manifest):
    """Return verified ingestion times for the exact catalogued original cards only."""
    if not state_bytes:
        return {}
    receipts = {}
    for sha, row in json.loads(state_bytes)["originals"].items():
        if not isinstance(row, dict) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            continue
        doc, pdf = f"papermine_original_{sha}.md", f"original_{sha}.pdf"
        card_hash = manifest.get(doc)
        files = row.get("files")
        if not (card_hash and isinstance(files, dict) and row.get("doc") == doc
                and row.get("pdf") == pdf and row.get("paper_id") == "pdf:" + sha
                and row.get("page_store") == pdf + ".pages.json"
                and files.get(doc) == card_hash and files.get("rag_pdfs/" + pdf) == sha):
            continue
        stamp = row.get("ingested_at")
        try:
            observed = datetime.fromisoformat(stamp)
            if observed.utcoffset() is None:
                continue
        except (ValueError, TypeError):
            continue
        # Validate current bytes before cache reuse. A damaged or removed source
        # disqualifies that original alone. Do not follow links outside the corpus.
        for name in (pdf, pdf + ".pages.json"):
            path = (root / "rag_pdfs" / name).resolve()
            path.relative_to(root)
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError:
                break
            if digest != files.get("rag_pdfs/" + name):
                break
        else:
            receipts[doc] = dict(available_at=stamp, paper_id=row["paper_id"],
                                 document_sha256=card_hash, basis="local_original_ingest")
    return receipts
