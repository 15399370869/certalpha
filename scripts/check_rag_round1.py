"""Read-only smoke test with real original records and the same retrieval path as chat."""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certalpha._paths import NOTES_DIR
from certalpha.rag_evidence import get_index, build_evidence_packet


def evaluate(root):
    root = Path(root)
    ix = get_index(str(root))
    receipts = ix.original_receipts
    cases = []
    selected = [r for r in json.loads((root / "rag_library_state.json").read_bytes())["originals"].values()
                if r["title"] in {"Is Factor Momentum More than Stock Momentum?",
                                  "Neural Network-based Automatic Factor Construction",
                                  "Capital Asset Pricing Model with Size Factor and Normalizing by Volatility Index"}]
    for row in selected:
        dt = datetime.fromisoformat(row["ingested_at"])
        for phase, cutoff in [("before", dt - timedelta(microseconds=1)), ("at", dt)]:
            pkt = build_evidence_packet(row["title"], ix, as_of=cutoff.isoformat())
            hits = pkt["entries"]
            hit = next((h for h in hits if h["doc"] == row["doc"]), None)
            ids = [h["availability_receipt"]["paper_id"] for h in hits]
            fragments_ok = all(all((root / h["doc"]).read_bytes().decode("utf8")[f["char_start"]:f["char_end"]]
                                   == f["text"] for f in h["fragments"]) for h in hits)
            ok = bool(hit) == (phase == "at") and fragments_ok and len(ids) == len(set(ids))
            if hit:
                ok &= hit["retrieval_confidence"] == "exact_title"
            ok &= all(datetime.fromisoformat(h["available_at"]) <= cutoff
                      and not h["permissions"]["formal_claim_support"] for h in hits)
            cases.append(dict(query=row["title"], phase=phase, as_of=cutoff.isoformat(),
                              target=row["doc"], target_found=bool(hit), source_ids=ids,
                              match_kind=hit["retrieval_confidence"] if hit else None,
                              exact_fragments=fragments_ok, passed=ok))
    scope = build_evidence_packet("factor momentum A股 扣费后 是否有效", ix,
                                  as_of="2026-12-10T00:00:00+08:00")
    scope_safe = all(not h["permissions"]["empirical_generalization"]
                     for h in scope["entries"])
    # An excerpt-location check separate from title/identity matching.
    # Verify a returned line directly against the stored PDF bytes.
    import pymupdf
    import unicodedata
    def norm(s):
        return " ".join(unicodedata.normalize("NFKC", s).split())
    momentum = next(r for r in selected if r["title"] == "Is Factor Momentum More than Stock Momentum?")
    body_query = "Using a sample of 72 factors documented in the literature"
    body = build_evidence_packet(body_query, ix, as_of=momentum["ingested_at"])
    verified_lines = []
    with pymupdf.open(root / "rag_pdfs" / momentum["pdf"]) as pdf:
        pages = [norm(page.get_text()) for page in pdf]
        for entry in body["entries"]:
            if entry["doc"] != momentum["doc"] or entry["retrieval_confidence"] not in {"strong", "exact_text"}:
                continue
            for f in entry["fragments"]:
                line = norm(f["text"])
                if len(line) < 45 or line.startswith(("#", "- **")):
                    continue
                matches = [i for i, page in enumerate(pages, 1) if line in page]
                if len(matches) == 1:
                    verified_lines.append(dict(char_start=f["char_start"], char_end=f["char_end"], pdf_page=matches[0]))
    return dict(corpus_version=ix.corpus_version, original_receipts=len(receipts), cases=cases,
                cross_market_hits=len(scope["entries"]), cross_market_permissions_ok=scope_safe if scope["entries"] else None,
                cross_market_coverage="covered" if scope["entries"] else "not_covered",
                body_lookup=dict(query=body_query, target=momentum["paper_id"], located=verified_lines),
                passed=len(cases) == 6 and all(c["passed"] for c in cases) and scope_safe and bool(verified_lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notes-dir", default=NOTES_DIR)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = evaluate(args.notes_dir)
    body = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        with args.out.open("x", encoding="utf8") as fp:
            fp.write(body + "\n")
    print(body)
    sys.exit(0 if result["passed"] else 1)
