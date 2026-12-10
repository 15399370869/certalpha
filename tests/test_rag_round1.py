import hashlib
import json
import os
from pathlib import Path
import pytest
from certalpha.rag_evidence import build_evidence_packet, get_index, render_packet


@pytest.fixture
def corpus_root(tmp_path):
    # Windows sandbox temp paths plus a 64-character digest can exceed MAX_PATH.
    return Path("//?/" + tmp_path.as_posix()) if os.name == "nt" else tmp_path


def save(path, obj):
    path.write_text(json.dumps(obj), encoding="utf8")


@pytest.mark.parametrize("bad", [None, "", "{}", '{"dirs":[{}]}', '{"dirs":[{"dir":".","include":"*.md"}]}'])
def test_registry_fails_closed(tmp_path, bad):
    (tmp_path / "papermine_example.md").write_text("factor research " * 30)
    if bad is not None:
        (tmp_path / "kb_corpus.json").write_text(bad)
    with pytest.raises((FileNotFoundError, ValueError)):
        get_index(str(tmp_path))


def original(root, data=b"# Factor momentum\nFactor momentum and stock momentum across equity portfolios."):
    digest = lambda b: hashlib.sha256(b).hexdigest()
    pdf = b"%PDF-test-fixture"
    sha = digest(pdf)
    name = "original_" + sha + ".pdf"
    doc = "papermine_original_" + sha + ".md"
    pages = b'{"schema":"certalpha-pdf-page-store-v1","pages":[]}'
    (root / "rag_pdfs").mkdir()
    for name_, raw in [(doc, data), ("rag_pdfs/"+name, pdf), ("rag_pdfs/"+name+".pages.json", pages),
                       ("papermine_later.md", data)]:
        (root / name_).write_bytes(raw)
    row = dict(doc=doc, pdf=name, page_store=name+".pages.json", paper_id="pdf:"+sha,
               ingested_at="2026-11-10T10:00:00+08:00",
               files={doc:digest(data), "rag_pdfs/"+name:sha, "rag_pdfs/"+name+".pages.json":digest(pages)})
    state = dict(schema="literature-library/v1", originals={sha:row}, trash=[])
    save(root / "rag_library_state.json", state)
    save(root / "kb_corpus.json", {"dirs":[{"dir":"."}]})
    return row, state


def packet(idx, when):
    return build_evidence_packet("Factor momentum and stock momentum across equity portfolios", idx, as_of=when)


def test_exact_title_is_identity_only_and_respects_cutoff(corpus_root):
    line = "# 原始文献: Title lookup"
    row, _ = original(corpus_root, (line + "\nUnreviewed results. " * 30).encode())
    ix = get_index(str(corpus_root))
    def lookup(q, when):
        return build_evidence_packet(q, ix, as_of=when)["entries"]
    assert not lookup("Title lookup", "2026-11-10T01:59:59Z")
    [entry] = lookup("Title lookup", row["ingested_at"])
    assert entry["excerpt"] == line and entry["retrieval_confidence"] == "exact_title"
    assert not entry["permissions"]["formal_claim_support"] and entry["page_number"] is None
    assert all(e["retrieval_confidence"] != "exact_title"
               for e in lookup("Title lookup applicable in China?", row["ingested_at"]))


def test_exact_pdf_text_has_version_offsets_and_no_future_copy(corpus_root):
    phrase = "This particular sample covered only domestic equities."
    body = ("# 原始文献: Equity sample\nmetadata record for the original version\n"
            "## PDF 原文第 1 页\nThe authors wrote: " + phrase + " Costs were omitted.")
    row, _ = original(corpus_root, body.encode())
    ix = get_index(str(corpus_root))
    assert not build_evidence_packet(phrase, ix, as_of="2026-11-10T01:59:59Z")["entries"]
    [hit] = build_evidence_packet(phrase, ix, as_of=row["ingested_at"])["entries"]
    [frag] = hit["fragments"]
    assert hit["retrieval_confidence"] == "exact_text" and hit["doc"] == row["doc"]
    assert body[frag["char_start"]:frag["char_end"]] == hit["excerpt"] == phrase
    assert not hit["conditions_complete"] and not hit["permissions"]["formal_claim_support"]


def test_only_exact_original_and_available_version(corpus_root):
    tmp_path = corpus_root
    row, _ = original(tmp_path)
    ix = get_index(str(tmp_path))
    assert not packet(ix, "2026-11-10T01:59:59Z")["entries"]
    p = packet(ix, "2026-11-10T02:00:00Z")
    assert p["retrieved_docs"] == [row["doc"]]
    assert p["entries"][0]["available_at"] == row["ingested_at"]
    assert row["paper_id"] in render_packet(p)
    assert not p["entries"][0]["permissions"]["empirical_generalization"]
    save(tmp_path / "kb_corpus.json", {"dirs":[]})
    empty = get_index(str(tmp_path))
    assert empty is not ix and not empty.chunks and not empty.original_receipts


@pytest.mark.parametrize("change", ["card", "pdf", "pages", "missing_pdf", "time", "naive", "no_receipt"])
def test_revocation_and_integrity_refresh(corpus_root, change):
    tmp_path = corpus_root
    row, state = original(tmp_path)
    ix = get_index(str(tmp_path))
    assert ix.original_receipts
    if change == "card":
        (tmp_path / row["doc"]).write_bytes(b"# Revised\nFactor momentum changed. " * 20)
    elif change in ("pdf", "pages", "missing_pdf"):
        path = tmp_path / "rag_pdfs" / row["pdf" if change != "pages" else "page_store"]
        if change == "missing_pdf":
            path.unlink()
        else:
            path.write_bytes(b"changed")
    else:
        if change == "no_receipt":
            state["originals"].clear()
        else:
            row["ingested_at"] = "invalid" if change == "time" else "2026-11-01"
        save(tmp_path / "rag_library_state.json", state)
    fresh = get_index(str(tmp_path))
    assert fresh is not ix and not fresh.original_receipts
    assert not packet(fresh, "2026-12-10T00:00:00+08:00")["entries"]
