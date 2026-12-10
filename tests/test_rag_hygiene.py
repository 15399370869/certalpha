"""Corpus hygiene tests: duplicate identity and reversible orphan cleanup."""
import json
from dataclasses import dataclass

from certalpha.rag_hygiene import (corpus_report, dedupe_chunks, move_orphans_to_trash,
                                  near_duplicate_pairs, orphan_sidecars, pdf_inventory)


@dataclass
class C:
    doc: str
    text: str
    document_sha256: str = ""
    heading: str = "h"


def test_dedupe_prefers_curated_card_over_raw_text():
    chunks = [
        C("papermine_original_abc.md", "同一段正文。", "sha-1"),
        C("papermine_2026-01-01_Title.md", "同一段正文。", "sha-1"),
        C("other.md", "另一段正文。", "sha-2"),
    ]
    kept, stats = dedupe_chunks(chunks)
    assert [c.doc for c in kept] == ["papermine_2026-01-01_Title.md", "other.md"]
    assert stats["duplicate_documents"] == 1


def test_dedupe_exact_text_across_documents():
    chunks = [
        C("a.md", "重复的表格行。", "sha-a"),
        C("b.md", "重复的表格行。", "sha-b"),
    ]
    kept, stats = dedupe_chunks(chunks)
    assert len(kept) == 1
    assert stats["duplicate_texts"] == 1


def _pdf(root, name, payload=b"%PDF-1.4 test"):
    path = root / "rag_pdfs" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def test_pdf_inventory_and_orphans(tmp_path):
    _pdf(tmp_path, "a.pdf")
    _pdf(tmp_path, "a_copy.pdf")            # identical bytes
    _pdf(tmp_path, "b.pdf", b"%PDF-1.4 other")
    (tmp_path / "rag_pdfs" / "a.pdf.pages.json").write_text(
        json.dumps({"schema": "certalpha-pdf-page-store-v1", "pdf_name": "a.pdf",
                    "pdf_sha256": "0" * 64, "page_count": 1,
                    "pages": [{"page_number": 1, "text": "x"}]}), encoding="utf-8")
    (tmp_path / "rag_pdfs" / "gone.pdf.pages.json").write_text("{}", encoding="utf-8")
    (tmp_path / "rag_pdfs" / "gone.pdf.method_spec.json").write_text("{}", encoding="utf-8")

    inv = pdf_inventory(tmp_path)
    assert inv.pdf_count == 3
    assert inv.unique_sha == 2
    assert inv.duplicate_groups == 1
    assert inv.orphan_page_stores == 1
    assert inv.orphan_method_specs == 1
    assert len(orphan_sidecars(tmp_path)) == 2


def test_orphan_cleanup_is_dry_run_then_reversible(tmp_path):
    _pdf(tmp_path, "a.pdf")
    orphan = tmp_path / "rag_pdfs" / "gone.pdf.pages.json"
    orphan.write_text("{}", encoding="utf-8")

    dry = move_orphans_to_trash(tmp_path, apply=False)
    assert dry["count"] == 1 and orphan.exists()

    receipt = move_orphans_to_trash(tmp_path, apply=True)
    assert receipt["count"] == 1 and not orphan.exists()
    moved = receipt["moved"][0]["to"]
    assert moved.endswith("gone.pdf.pages.json")
    assert (tmp_path / "rag_pdfs" / "_orphan_trash").is_dir()


def test_corpus_report_does_not_require_index(tmp_path):
    _pdf(tmp_path, "a.pdf")
    report = corpus_report(tmp_path)
    assert report["pdf"]["pdf_count"] == 1
    assert report["orphan_sidecars"] == 0


def test_near_duplicates_are_reported_not_dropped():
    body = "动量因子在样本区间内出现反转效应，交易成本与停牌会影响结论。" * 6
    chunks = [
        C("papermine_a.md", body),
        C("papermine_b.md", body + "补充一句。"),
        C("unrelated.md", "价值因子长期溢价与估值修复。" * 8),
    ]
    report = near_duplicate_pairs(chunks, threshold=0.7)
    assert report["documents"] == 3
    assert report["pair_count"] >= 1
    pair = report["pairs"][0]
    assert {pair["doc_a"], pair["doc_b"]} == {"papermine_a.md", "papermine_b.md"}
    assert pair["action"] == "report_only"
    assert pair["jaccard"] >= 0.7
