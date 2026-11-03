from __future__ import annotations

import hashlib
from pathlib import Path

import pymupdf

from certalpha.paper_method_spec import read_paper_method_spec
from scripts.backfill_paper_method_specs import backfill_cards


def _legacy_card(root: Path, *, wrong_sha: bool = False) -> tuple[Path, str]:
    rag = root / "rag_pdfs"
    rag.mkdir()
    pdf = rag / "legacy.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((50, 70), (
        "We study equity momentum in the S&P 500 universe from 2000 to 2020.\n"
        "The model predicts next 20 day returns using momentum and volatility.\n"
        "We train a neural network with Sharpe loss and walk-forward validation."
    ), fontsize=8)
    document.save(pdf)
    document.close()
    sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    recorded = "0" * 64 if wrong_sha else sha
    card = root / "papermine_2026-10-20_legacy.md"
    card.write_text(
        "# 自动摄入: Legacy Momentum\n\n"
        "- **来源**: arxiv — https://arxiv.org/abs/1234.5678\n"
        "- **PDF**: legacy.pdf\n"
        f"- **PDF SHA256**: {recorded}\n"
        f"- **PDF字节数**: {pdf.stat().st_size}\n\n"
        "## 摘要\n\nlegacy body\n",
        encoding="utf-8",
    )
    return card, sha


def test_legacy_card_backfill_binds_full_pdf_identity(tmp_path: Path):
    card, sha = _legacy_card(tmp_path)
    report = backfill_cards(tmp_path)
    assert report["counts"] == {"MIGRATED": 1}
    text = card.read_text(encoding="utf-8")
    assert f"- **Paper ID**: pdf:{sha}" in text
    assert "- **Source ID**: arxiv:1234.5678" in text
    spec_path = tmp_path / "rag_pdfs" / "legacy.pdf.method_spec.json"
    spec = read_paper_method_spec(spec_path)
    assert spec["paper_id"] == f"pdf:{sha}"
    assert spec["pdf_sha256"] == sha


def test_backfill_leaves_hash_mismatch_card_untouched(tmp_path: Path):
    card, _ = _legacy_card(tmp_path, wrong_sha=True)
    before = card.read_bytes()
    report = backfill_cards(tmp_path)
    assert report["counts"] == {"SKIPPED": 1}
    assert report["rows"][0]["reason"] == "recorded_pdf_sha256_mismatch"
    assert card.read_bytes() == before
