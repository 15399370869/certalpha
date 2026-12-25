"""Page lookup tests: exact sidecar matching, no positional guessing."""
import json

from certalpha.rag_pages import PageLocator, normalise, locate_excerpt, sidecar_for_doc


def test_normalise_preserves_punctuation():
    assert normalise("**动量**：rank(close)") == "**动量**：rank(close)"


def test_locate_exact_paragraph():
    locator = PageLocator([
        {"page_number": 1, "text": "摘要 本文研究动量因子与截面收益的关系。"},
        {"page_number": 2, "text": "第二章 因子构造与样本区间的实证结果 2015-2024。"},
    ])
    assert locator.locate("第二章因子构造与样本区间的实证结果")[0] == 2
    assert locator.locate("完全不存在的片段内容与结论") is None


def test_short_excerpt_is_not_guessed():
    locator = PageLocator([{"page_number": 1, "text": "动量因子。"}])
    assert locator.locate("动量") is None


def test_sidecar_for_doc_requires_explicit_pdf_field(tmp_path):
    note = tmp_path / "papermine_x.md"
    note.write_text("# 卡片\n- **PDF**: paper.pdf\n正文缺失页级引用的完整说明文字内容。", encoding="utf-8")
    sidecar = tmp_path / "rag_pdfs" / "paper.pdf.pages.json"
    sidecar.parent.mkdir(parents=True)
    sidecar.write_text(json.dumps({
        "schema": "certalpha-pdf-page-store-v1",
        "pdf_name": "paper.pdf",
        "pdf_sha256": "0" * 64,
        "page_count": 1,
        "pages": [{"page_number": 1, "text": "正文缺失页级引用的完整说明文字内容。"}],
    }), encoding="utf-8")
    locator = sidecar_for_doc(tmp_path, "papermine_x.md", "sha")
    assert locator is not None
    hit = locate_excerpt(tmp_path, "papermine_x.md", "sha", "正文缺失页级引用的完整说明文字内容")
    assert hit["page_number"] == 1
    assert hit["page_verified"] is False


def test_sidecar_for_doc_rejects_path_escape(tmp_path):
    note = tmp_path / "papermine_y.md"
    note.write_text("- **PDF**: ../evil.pdf\n", encoding="utf-8")
    assert sidecar_for_doc(tmp_path, "papermine_y.md", "sha") is None
