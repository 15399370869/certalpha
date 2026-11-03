import hashlib
import pytest
import pymupdf
from certalpha.pdf_reader_view import render_original_page


def test_original_page_keeps_rendered_content_and_checks_source(tmp_path):
    path = tmp_path / 'paper.pdf'
    with pymupdf.open() as doc:
        for text in ('First page: original formula x = 1', 'Second page: figure and table'):
            page = doc.new_page(width=300, height=400)
            page.insert_text((30, 40), text)
        doc.save(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    first = render_original_page(path, digest, 1)
    second = render_original_page(path, digest, 2)
    assert first.startswith(b'\x89PNG\r\n\x1a\n')
    assert first != second
    with pymupdf.open(path) as doc:
        expected = doc[1].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
        actual = pymupdf.Pixmap(second)
        assert (actual.width, actual.height, actual.samples) == (expected.width, expected.height, expected.samples)
    for page in (0, 3, -1, True, 1.5):
        with pytest.raises(ValueError, match='页码超出范围'):
            render_original_page(path, digest, page)
    with pytest.raises(ValueError, match='PDF 已变化'):
        render_original_page(path, '0' * 64, 1)
