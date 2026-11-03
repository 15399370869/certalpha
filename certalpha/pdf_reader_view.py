"""Render an exact, hash-bound PDF page for synchronized bilingual reading."""
from pathlib import Path
import hashlib


def render_original_page(path, expected_sha256, page_number):
    import pymupdf
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("PDF 已变化，请刷新阅读器后重试")
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        if type(page_number) is not int or not 1 <= page_number <= len(pdf):
            raise ValueError("页码超出范围")
        page = pdf[page_number - 1]
        scale = min(2.0, 2200 / max(page.rect.width, page.rect.height))
        return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")
