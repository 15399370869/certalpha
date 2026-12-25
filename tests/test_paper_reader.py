import json
from pathlib import Path

import pytest

from certalpha.paper_reader import (METHOD_TOPICS, checked_findings, generate_reader,
    initial_reader, markdown_reader, read_cached, save_reader, source_blocks, audit_translations)


def store(text="A return of 10% may depend on costs.\n"):
    return {"pdf_sha256": "a" * 64, "pages": [
        {"page_number": 1, "text": text}, {"page_number": 2, "text": "Limitations: one market only."}]}


class Client:
    model = "test-model"

    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def chat(self, system, user):
        data = json.loads(user)
        self.calls.append(data)
        if "blocks" in data:
            return json.dumps({"translations": [{"id": b["id"], "translation": "译文 10%"}
                                                 for b in data["blocks"]],
                               "findings": [{"topic": "结果", "text": "依赖成本",
                                             "refs": [data["blocks"][0]["id"]]}]})
        if self.fail:
            raise ValueError("test failure")
        finding = {"topic": "结果", "text": "依赖成本", "refs": [data["findings"][0]["refs"][0]]}
        return json.dumps({"summary": [finding], "outline": [finding],
                           "methods": [{"topic": t, "text": "NOT_STATED", "refs": []} for t in METHOD_TOPICS]})


@pytest.fixture(autouse=True)
def guidance(monkeypatch):
    monkeypatch.setattr("certalpha.nature_skills.reader_guidance", lambda: "test guidance")


def test_source_slices_cover_long_pages():
    src = store("A line.\n" * 1000)
    blocks = source_blocks(src)
    for b in blocks:
        assert b["original"] == src["pages"][b["page"] - 1]["text"][slice(*b["offsets"])]
    assert "".join(b["original"] for b in blocks if b["page"] == 1) == src["pages"][0]["text"]
    assert len({b["id"] for b in blocks}) == len(blocks)


def test_current_page_then_resume_all(tmp_path):
    path = tmp_path / "reader.json"
    client = Client()
    result = generate_reader(store(), "paper", client, path, page=1)
    assert result["status"] == "PARTIAL"
    assert not result["summary"]
    result = generate_reader(store(), "paper", client, path)
    assert result["status"] == "TEXT_TRANSLATED"
    assert len(client.calls) == 3
    assert len(result["methods"]) == len(METHOD_TOPICS)
    assert "**Original:**" in markdown_reader(result)
    assert "译文" in markdown_reader(result)


def test_summary_failure_preserves_translation(tmp_path):
    path = tmp_path / "reader.json"
    with pytest.raises(ValueError, match="test failure"):
        generate_reader(store(), "paper", Client(fail=True), path)
    cached = read_cached(path, store())
    assert all(b.get("translation") for b in cached["blocks"])
    client = Client()
    generate_reader(store(), "paper", client, path)
    assert len(client.calls) == 1 and "findings" in client.calls[0]


@pytest.mark.parametrize("item", [
    {"text": "claim", "refs": ["invented"]}, {"text": "claim", "refs": []},
    {"text": "claim", "refs": ["p1"], "kind": "HUMAN_APPROVED"}])
def test_bad_citations_rejected(item):
    with pytest.raises(ValueError):
        checked_findings([item], {"p1"})


def test_cache_invalidation_and_source_tampering(tmp_path):
    path = tmp_path / "reader.json"
    reader = initial_reader(store(), "paper", "model")
    save_reader(path, reader)
    assert read_cached(path, store("Changed source")) is None
    reader["blocks"][0]["original"] = "fabricated"
    save_reader(path, reader)
    with pytest.raises(ValueError, match="原文"):
        read_cached(path, store())


def test_duplicate_translation_rejected(tmp_path):
    class Broken(Client):
        def chat(self, system, user):
            b = json.loads(user)["blocks"][0]
            return json.dumps({"translations": [{"id": b["id"], "translation": "x"}] * 2})
    with pytest.raises(ValueError, match="ID"):
        generate_reader(store(), "paper", Broken(), tmp_path / "reader.json")


def test_empty_page_is_disclosed(tmp_path):
    src = store("")
    result = generate_reader(src, "paper", Client(), tmp_path / "reader.json")
    assert result["empty_pages"] == [1]
    assert result["status"] == "TEXT_TRANSLATED"  # Only extractable text, not OCR/full comprehension.


def test_math_and_numeric_drift_are_disclosed_not_approved():
    reader = initial_reader(store("Adjusted value exceeds 0.88 in 25 portfolios."), "paper", "test")
    reader["blocks"][0]["translation"] = "Adjusted R² exceeds 0.88."
    audit_translations(reader)
    assert len(reader["blocks"][0]["checks"]) == 2
    assert reader["status"] == "DRAFT"


def test_model_change_regenerates(tmp_path):
    path = tmp_path / "reader.json"
    generate_reader(store(), "paper", Client(), path)
    other = Client()
    other.model = "other-model"
    generate_reader(store(), "paper", other, path)
    assert len(other.calls) == 2


def test_server_requires_verified_original_and_valid_page(tmp_path, monkeypatch):
    import importlib.util
    import pymupdf
    from certalpha.knowledge_model import write_pdf_page_store
    spec = importlib.util.spec_from_file_location("reader_server_test", Path(__file__).resolve().parents[1] / "scripts/workspace_server.py")
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    monkeypatch.setattr(server, "_rag_articles", lambda **_opts: [{"doc": "paper.md", "pdfHashMatches": False}])
    assert "error" in server._rag_reader_start("paper.md")
    assert "error" in server._rag_reader_start("../paper.md")
    root = tmp_path / "rag_pdfs"
    root.mkdir()
    pdf = pymupdf.open()
    pdf.new_page().insert_text((40, 60), "Original real PDF text.")
    pdf.save(root / "paper.pdf")
    pdf.close()
    write_pdf_page_store(root / "paper.pdf", root / "pages.json")
    monkeypatch.setattr("certalpha._paths.NOTES_DIR", str(tmp_path))
    monkeypatch.setattr(server, "WORKDIR", tmp_path / "work")
    monkeypatch.setattr(server, "_rag_articles", lambda **_opts: [{"doc": "paper.md", "title": "Paper",
        "pdfHashMatches": True, "pageStoreValid": True, "pageStore": "pages.json"}])
    result = server._rag_reader_detail("paper.md")
    assert result["reader"]["blocks"][0]["original"].startswith("Original real PDF")
    assert "error" in server._rag_reader_start("paper.md", page=0)
    assert "error" in server._rag_reader_start("paper.md", page=True)
    (root / "paper.pdf").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        server._rag_reader_detail("paper.md")
