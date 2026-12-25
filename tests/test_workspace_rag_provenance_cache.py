from __future__ import annotations

import hashlib
from pathlib import Path

import certalpha._paths as paths
import certalpha.knowledge_model as knowledge_model
import certalpha.paper_method_spec as paper_method_spec
from scripts import workspace_server as ws


PDF_SHA = "a" * 64


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stub_validators(monkeypatch, calls: dict[str, int]) -> None:
    def read_page_store(_path):
        calls["page"] += 1
        return {"pdf_sha256": PDF_SHA, "pages": []}

    def read_method_spec(_path):
        calls["spec"] += 1
        return {"schema": "test"}

    def validate_method_spec(_spec, *, page_store, human_reviews):
        calls["validate"] += 1
        assert page_store["pdf_sha256"] == PDF_SHA
        assert "latest" in human_reviews
        return {
            "ok": True,
            "human_approval_trusted": False,
            "human_review_status": "PENDING",
            "review_event_sha256": "",
            "review_ledger_head_sha256": "0" * 64,
        }

    monkeypatch.setattr(
        knowledge_model, "read_pdf_page_store", read_page_store)
    monkeypatch.setattr(
        paper_method_spec, "read_paper_method_spec", read_method_spec)
    monkeypatch.setattr(
        paper_method_spec, "validate_paper_method_spec", validate_method_spec)


def test_provenance_cache_reuses_only_content_identical_validation(
        tmp_path: Path, monkeypatch) -> None:
    page_store = tmp_path / "paper.pages.json"
    method_spec = tmp_path / "paper.method.json"
    page_store.write_text("page-v1", encoding="utf-8")
    method_spec.write_text("spec-v1", encoding="utf-8")
    calls = {"page": 0, "spec": 0, "validate": 0}
    _stub_validators(monkeypatch, calls)
    ws._RAG_PROVENANCE_CACHE.clear()

    kwargs = {
        "page_store_path": page_store,
        "expected_page_store_sha": _sha(page_store),
        "expected_pdf_sha": PDF_SHA,
        "actual_pdf_sha": PDF_SHA,
        "method_spec_path": method_spec,
        "expected_method_spec_sha": _sha(method_spec),
        "reviews": {"latest": {}, "head_sha256": "0" * 64},
        "review_ledger_sha": "",
    }
    first = ws._rag_validate_paper_artifacts(**kwargs)
    second = ws._rag_validate_paper_artifacts(**kwargs)

    assert first["pageStoreValid"] is True
    assert first["methodSpecValid"] is True
    assert second == first
    assert calls == {"page": 1, "spec": 1, "validate": 1}

    # Replacing equal-length bytes and restoring mtime must not bypass provenance.
    import os
    stat = page_store.stat()
    page_store.write_text("page-v2", encoding="utf-8")
    os.utime(page_store, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    changed = ws._rag_validate_paper_artifacts(**kwargs)
    assert changed["pageStoreValid"] is False
    assert changed["methodSpecValid"] is False
    assert calls["page"] == 2


def test_rag_articles_accepts_legacy_page_store_hash_label(
        tmp_path: Path, monkeypatch) -> None:
    notes = tmp_path / "notes"
    artifacts = notes / "rag_pdfs"
    artifacts.mkdir(parents=True)
    page_store = artifacts / "paper.pages.json"
    method_spec = artifacts / "paper.method.json"
    page_store.write_text("page", encoding="utf-8")
    method_spec.write_text("spec", encoding="utf-8")
    card = notes / "papermine_2026-10-20_legacy.md"
    card.write_text(
        "\n".join([
            "# Legacy card",
            "- **PDF**: paper.pdf",
            "- **PDF状态**: verified_local",
            f"- **PDF SHA256**: {PDF_SHA}",
            "- **PDF字节数**: 10",
            "- **页级原文侧车**: paper.pages.json",
            f"- **页侧车 SHA256**: {_sha(page_store)}",
            "- **论文方法规格**: paper.method.json",
            f"- **方法规格 SHA256**: {_sha(method_spec)}",
            "- **方法规格状态**: PARTIAL",
        ]) + "\n",
        encoding="utf-8",
    )
    calls = {"page": 0, "spec": 0, "validate": 0}
    _stub_validators(monkeypatch, calls)
    monkeypatch.setattr(paths, "NOTES_DIR", notes)
    monkeypatch.setattr(ws, "_load_rag_summaries", lambda: {})
    monkeypatch.setattr(
        ws, "_load_groups", lambda: {"groups": [], "assign": {}})
    monkeypatch.setattr(
        ws, "_rag_pdf_integrity",
        lambda *_args: {
            "pdfExists": True,
            "pdfHashMatches": True,
            "pdfActualSha256": PDF_SHA,
            "pdfActualBytes": 10,
        },
    )
    ws._RAG_PROVENANCE_CACHE.clear()

    preview = ws._rag_articles(preview=True)
    assert preview[0]["pdfStatus"] == "pending"
    assert all(not preview[0][k] for k in ("pdfHashMatches", "pageStoreValid", "methodSpecValid", "methodSpecReviewed"))
    assert not any(calls.values())
    assert not ws._rag_articles(only_doc="other.md")
    monkeypatch.setattr(ws, "_RAG_WARMED", __import__("threading").Event())
    ws._warm_rag_provenance()
    assert ws._RAG_WARMED.is_set()
    articles = ws._rag_articles()
    assert calls == {"page": 1, "spec": 1, "validate": 1}
    card.write_text(card.read_text(encoding="utf-8").replace("Legacy card", "Updated card"), encoding="utf-8")
    assert ws._rag_articles()[0]["title"] == "Updated card"

    assert len(articles) == 1
    assert articles[0]["pageStoreSha256"] == _sha(page_store)
    assert articles[0]["pageStoreValid"] is True
    assert articles[0]["methodSpecValid"] is True


def test_directory_rechecks_visibility_and_full_read_ignores_preview(tmp_path, monkeypatch):
    import os
    import json
    from unittest.mock import patch
    monkeypatch.setattr(paths, "NOTES_DIR", tmp_path)
    monkeypatch.setattr(ws, "_load_rag_summaries", dict)
    monkeypatch.setattr(ws, "_load_groups", dict)
    note = tmp_path / "papermine_2026-11-01_sample.md"
    note.write_text("# First", encoding="utf-8")
    first = ws._rag_articles(preview=True)
    assert first[0]["title"] == "First"
    with patch("builtins.open", side_effect=AssertionError("unchanged note reread")):
        assert ws._rag_articles(preview=True) == first
    old = note.stat()
    note.write_text("# Other", encoding="utf-8")
    os.utime(note, ns=(old.st_atime_ns, old.st_mtime_ns))
    assert ws._rag_articles()[0]["title"] == "Other"
    note.write_text("# Larger note", encoding="utf-8")
    assert ws._rag_articles(preview=True)[0]["title"] == "Larger note"
    registry = tmp_path / "kb_corpus.json"
    registry.write_text(json.dumps({"usage":{"schema":"rag-usage/v1","documents":{note.name:"metadata_only"}}}))
    assert not ws._rag_articles(preview=True)
    registry.unlink()
    state = tmp_path / "rag_library_state.json"
    state.write_text(json.dumps({"schema":"literature-library/v1","originals":{},
        "trash":[{"active":True,"scope":"article","doc":note.name}]}))
    assert not ws._rag_articles(preview=True)
    state.unlink()
    note.unlink()
    assert not ws._rag_articles(preview=True)

