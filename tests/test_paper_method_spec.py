from __future__ import annotations

import json
import io
import os
import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest

import certalpha.paper_method_spec as method_spec_module
from certalpha.knowledge_model import write_pdf_page_store
from certalpha.paper_miner import (DocMeta, _verify_pdf_file,
                                   ensure_paper_method_spec,
                                   ensure_pdf_page_store, ingest_paper_card)
from certalpha.paper_method_spec import (
    InteractiveReviewAuthorization, append_method_spec_review,
    build_paper_method_spec, method_spec_review_challenge,
    method_spec_sha256, read_method_spec_reviews,
    request_interactive_method_spec_review_authorization,
    validate_paper_method_spec,
)


class _TTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def _authorize(monkeypatch: pytest.MonkeyPatch, spec: dict, *,
               reviewer: str, decision: str):
    nonce = "abcdef123456"
    monkeypatch.setenv(
        "CERTALPHA_METHOD_REVIEW_KEY", "test-only-review-key-" + "x" * 40)
    monkeypatch.setattr(
        "certalpha.paper_method_spec.secrets.token_hex", lambda _n: nonce)
    phrase = method_spec_review_challenge(
        spec, reviewer=reviewer, decision=decision, nonce=nonce)
    return request_interactive_method_spec_review_authorization(
        spec, reviewer=reviewer, decision=decision,
        input_stream=_TTY(phrase + "\n"), output_stream=_TTY())


def _paper(tmp_path: Path) -> tuple[Path, Path, dict]:
    pdf = tmp_path / "paper.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 70), (
        "We study equity momentum in the S&P 500 universe from 2000 to 2020.\n"
        "The model predicts next 20 day returns using momentum, volatility and volume.\n"
        "We train a neural network with Sharpe loss and walk-forward validation.\n"
        "The long-short equal-weight portfolio assumes transaction costs of 10 bps.\n"
        "Evaluation metrics include Sharpe, turnover and maximum drawdown.\n"
        "A limitation is that the strategy may underperform during market reversals."
    ), fontsize=8)
    doc.save(pdf)
    doc.close()
    pages = tmp_path / "paper.pdf.pages.json"
    store = write_pdf_page_store(pdf, pages)
    return pdf, pages, store


def test_method_spec_has_all_fields_and_exact_source_slices(tmp_path: Path):
    _, pages, store = _paper(tmp_path)
    spec = build_paper_method_spec(store, title="Momentum Study")
    for key in (
        "research_question", "asset_class", "universe", "sample_period",
        "prediction_target", "horizon", "features", "formulas", "model",
        "loss_function", "training_scheme", "portfolio_construction",
        "cost_assumptions", "evaluation_metrics", "failure_conditions",
        "source_locations",
    ):
        assert key in spec
    report = validate_paper_method_spec(spec, page_store=pages)
    assert report["ok"], report["errors"]
    assert spec["human_review_status"] == "PENDING"
    assert spec["asset_class"] != "NOT_STATED"
    assert "momentum" in spec["features"]
    assert "Sharpe" in spec["evaluation_metrics"]
    assert spec["paper_id"] == f"pdf:{spec['pdf_sha256']}"
    assert len(spec["paper_id"]) == 68


def test_method_spec_rejects_truncated_or_provider_paper_id(tmp_path: Path):
    _, pages, store = _paper(tmp_path)
    with pytest.raises(ValueError, match="full-pdf-sha256"):
        build_paper_method_spec(
            store, paper_id=f"pdf:{store['pdf_sha256'][:24]}")
    spec = build_paper_method_spec(store)
    spec["paper_id"] = "arxiv:1234.5678"
    spec["spec_sha256"] = method_spec_sha256(spec)
    report = validate_paper_method_spec(spec, page_store=pages)
    assert not report["ok"]
    assert "paper_id_pdf_sha256_mismatch" in report["errors"]


def test_tampered_quote_and_content_hash_fail_closed(tmp_path: Path):
    _, pages, store = _paper(tmp_path)
    spec = build_paper_method_spec(store)
    spec["source_locations"][0]["quote"] += " invented"
    spec["spec_sha256"] = method_spec_sha256(spec)
    report = validate_paper_method_spec(spec, page_store=pages)
    assert not report["ok"]
    assert any("not_exact_page_slice" in x for x in report["errors"])


@pytest.mark.parametrize(("mutation", "expected_error"), [
    (lambda spec: spec.update(extraction_status="COMPLETE"),
     "extraction_status_content_mismatch"),
    (lambda spec: spec.update(paper_title=""), "paper_title_required"),
    (lambda spec: spec["features"].append(123),
     "features_must_be_nonempty_string_list"),
    (lambda spec: spec["source_locations"][0].update(section=""),
     "source_locations[0]_section_required"),
    (lambda spec: spec["field_provenance"]["asset_class"][0].update(
        inference_type="MODEL_GUESS"),
     "field_provenance.asset_class[0]_inference_type_invalid"),
])
def test_method_spec_enum_and_content_contracts_fail_closed(
        tmp_path: Path, mutation, expected_error: str):
    _, pages, store = _paper(tmp_path)
    spec = build_paper_method_spec(store, title="Momentum Study")
    mutation(spec)
    spec["spec_sha256"] = method_spec_sha256(spec)
    report = validate_paper_method_spec(spec, page_store=pages)
    assert not report["ok"]
    assert expected_error in report["errors"]


def test_human_approval_requires_matching_hash_chain_event(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _, pages, store = _paper(tmp_path)
    spec = build_paper_method_spec(store)
    no_event = validate_paper_method_spec(
        spec, page_store=pages, require_human_approval=True)
    assert not no_event["ok"]
    ledger = tmp_path / "reviews.jsonl"
    authorization = _authorize(
        monkeypatch, spec, reviewer="reviewer-1", decision="HUMAN_APPROVED")
    append_method_spec_review(
        ledger, spec, reviewer="reviewer-1", decision="HUMAN_APPROVED",
        note="checked against PDF",
        interactive_authorization=authorization)
    with pytest.raises(ValueError, match="already consumed"):
        append_method_spec_review(
            ledger, spec, reviewer="reviewer-1", decision="HUMAN_APPROVED",
            interactive_authorization=authorization)
    reviews = read_method_spec_reviews(ledger)
    assert reviews["events"] == 1
    approved = validate_paper_method_spec(
        spec, page_store=pages, human_reviews=reviews,
        require_human_approval=True)
    assert approved["ok"], approved["errors"]
    assert approved["human_review_status"] == "HUMAN_APPROVED"
    assert approved["human_approval_trusted"] is True
    assert len(approved["review_event_sha256"]) == 64
    assert approved["review_ledger_head_sha256"] == reviews["head_sha256"]
    assert len(approved["review_proof_sha256"]) == 64


def test_programmatic_or_forged_approval_fails_closed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _, pages, store = _paper(tmp_path)
    spec = build_paper_method_spec(store)
    ledger = tmp_path / "reviews.jsonl"
    with pytest.raises(ValueError, match="interactive TTY authorization"):
        append_method_spec_review(
            ledger, spec, reviewer="robot", decision="HUMAN_APPROVED")

    authorization = _authorize(
        monkeypatch, spec, reviewer="reviewer-1", decision="HUMAN_APPROVED")
    forged = InteractiveReviewAuthorization(
        payload=authorization.payload, token="0" * 64)
    with pytest.raises(ValueError, match="signature invalid"):
        append_method_spec_review(
            ledger, spec, reviewer="reviewer-1", decision="HUMAN_APPROVED",
            interactive_authorization=forged)
    assert not ledger.exists()

    payload = dict(authorization.payload)
    fake_event = {
        "schema": method_spec_module.REVIEW_SCHEMA,
        "seq": 1,
        "timestamp_ns": payload["issued_at_ns"],
        **payload,
        "note": "fabricated",
        "challenge_binding_sha256": (
            method_spec_module._authorization_binding(payload)),
        "authorization_signature": "0" * 64,
        "prev_sha256": "0" * 64,
    }
    fake_event["event_sha256"] = method_spec_module._event_hash(fake_event)
    fake_reviews = {
        payload["method_spec_review_key"]: fake_event,
    }
    report = validate_paper_method_spec(
        spec, page_store=pages, human_reviews=fake_reviews,
        require_human_approval=True)
    assert not report["ok"]
    assert "human_review_event_untrusted" in report["errors"]
    assert report["human_approval_trusted"] is False


def test_interactive_authorization_refuses_non_tty(tmp_path: Path):
    _, _, store = _paper(tmp_path)
    spec = build_paper_method_spec(store)
    with pytest.raises(RuntimeError, match="interactive TTY"):
        request_interactive_method_spec_review_authorization(
            spec, reviewer="reviewer-1", decision="HUMAN_APPROVED",
            input_stream=io.StringIO(), output_stream=io.StringIO())


def test_review_cli_refuses_redirected_noninteractive_input(tmp_path: Path):
    _, pages, store = _paper(tmp_path)
    spec = build_paper_method_spec(store, title="Momentum Study")
    spec_path = tmp_path / "paper.method_spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    env = dict(os.environ)
    env["CERTALPHA_METHOD_REVIEW_KEY"] = "test-only-review-key-" + "x" * 40
    result = subprocess.run([
        sys.executable, "scripts/review_paper_method_spec.py", str(spec_path),
        "--page-store", str(pages), "--reviewer", "reviewer-1",
        "--decision", "HUMAN_APPROVED",
    ], cwd=Path(__file__).resolve().parents[1], env=env, input="",
       text=True, capture_output=True, timeout=20, check=False)
    assert result.returncode != 0
    assert "interactive terminal" in (result.stdout + result.stderr)


def test_self_asserted_approval_is_not_trusted(tmp_path: Path):
    _, pages, store = _paper(tmp_path)
    spec = build_paper_method_spec(store)
    spec["human_review_status"] = "HUMAN_APPROVED"
    spec["spec_sha256"] = method_spec_sha256(spec)
    report = validate_paper_method_spec(spec, page_store=pages)
    assert not report["ok"]
    assert "human_review_approval_untrusted" in report["errors"]


def test_real_pdf_ingestion_writes_method_spec_metadata(tmp_path: Path):
    source, _, _ = _paper(tmp_path)
    rag_dir = tmp_path / "rag_pdfs"
    rag_dir.mkdir()
    target = rag_dir / "paper.pdf"
    target.write_bytes(source.read_bytes())
    sha, size = _verify_pdf_file(str(target))
    doc = DocMeta(
        title="Momentum Study", source="local_pdf", source_url=str(source),
        pdf_name=target.name, pdf_sha256=sha, pdf_bytes=size,
        pdf_verified=True, fulltext="readable text",
    )
    assert ensure_pdf_page_store(doc, notes_dir=str(tmp_path), strict=True)
    assert ensure_paper_method_spec(doc, notes_dir=str(tmp_path), strict=True)
    written = ingest_paper_card(doc, notes_dir=str(tmp_path), force_update=True)
    assert len(written) == 1
    note = Path(written[0]).read_text(encoding="utf-8")
    assert f"**论文方法规格**: {doc.method_spec_name}" in note
    assert f"**方法规格 SHA256**: {doc.method_spec_sha256}" in note
    assert "**方法规格状态**: PARTIAL/PENDING" in note
    assert (rag_dir / doc.method_spec_name).is_file()

