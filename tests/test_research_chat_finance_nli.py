from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pymupdf

from certalpha.finance_nli import NLI_LABELS
from certalpha.knowledge_model import write_pdf_page_store
from certalpha.research_chat import _Tools


class _Bridge:
    skills = {}

    def load(self):
        return self


def test_chat_nli_tool_cannot_hide_deterministic_scope_drift(
        monkeypatch, tmp_path: Path):
    pdf = tmp_path / "paper.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Each asset uses its own past return.")
    doc.save(str(pdf))
    doc.close()
    sidecar = tmp_path / "paper.pages.json"
    store = write_pdf_page_store(pdf, sidecar)
    quote = store["pages"][0]["text"].strip()
    start = store["pages"][0]["text"].index(quote)
    end = start + len(quote)
    claim = "Rank stocks by past returns."

    scores = {label: 0.025 for label in NLI_LABELS}
    scores["ENTAILED"] = 0.9

    def fake_predict(_model_dir, *, premise, hypothesis):
        return {
            "model_id": "mock-finance-nli", "model_sha256": "a" * 64,
            "label": "ENTAILED", "scores": scores,
            "premise_sha256": hashlib.sha256(premise.encode()).hexdigest(),
            "hypothesis_sha256": hashlib.sha256(hypothesis.encode()).hexdigest(),
        }

    import certalpha.finance_nli as finance_nli
    monkeypatch.setattr(finance_nli, "predict_sklearn_baseline", fake_predict)
    monkeypatch.setenv("CERTALPHA_FINANCE_NLI_MODEL", str(tmp_path / "model"))
    monkeypatch.setenv("CERTALPHA_FINANCE_NLI_BACKEND", "sklearn")
    tools = _Tools(bridge=_Bridge(), notes_dir=str(tmp_path))
    tools.sources = [{
        "n": 1, "id": "paper:1", "paper_id": "paper:1",
        "url": "https://example.org/paper", "title": "Paper",
        "page_store_path": str(sidecar),
    }]
    expression = "rank(close/delay(close,252)-1)"
    out = tools.assess_financial_entailment(
        1, 1, [start, end], claim, expression,
        {
            "asset_class": "equity", "signal_scope": "time_series",
            "prediction_target": "return", "temporal_scales": ["12m"],
            "method_family": "linear_formula", "objective": "none",
            "return_definition": "raw", "evidence_strength": "correlation",
            "direction": "positive", "required_components": [],
        },
        {
            "asset_class": "equity", "signal_scope": "cross_sectional",
            "prediction_target": "return", "temporal_scales": ["12m"],
            "method_family": "ranking", "objective": "ic",
            "return_definition": "raw", "evidence_strength": "correlation",
            "direction": "positive", "components": ["rank"],
            "adaptations": ["cross-sectional A-share adaptation"],
            "training_performed": False, "training_loss": "none",
        })
    payload = json.loads(out.split("\n", 1)[1])
    assert payload["financial_nli"]["model_output"]["label"] == "ENTAILED"
    assert payload["adjudication"]["final_label"] == "TASK_DRIFT"
    assert payload["adjudication"]["hard_rule_override"]

