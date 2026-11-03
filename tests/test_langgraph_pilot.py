from __future__ import annotations

from pathlib import Path
import json

import pytest

from certalpha.langgraph_pilot import (
    PilotRuntime,
    ScriptedCandidateAgent,
    ScriptedHypothesisAgent,
    ScriptedReviewAgent,
)
from scripts.langgraph_pilot_demo import _load_exploration_seed


def test_public_formula_seed_is_consumed_with_unverified_provenance():
    seed, catalog_hash = _load_exploration_seed()
    assert seed["candidate_id"] == "github_qlib_alpha158_roc20"
    assert seed["expression"] == "delay(close, 20) / close"
    assert seed["source_status"] == "EXTERNAL_UNVERIFIED"
    assert seed["search_seed_catalog_sha256"] == catalog_hash


def test_public_formula_seed_catalog_tampering_fails_closed(tmp_path):
    source_root = Path(__file__).resolve().parents[1] / "external_factor_registry"
    target_root = tmp_path / "external_factor_registry"
    (target_root / "source_cards").mkdir(parents=True)
    catalog = json.loads((source_root / "search_seed_catalog.json").read_text(encoding="utf-8"))
    catalog["seeds"][0]["expression"] = "close / close"
    (target_root / "search_seed_catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(RuntimeError, match="catalog hash mismatch"):
        _load_exploration_seed(target_root)


HYPOTHESIS = {
    "mechanism": "投资者反应不足可能形成中期价格延续",
    "prediction": "过去20日相对收益更高的股票，下一持有期收益排序更高",
    "observables": ["close"],
    "failure_conditions": ["探索期rank IC不为正", "扣费后组合收益不足"],
    "scope": {"market": "A-share", "frequency": "daily"},
}


def _candidate(expression="rank(close/delay(close,20)-1)"):
    return {"candidate_id": "C1", "expression": expression,
            "direction": 1, "family": "momentum"}


def _evaluation(novelty=.8, verdict="passed"):
    return {"execution_status": "succeeded", "research_verdict": verdict,
            "reason_codes": [], "metrics": {"coverage": .9},
            "diversity": {
                "output": {"status": "computed", "novelty": novelty,
                           "max_similarity": 1 - novelty,
                           "nearest_factor_id": "incumbent"},
                "behavior": {"status": "computed", "components": {
                    "bull": {"status": "computed", "mean_rank_ic": .02,
                             "n_days": 40}}},
            }}


def _runtime(db: Path, *, candidates=None, evaluator=None,
             review_verdict=None, hypothesis=None):
    return PilotRuntime(
        db,
        hypothesis_agent=ScriptedHypothesisAgent(hypothesis or HYPOTHESIS),
        candidate_agent=ScriptedCandidateAgent(candidates or [_candidate()]),
        review_agent=ScriptedReviewAgent(recommended_verdict=review_verdict),
        evaluator=evaluator or (lambda candidate, hyp: _evaluation()),
    )


def test_success_pauses_and_resumes_from_sqlite_checkpoint(tmp_path):
    db = tmp_path / "pilot.sqlite"
    with _runtime(db, review_verdict="rejected") as runtime:
        state = runtime.start("run-1", {"min_output_novelty": .15})
        assert state["fixed_verdict"] == "passed"
        assert state["outcome"] == "awaiting_confirmation_decision"
        assert runtime.snapshot("run-1")["next"] == ["approval"]
        assert state["review_report"]["cannot_override_fixed_verdict"]
        assert state["static_report"]["hypothesis_precedes_formula"] is True
    with _runtime(db) as recovered:
        final = recovered.resume("run-1", approve=True,
                                 reason="允许创建确证草案，不打开留出集")
        assert final["outcome"] == "eligible_for_confirmation_draft"
        assert final["promotion_approval"]["approve"] is True
        assert recovered.snapshot("run-1")["next"] == []


def test_low_output_novelty_rejects_even_if_reviewer_says_pass(tmp_path):
    evaluator = lambda candidate, hyp: _evaluation(novelty=.02)
    with _runtime(tmp_path / "pilot.sqlite", evaluator=evaluator,
                  review_verdict="passed") as runtime:
        state = runtime.start("run-low-novelty", {"min_output_novelty": .15},
                              max_candidate_attempts=1)
        assert state["fixed_verdict"] == "rejected"
        assert state["outcome"] == "exploration_rejected"
        assert "output_novelty_below_threshold" in state["fixed_reasons"]
        assert runtime.snapshot("run-low-novelty")["next"] == []


def test_empty_output_reference_library_is_insufficient(tmp_path):
    def evaluator(candidate, hyp):
        report = _evaluation(novelty=1.0)
        report["diversity"]["output"]["n_references"] = 0
        return report
    with _runtime(tmp_path / "pilot.sqlite", evaluator=evaluator) as runtime:
        state = runtime.start("run-empty-reference", {}, max_candidate_attempts=1)
        assert state["fixed_verdict"] == "insufficient"
        assert state["outcome"] == "exploration_insufficient"
        assert "output_reference_library_empty" in state["fixed_reasons"]


def test_symbolic_duplicate_consumes_attempt_then_revises_without_raw_returns(tmp_path):
    duplicate = _candidate("rank(close/delay(close,20)-1)")
    replacement = _candidate("rank(-ts_std(close/delay(close,1)-1,20))")
    request = {"accepted_expressions": {"MOM20": duplicate["expression"]},
               "min_output_novelty": .15}
    with _runtime(tmp_path / "pilot.sqlite",
                  candidates=[duplicate, replacement]) as runtime:
        state = runtime.start("run-revision", request, budget=2,
                              max_candidate_attempts=2)
        assert state["candidate_attempt"] == 2
        assert state["candidate"]["expression"] == replacement["expression"]
        assert state["fixed_verdict"] == "passed"
        assert state["budget_remaining"] == 1
        assert runtime.snapshot("run-revision")["next"] == ["approval"]
        reviews = [e for e in state["events"] if e["node"] == "review_agent"]
        assert reviews[0]["payload"]["revision_allowed"] is True


def test_incomplete_hypothesis_stops_before_candidate_generation(tmp_path):
    incomplete = dict(HYPOTHESIS)
    incomplete.pop("mechanism")
    with _runtime(tmp_path / "pilot.sqlite", hypothesis=incomplete) as runtime:
        state = runtime.start("run-incomplete", {})
        assert state["outcome"] == "stopped_before_formula"
        assert "candidate" not in state
        assert state["fixed_verdict"] == "insufficient"


def test_evaluator_error_is_insufficient_not_factor_rejection(tmp_path):
    def broken(candidate, hypothesis):
        raise RuntimeError("offline")
    with _runtime(tmp_path / "pilot.sqlite", evaluator=broken) as runtime:
        state = runtime.start("run-error", {}, max_candidate_attempts=1)
        assert state["fixed_verdict"] == "insufficient"
        assert state["outcome"] == "exploration_insufficient"
        assert state["evaluation_report"]["execution_status"] == "infra_error"

