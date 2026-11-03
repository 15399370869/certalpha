import json

import pytest

from certalpha.factor_search.failure_pipeline import (
    run_development_ablation, run_development_arm,
)
from certalpha.factor_search.failure_ablation import ARM_BY_NAME
from certalpha.factor_search.v2_arms import DSLGPSearcher


def _scope():
    return {"data_hash": "data", "protocol_sha16": "p" * 16,
            "code_version": "source", "universe": "TEST",
            "date_range": ["2020-01-01", "2021-01-01"],
            "fold_id": "fold1", "evaluator_version": "synthetic-v1",
            "outer_access_count": 0, "final_holdout_access_count": 0}


def _minimum(expression, params):
    return {"time_valid": True, "data_valid": True, "mask_valid": True}


def _cheap(expression, params):
    return {"segment": "cheap_development", "reward": 0.2,
            "estimated_full_cost_s": 1.0,
            "cheap_metrics": {"train_ic": 0.02, "train_icir": 0.3,
                              "train_turnover": 0.2, "train_coverage": 0.9,
                              "train_stability": 0.7, "novelty": 0.4},
            "metrics": {"ic_mean": 0.02, "turnover": 0.2}}


def _full(expression, params):
    return {"segment": "inner_development", "full_validation_passed": True,
            "metrics": {"validation_ic": 0.01}}


def _trust(cheap):
    return True, None


def test_all_five_arms_execute_same_development_budget(tmp_path):
    report = run_development_ablation(
        seeds=(7,), candidate_budget=8, full_budget=2, scope=_scope(),
        history_paths=[], minimum_legality=_minimum, cheap_evaluate=_cheap,
        full_evaluate=_full, strict_trust_gate=_trust, out_root=tmp_path / "run")
    assert report["claim_scope"] == "development_only_no_outer_or_final"
    assert len(report["runs"]) == 5
    assert all(run["attempts"] == 8 for run in report["runs"])
    assert all(run["full_evaluations"] <= 2 for run in report["runs"])
    for arm in ARM_BY_NAME:
        path = tmp_path / "run" / arm / "seed7" / "candidate_ledger.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 8
        assert sum(row.get("full_validation_complete") is True for row in rows) <= 2
        assert all(row["included_in_attempt_denominator"] for row in rows)


def test_minimum_legality_is_common_even_for_vanilla_arm(tmp_path):
    def reject(expression, params):
        return {"time_valid": False, "data_valid": True,
                "mask_valid": True, "reason": "lookahead"}
    report = run_development_arm(
        ARM_BY_NAME["A_vanilla_gp"], seed=1, candidate_budget=5,
        full_budget=2, scope=_scope(), history_paths=[],
        minimum_legality=reject, cheap_evaluate=_cheap,
        full_evaluate=_full, strict_trust_gate=_trust, out_dir=tmp_path / "one")
    assert report["full_evaluations"] == 0
    rows = [json.loads(line) for line in
            (tmp_path / "one" / "candidate_ledger.jsonl").read_text(
                encoding="utf-8").splitlines()]
    assert all(r["status"] in {"minimum_legality_rejected", "static_rejected"}
               for r in rows)


def test_website_mimo_proposal_keeps_origin_and_real_evaluation(tmp_path):
    report = run_development_arm(
        ARM_BY_NAME["C_failure_gp"], seed=3, candidate_budget=1,
        full_budget=1, scope=_scope(), history_paths=[],
        minimum_legality=_minimum, cheap_evaluate=_cheap,
        full_evaluate=_full, strict_trust_gate=_trust,
        proposal_expressions=[{"expression": "rank(ts_std(close,20)/ts_mean(close,20))",
                               "direction": -1, "model": "mimo-v2.6-flash",
                               "source_run_id": "website-run"}],
        out_dir=tmp_path / "mimo")
    row = json.loads((tmp_path / "mimo" / "candidate_ledger.jsonl")
                     .read_text(encoding="utf-8").splitlines()[0])
    assert report["full_evaluations"] == 1
    assert row["generation_method"] == "llm_proposal"
    assert row["search_meta"]["source_run_id"] == "website-run"
    assert row["parameters"]["direction"] == -1
    assert row["full_validation_complete"] is True


def test_outer_access_fails_before_callbacks_or_output(tmp_path):
    scope = _scope()
    scope["outer_access_count"] = 1
    with pytest.raises(ValueError, match="outer/final"):
        run_development_arm(
            ARM_BY_NAME["E_full"], seed=1, candidate_budget=5,
            full_budget=2, scope=scope, history_paths=[],
            minimum_legality=_minimum, cheap_evaluate=_cheap,
            full_evaluate=_full, strict_trust_gate=_trust,
            out_dir=tmp_path / "never")
    assert not (tmp_path / "never").exists()


def test_diversity_arm_prefers_rare_cluster_on_equal_reward():
    searcher = DSLGPSearcher(seed=2, budget=8, cold=2,
                             batch_size=4, n_batches=2, top_arms=2)
    searcher.diversity_parent_weight = 1.0
    searcher.pop = [
        {"reward": 0.5, "similarity_cluster": "common", "expr": "close"},
        {"reward": 0.5, "similarity_cluster": "common", "expr": "open"},
        {"reward": 0.5, "similarity_cluster": "rare", "expr": "volume"},
    ]
    assert searcher._tournament()["similarity_cluster"] == "rare"
