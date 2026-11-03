import json

import numpy as np
import pandas as pd

from certalpha.search_governance import (
    benjamini_hochberg,
    bootstrap_reality_check,
    build_search_governance_report,
)


def _scope():
    return {
        "protocol_hash": "proto-1",
        "code_version": "code-1",
        "data_version": "data-1",
        "universe": "csi_a500_pit",
        "date_range": ["2020-01-01", "2023-08-31"],
    }


def test_bh_qvalues_are_monotone_in_rank_order():
    p = [0.01, 0.04, 0.03, 0.8]
    q = benjamini_hochberg(p)
    ranked = sorted(zip(p, q))
    assert [x[1] for x in ranked] == sorted(x[1] for x in ranked)
    assert q[0] == 0.04


def test_bh_threshold_does_not_round_a_failure_into_a_discovery():
    p = 0.05000000001
    assert benjamini_hochberg([p])[0] > 0.05
    report = build_search_governance_report(
        [{"candidate_id": "a", "status": "mine_passed", "evaluated": True,
          "metrics": {"p_value": p}}], preregistered_budget=1, scope=_scope())
    assert report["false_discovery_rate"]["n_discoveries"] == 0


def test_all_failures_and_duplicates_remain_in_primary_denominator():
    rows = [
        {"candidate_id": "a", "canonical_hash": "ha", "family_id": "mom",
         "status": "static_rejected", "evaluated": False,
         "expression": "ts_mean(ret,20)", "metrics": {}},
        {"candidate_id": "b", "canonical_hash": "ha", "family_id": "mom",
         "status": "static_rejected", "evaluated": False,
         "rejection_reason": "duplicate_of:a", "expression": "ts_mean(ret,20)"},
        {"candidate_id": "c", "canonical_hash": "hc", "family_id": "value",
         "status": "mine_rejected", "evaluated": True, "reward": -0.2,
         "expression": "rank(bp)", "metrics": {"p_value": 0.8}},
        {"candidate_id": "d", "canonical_hash": "hd", "family_id": "value",
         "status": "mine_passed", "evaluated": True, "reward": 0.4,
         "expression": "rank(ep)", "metrics": {"p_value": 0.01}},
    ]
    out = build_search_governance_report(
        rows, preregistered_budget=4, scope=_scope(), reality_bootstrap=20)
    b, t = out["budget_accounting"], out["trial_accounting"]
    assert b["generated_attempts"] == 4
    assert b["all_failures_in_denominator"] is True
    assert t["failed_attempts"] == 3
    assert t["duplicate_attempts"] == 1
    assert t["independent_hypotheses"] == 3
    assert out["false_discovery_rate"]["independent_hypotheses_in_family"] == 3
    assert out["false_discovery_rate"]["missing_or_failed_assigned_p1"] == 1
    assert out["family_success_rates"]["value"]["success_rate_all_attempts"] == 0.5
    assert out["similar_candidate_clusters"]["n_clusters"] == 1


def test_missing_return_panel_is_insufficient_not_pass():
    out = build_search_governance_report(
        [], preregistered_budget=10, scope=_scope())
    assert out["deflated_sharpe_ratio"]["status"] == "insufficient"
    assert out["probability_of_backtest_overfitting"]["status"] == "insufficient"
    assert out["bootstrap_reality_check"]["status"] == "insufficient"


def test_return_matrix_enables_dsr_pbo_and_reality_check_deterministically():
    rng = np.random.default_rng(17)
    returns = pd.DataFrame(
        rng.normal(0.0002, 0.01, size=(160, 6)),
        columns=[f"f{i}" for i in range(6)],
    )
    rows = [
        {"candidate_id": f"f{i}", "canonical_hash": f"h{i}",
         "status": "mine_passed" if i == 0 else "mine_rejected",
         "evaluated": True, "reward": float(i),
         "metrics": {"p_value": 0.1 + i * 0.1}}
        for i in range(6)
    ]
    a = build_search_governance_report(
        rows, preregistered_budget=6, scope=_scope(), strategy_returns=returns,
        seed=9, reality_bootstrap=100, reality_block_size=10)
    b = build_search_governance_report(
        rows, preregistered_budget=6, scope=_scope(), strategy_returns=returns,
        seed=9, reality_bootstrap=100, reality_block_size=10)
    assert a["deflated_sharpe_ratio"]["status"] == "computed"
    assert a["probability_of_backtest_overfitting"]["status"] == "computed"
    assert a["bootstrap_reality_check"]["status"] == "computed"
    assert (a["bootstrap_reality_check"]["p_value"]
            == b["bootstrap_reality_check"]["p_value"])


def test_holdout_one_shot_violation_is_fail_closed():
    out = build_search_governance_report(
        [], preregistered_budget=0, scope=_scope(),
        holdout_state={"access_count": 2, "authorized": True})
    assert out["holdout_one_shot"]["status"] == "violation"
    assert out["holdout_one_shot"]["compliant"] is False


def test_report_is_json_serializable():
    out = build_search_governance_report([], preregistered_budget=1, scope=_scope())
    assert json.loads(json.dumps(out))["schema"] == "certalpha.search_governance.v1"


def test_preregistered_d_only_negative_control_is_allowed_and_budgeted(tmp_path):
    from certalpha.factor_search.v2_runner import run_comparison

    def evaluator(state, arm_i, params, expr=None):
        return {"evaluated": False, "passed": False, "reward": None,
                "status": "static_rejected", "rejection_reason": "test_failure",
                "expression": expr or f"x{arm_i}", "canonical_hash": f"h{arm_i}"}

    ctx = {
        "protocol_sha16": "p", "data_hash": "d", "gates": {},
        "neg_control": {"kind": "label", "seed": 7},
        "evaluator_tag": "test", "prior_canonicals": (), "mode": "test",
        "git_commit": "c", "dsl_fingerprint": __import__(
            "certalpha.factor_search.v2_arms", fromlist=["dsl_fingerprint"]
        ).dsl_fingerprint(),
        "expected_strategies": ["D_thompson_tpe"],
        "universe": "u", "date_range": ["a", "b"],
        "holdout_state": {"access_count": 0},
    }
    out = run_comparison(
        evaluator, strategies=("D_thompson_tpe",), seeds=(7,), budget=3,
        cold=2, batch_size=1, n_batches=3, top_arms=1,
        out_dir=tmp_path, ctx=ctx)
    assert out["fairness"]["ok"] is True
    assert out["multiple_testing"]["trial_accounting"]["total_attempts"] == 3
    assert out["multiple_testing"]["trial_accounting"]["failed_attempts"] == 3

