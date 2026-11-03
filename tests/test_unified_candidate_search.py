from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from certalpha.factor_search.candidate import (
    FactorCandidate,
    candidate_contract_sha256,
    candidate_from_record,
    load_candidate_search_protocol,
)
from certalpha.factor_search.canonicalize import canonicalize
from certalpha.factor_search.reward import (
    blocked_inner_oos_quality,
    reward_from_evaluation,
    unified_reward,
)
from certalpha.factor_search.v2_arms import STRATEGIES
from certalpha.factor_search.v2_runner import run_one
from certalpha.factor_search.semantic_dedup import behavior_sample_sha256


def _candidate(expr: str, *, cid: str = "c1", method: str = "random_search",
               parents=()) -> FactorCandidate:
    return FactorCandidate.create(
        candidate_id=cid,
        expression=expr,
        parameters={"w": 20},
        economic_hypothesis_id="HYP-TEST-1",
        generation_method=method,
        parent_candidates=parents,
    )


def _ctx(**extra):
    out = {
        "protocol_sha16": "a" * 16,
        "base_evaluator_protocol_sha16": "b" * 16,
        "data_hash": "c" * 64,
        "gates": {"ic": 0.01},
        "neg_control": {"kind": "none"},
        "dsl_fingerprint": None,
        "evaluator_tag": "unified-test-v1",
        "git_commit": "d" * 40,
        "universe": "TEST",
        "date_range": ["2020-01-01", "2021-01-01"],
        "mode": "exploratory_mine_only",
        "economic_hypothesis_id": "HYP-TEST-1",
        "round_trip_cost_bps": 18.8,
    }
    from certalpha.factor_search.v2_arms import dsl_fingerprint
    out["dsl_fingerprint"] = dsl_fingerprint()
    out.update(extra)
    return out


def _economic_evaluator(state, arm_i, params, expr=None):
    expression = str(expr)
    return {
        "evaluated": True,
        "passed": True,
        "status": "mine_passed",
        "reward": 999.0,  # must be retained only as legacy_reward
        "z_ic": 0.6,
        "stability": 0.7,
        "canonical": canonicalize(expression),
        "expression": expression,
        "metrics": {
            "icir": 0.8,
            "coverage": 0.92,
            "turnover": 0.25,
            "max_abs_corr_incumbent": 0.30,
            "p_value": 0.04,
        },
    }


def test_failure_history_opt_in_abstains_safely_without_predictive_labels(tmp_path):
    rows = []
    for i in range(90):
        rows.append({"candidate_id": f"prior-{i}", "expression": "rank(close)",
                     "data_hash": "c" * 64, "protocol_sha16": "a" * 16,
                     "universe": "TEST", "date_range": ["2020-01-01", "2021-01-01"],
                     "code_version": "d" * 40, "batch": i // 30, "stage": "mine",
                     "created_at": "2020-01-01T00:00:00+00:00",
                     "status": "mine_passed", "evaluated": True})
    path = tmp_path / "history.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in rows), encoding="utf-8")
    result = run_one(_economic_evaluator, "E_dsl_gp", seed=3, budget=6,
                     cold=2, batch_size=3, n_batches=1, top_arms=2,
                     camp_dir=tmp_path / "campaign",
                     ctx=_ctx(failure_history_paths=[str(path)],
                              failure_aware_protocol="experimental-v1"))
    assert result["stats"]["failure_learning"]["state"] != "ready"
    assert result["stats"]["n_attempts"] == 6


def test_protocol_registers_exact_candidate_fields_and_all_methods():
    p = load_candidate_search_protocol()
    required = p["candidate_contract"]["required_fields"]
    assert required == [
        "candidate_id", "expression", "canonical_expression", "ast_hash",
        "operator_family", "parameters", "economic_hypothesis_id",
        "parent_candidates", "generation_method", "complexity",
        "similarity_cluster",
    ]
    methods = set(p["candidate_contract"]["generation_methods"])
    assert {"random_search", "alpha_score", "tpe", "thompson_sampling",
            "genetic_programming", "llm_proposal"} <= methods
    assert len(candidate_contract_sha256()) == 64


def test_canonical_identity_is_shared_and_full_sha256():
    a = _candidate("close + (open + volume)", cid="a")
    b = _candidate("(volume + close) + open", cid="b")
    assert a.canonical_expression == b.canonical_expression
    assert a.ast_hash == b.ast_hash
    assert len(a.ast_hash) == 64


def test_similarity_cluster_groups_parameter_neighbours_not_identity():
    a = _candidate("ts_mean(close, 5)", cid="a")
    b = _candidate("ts_mean(close, 20)", cid="b")
    assert a.ast_hash != b.ast_hash
    assert a.similarity_cluster == b.similarity_cluster


@pytest.mark.parametrize("method", [
    "random_search", "alpha_score", "rule_grid", "tpe",
    "thompson_sampling", "genetic_programming", "llm_proposal",
])
def test_every_generation_method_uses_the_same_object(method):
    c = _candidate("rank(close / delay(close, 20) - 1)", method=method)
    assert set(load_candidate_search_protocol()["candidate_contract"]["required_fields"]) \
        <= set(c.to_dict())


def test_alphascore_and_llm_legacy_rows_are_adapted_not_special_cased():
    row = {"candidate_id": "legacy-1", "expression": "ts_mean(close, 20)",
           "params": json.dumps({"w": 20})}
    a = candidate_from_record(row, generation_method="alpha_score",
                              economic_hypothesis_id="HYP-A")
    l = candidate_from_record({**row, "candidate_id": "llm-1"},
                              generation_method="llm_proposal",
                              economic_hypothesis_id="HYP-L")
    assert a.to_dict().keys() == l.to_dict().keys()
    assert a.ast_hash == l.ast_hash


def test_reward_contains_quality_and_all_six_penalties():
    r = unified_reward(
        sample_quality=0.4, turnover=0.2, total_cost_bps=10.0,
        complexity=4, max_abs_corr_incumbent=0.3,
        stability_value=0.75, coverage=0.9, quality_source="inner_oos")
    assert r["eligible_for_update"] is True
    assert set(r["components"]) == {
        "sample_quality", "turnover_penalty", "cost_penalty",
        "complexity_penalty", "correlation_penalty",
        "instability_penalty", "missingness_penalty",
    }
    assert r["components"]["sample_quality"] > 0
    assert all(r["components"][k] <= 0 for k in r["components"]
               if k != "sample_quality")


def test_engineering_failure_never_updates_but_economic_reject_can():
    failed = reward_from_evaluation({
        "status": "evaluation_error", "evaluated": False,
        "rejection_reason": "ValueError", "reward": 123,
    }, _ctx())
    assert failed["eligible_for_update"] is False
    assert failed["total_reward"] is None

    rejected = reward_from_evaluation({
        "status": "mine_rejected", "evaluated": True, "z_ic": -0.2,
        "stability": 0.3, "complexity": 3,
        "metrics": {"icir": -0.4, "coverage": 0.8, "turnover": 0.5,
                    "max_abs_corr_incumbent": 0.6},
    }, _ctx())
    assert rejected["eligible_for_update"] is True
    assert rejected["total_reward"] is not None


def test_formal_reward_requires_inner_oos_quality():
    r = reward_from_evaluation({
        "status": "mine_passed", "evaluated": True, "z_ic": 1.0,
        "stability": 0.8, "complexity": 2,
        "metrics": {"icir": 1.0, "coverage": 1.0, "turnover": 0.1,
                    "max_abs_corr_incumbent": 0.1},
    }, _ctx(preregistered_v2_campaign=True))
    assert r["eligible_for_update"] is False
    assert r["reason"] == "formal_reward_requires_inner_oos_quality"


def test_registered_inner_oos_is_blocked_and_never_needs_outer_data():
    values = [0.03] * 20 + [0.02] * 20 + [0.01] * 20 + [-0.01] * 20
    q = blocked_inner_oos_quality(values)
    assert q["available"] is True
    assert q["n_blocks"] == 4
    assert q["block_means"] == pytest.approx([0.03, 0.02, 0.01, -0.01])
    assert q["quality"] == pytest.approx(0.1416666667)
    short = blocked_inner_oos_quality([0.01] * 79)
    assert short["available"] is False
    assert short["quality"] is None


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_v2_searchers_emit_same_candidate_and_reward_contract(tmp_path: Path,
                                                              strategy: str):
    result = run_one(
        _economic_evaluator, strategy, seed=7, budget=6, cold=2,
        batch_size=2, n_batches=3, top_arms=2,
        camp_dir=tmp_path / strategy, ctx=_ctx())
    rows = [json.loads(line) for line in
            (tmp_path / strategy / "candidate_ledger.jsonl").read_text(
                encoding="utf-8").splitlines() if line.strip()]
    assert result["stats"]["n_attempts"] == 6
    assert all(row["candidate_schema_version"] == "factor-candidate-v1"
               for row in rows)
    assert all(row["generator"] == strategy for row in rows)
    assert all(row["generation_method"] in {
        "random_search", "rule_grid", "tpe", "thompson_sampling",
        "genetic_programming"} for row in rows)
    assert all(len(row["ast_hash"]) == 64 for row in rows)
    assert all(row["legacy_reward"] == 999.0 for row in rows)
    assert all(row["reward"] != 999.0 for row in rows)
    assert all(row["reward_update_eligible"] is True for row in rows)
    assert all(row["reward_record"]["quality_source"] ==
               "exploratory_mine_proxy" for row in rows)
    if strategy == "E_dsl_gp":
        children = [row for row in rows if row["parent_candidates"]]
        assert children
        ids = {row["candidate_id"] for row in rows}
        assert all(set(row["parent_candidates"]) <= ids for row in children)


def test_evaluator_identity_rewrite_is_engineering_failure(tmp_path: Path):
    def bad_identity(state, arm_i, params, expr=None):
        rec = _economic_evaluator(state, arm_i, params, expr)
        rec["canonical"] = "tampered"
        return rec

    run_one(bad_identity, "A_stratified_random", seed=1, budget=1, cold=0,
            batch_size=1, n_batches=1, top_arms=1,
            camp_dir=tmp_path / "bad", ctx=_ctx())
    row = json.loads((tmp_path / "bad" / "candidate_ledger.jsonl").read_text(
        encoding="utf-8").strip())
    assert row["status"] == "engineering_failed"
    assert row["reward"] is None
    assert row["reward_update_eligible"] is False


def test_evaluator_exception_is_ledgered_without_optimizer_update(tmp_path: Path):
    def boom(*_args, **_kwargs):
        raise RuntimeError("infrastructure down")

    result = run_one(boom, "A_stratified_random", seed=1, budget=2, cold=0,
                     batch_size=1, n_batches=1, top_arms=1,
                     camp_dir=tmp_path / "boom", ctx=_ctx())
    assert result["stats"]["n_engineering_failed"] == 2
    assert result["stats"]["n_reward_updates"] == 0


def test_runner_excludes_behavior_duplicates_from_optimizer_updates(tmp_path: Path):
    frame = pd.DataFrame(
        np.arange(600, dtype=float).reshape(10, 60),
        index=pd.date_range("2020-01-01", periods=10),
        columns=[f"S{i:03d}" for i in range(60)],
    )
    sample_sha = behavior_sample_sha256(
        frame.index, frame.columns, data_version="runner-test-v1")

    def same_behavior(state, arm_i, params, expr=None):
        rec = _economic_evaluator(state, arm_i, params, expr)
        rec.update({
            "_behavior_output": frame.copy(),
            "_behavior_sample_id": "runner-test-sample",
            "_behavior_sample_sha256": sample_sha,
        })
        return rec

    result = run_one(
        same_behavior, "A_stratified_random", seed=17, budget=8, cold=0,
        batch_size=2, n_batches=4, top_arms=2,
        camp_dir=tmp_path / "behavior",
        ctx=_ctx(behavior_dedup_required=True, data_hash="runner-test-v1"))
    rows = [json.loads(line) for line in
            (tmp_path / "behavior" / "candidate_ledger.jsonl").read_text(
                encoding="utf-8").splitlines() if line.strip()]
    behavior_duplicates = [row for row in rows
                           if (row.get("semantic_dedup_behavior") or {}).get(
                               "layer") == "behavior_similarity"]
    assert behavior_duplicates
    assert all(row["reward_update_eligible"] is False
               and row["reward"] is None for row in behavior_duplicates)
    assert result["stats"]["n_reward_updates"] < result["stats"]["n_attempts"]
    assert all("_behavior_output" not in row for row in rows)
    assert result["stats"]["n_static_rejected"] >= 0
    assert result["stats"]["n_duplicate"] == len([
        row for row in rows
        if row["status"] == "duplicate_rejected"
        or str(row.get("rejection_reason") or "").startswith("duplicate_of")])

