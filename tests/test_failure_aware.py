import json
import random
from datetime import datetime, timezone

import pytest

from certalpha.factor_search.gp_ast import mutate_for_failure
from certalpha.factor_search.static_checks import static_check
from certalpha.factor_search.failure_aware import (
    CheapPerformanceSurrogate, FailureSurrogate, eligible_history,
    _ordered_batch_keys, _chronological_partition, failure_codes,
    label_observed, load_history,
    select_full_validation,
)
from certalpha.factor_search.failure_ablation import (
    ARMS, summarize_observed, validate_design,
)


def _row(index, *, full=False):
    cheap = {"train_ic": index / 1000, "train_icir": index / 100,
             "train_turnover": 0.2, "train_coverage": 0.9,
             "train_stability": 0.5, "novelty": 0.4}
    return {"candidate_id": str(index), "expression": "rank(close)",
            "data_hash": "data", "protocol_sha16": "protocol", "universe": "U",
            "date_range": "2020-2022", "code_version": "git", "batch": index // 30,
            "stage": "inner_development" if full else "mine",
            "evaluated": True, "status": "mine_passed", "cheap_metrics": cheap,
            "full_validation_complete": full,
            "validation_scope": "inner_development" if full else "mine_only",
            "full_validation_passed": index % 2 == 0 if full else None}


def test_rejected_proposal_is_not_negative_predictive_example():
    row = _row(0)
    row.update(status="static_rejected", evaluated=False,
               rejection_reason="low_ic inner_validation_decay")
    assert failure_codes(row) == ["F01"]
    assert not label_observed(row, "F03")
    assert not label_observed(row, "F09")
    row.update(status="mine_rejected", evaluated=True,
               full_validation_complete=True, validation_scope="inner_development")
    assert {"F03", "F09"} <= set(failure_codes(row))


def test_history_excludes_outer_and_rejects_scope_drift(tmp_path):
    mine, outer = _row(1), _row(2)
    outer["stage"] = "outer"
    path = tmp_path / "history.jsonl"
    path.write_text("\n".join(map(json.dumps, (mine, outer))), encoding="utf-8")
    assert len(load_history([path], data_hash="data", protocol_sha16="protocol",
                            universe="U", date_range="2020-2022",
                            code_version="git")) == 1
    with pytest.raises(ValueError, match="date range"):
        load_history([path], data_hash="data", protocol_sha16="protocol",
                     universe="U", date_range="2021-2023")
    assert not eligible_history(outer)


def test_history_must_precede_run(tmp_path):
    row = _row(1)
    row["created_at"] = "2026-10-24T12:00:00+08:00"
    path = tmp_path / "history.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    args = dict(data_hash="data", protocol_sha16="protocol", universe="U")
    with pytest.raises(ValueError, match="not earlier"):
        load_history([path], before_time=datetime(2026, 10, 24, 3, 0,
                                                 tzinfo=timezone.utc), **args)
    assert len(load_history([path], before_time=datetime(2026, 10, 24, 5, 0,
                                                        tzinfo=timezone.utc), **args)) == 1


def test_stage_models_abstain_without_observed_history():
    rows = [_row(i) for i in range(90)]
    for row in rows:
        row["date_range"] = ["2020-01-01", "2022-12-31"]
    assert not FailureSurrogate().fit(rows).ready
    assert not CheapPerformanceSurrogate().fit(rows).ready


def test_stage_b_needs_real_inner_full_labels():
    rows = [_row(i, full=True) for i in range(90)]
    rows[-1]["stage"] = "final"
    model = CheapPerformanceSurrogate().fit(rows)
    assert model.reason == "insufficient_fully_validated_development_history"
    bad = dict(rows[0], cheap_metrics={})
    with pytest.raises(ValueError, match="cheap"):
        model._features(bad)


def test_stage_a_learns_only_observed_dev_failures():
    rows = []
    for i in range(120):
        row = _row(i)
        failed = i % 2 == 0
        row["expression"] = "ts_mean(close, 20)" if failed else "rank(close)"
        row["status"] = "mine_rejected" if failed else "mine_passed"
        row["rejection_reason"] = "low_ic" if failed else None
        row["batch"] = i // 30
        rows.append(row)
    model = FailureSurrogate().fit(rows)
    assert model.ready
    assert "F03" in model.models
    assert (model.predict("ts_mean(close, 20)")["failure_risk"]["F03"]
            > model.predict("rank(close)")["failure_risk"]["F03"])


def test_stage_b_calibrates_using_later_historical_batches():
    rows = []
    for i in range(120):
        row = _row(i, full=True)
        row["cheap_metrics"]["train_ic"] = 0.05 if i % 2 == 0 else -0.05
        rows.append(row)
    model = CheapPerformanceSurrogate().fit(rows)
    assert model.ready
    assert model.diagnostics["calibration_batch"] != model.diagnostics["validation_batch"]
    assert model.predict(rows[0])["pass_probability"] > model.predict(rows[1])["pass_probability"]


def test_batches_from_different_ledgers_do_not_merge():
    rows = []
    for source, day in (("first", 1), ("second", 3)):
        for batch in (0, 1):
            row = _row(batch)
            row.update(_history_source=source, batch=batch,
                       created_at=f"2020-01-0{day + batch}T00:00:00+00:00")
            rows.append(row)
    assert len(_ordered_batch_keys(rows)) == 4
    rows[-1]["created_at"] = "2020-01-01T00:00:00+00:00"
    with pytest.raises(ValueError, match="overlap"):
        _ordered_batch_keys(rows)


def test_ten_attempt_batches_form_disjoint_calibration_windows():
    rows = [_row(i) for i in range(120)]
    for i, row in enumerate(rows):
        row["batch"] = i // 10
    batches = _ordered_batch_keys(rows)
    train, calibrate, check = _chronological_partition(rows, batches)
    assert len(train) == 8
    assert len(calibrate) == len(check) == 2
    assert max(train) < min(calibrate) < min(check)


def test_full_validation_scheduler_records_exploration_probability():
    model = CheapPerformanceSurrogate()
    selected = select_full_validation([_row(i) for i in range(10)], model,
                                      budget=4, rng=random.Random(11))
    assert len(selected) == 4
    assert all(x["selection_branch"] == "uniform_exploration" for x in selected)
    assert selected[0]["conditional_draw_probability"] == 0.1


def test_failure_directed_mutation_stays_inside_dsl():
    child = mutate_for_failure("rank(close)", ["F09"], random.Random(7))
    assert child == "close"
    assert static_check(child)["ok"]


def _ablation_rows():
    scope = {"fold_id": "fold1", "seed": 11, "data_hash": "data",
             "code_version": "git", "universe": "U", "train_window": "2018-2020",
             "validation_window": "2021", "outer_window": "2022",
             "cost_protocol": "v1", "evaluator_version": "v1",
             "candidate_budget": 10, "compute_hardware": "machine-a",
             "minimum_data_legality": True, "embargo_verified": True,
             "final_holdout_access_count": 0, "attempts": 10,
             "outer_evaluation_complete": True, "compute_hours": 1.0,
             "train_quality": 0.2, "oos_quality": 0.1,
             "oos_icir": 0.5, "marginal_utility": 0.02,
             "candidates": [{"full_validation_passed": True,
                             "independent_cluster": "cluster-1"}]}
    return [dict(scope, arm=a.name, strict_trust=a.strict_trust,
                 failure_learning=a.failure_learning,
                 diversity_tracking=a.diversity_tracking) for a in ARMS]


def test_ablation_is_separate_and_requires_common_legality():
    rows = _ablation_rows()
    assert validate_design(rows)["runs"] == 5
    assert summarize_observed(rows)["arms"]["E_full"]["independent_valid_count"] == 1
    rows[0]["minimum_data_legality"] = False
    with pytest.raises(ValueError, match="no-lookahead"):
        validate_design(rows)
