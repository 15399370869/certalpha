from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from certalpha.full_pipeline_lookahead import (
    FIT_STAGES, REQUIRED_STAGES, PipelineSnapshot, audit_full_pipeline,
)


def panel():
    return pd.DataFrame(np.arange(120).reshape(40, 3) + 1.,
                        index=pd.bdate_range("2021-01-01", periods=40))


def runner(data, as_of):
    raw = data.loc[:as_of].copy()
    stages = {s: raw.copy() for s in REQUIRED_STAGES}
    available = pd.DataFrame({c: raw.index for c in raw}, index=raw.index)
    metadata = {"pipeline_version": "contract-test-only", "random_seed": 1,
                "hyperparameters": {}, "training_end": as_of, "decision_time": as_of,
                "input_available_at": available,
                "input_version_ids": pd.DataFrame("fixture-v1", index=raw.index, columns=raw.columns),
                "fit_scope": {s: {"mode": "not_used", "reason": "synthetic contract fixture"} for s in FIT_STAGES}}
    return PipelineSnapshot(as_of, stages, metadata)


def audit(fn):
    data = panel()
    return audit_full_pipeline(fn, data, [data.index[25]], require_temporal_contract=True)


def test_strict_contract_pass_is_scoped_not_vintage_certification():
    result = audit(runner)
    assert result["verdict"] == "passed"
    assert result["end_to_end_no_lookahead_certified"] is False


@pytest.mark.parametrize("mutation", ["fit_scope", "input_available_at", "input_version_ids", "decision_time"])
def test_missing_temporal_contract_blocks(mutation):
    def bad(data, as_of):
        snap = runner(data, as_of)
        meta = dict(snap.metadata)
        meta.pop(mutation)
        return replace(snap, metadata=meta)
    assert audit(bad)["verdict"] == "not_evaluated"


@pytest.mark.parametrize("stage", FIT_STAGES)
def test_unmatured_labels_block_each_fit_and_selection_stage(stage):
    def bad(data, as_of):
        snap = runner(data, as_of)
        snap.metadata["fit_scope"][stage] = {"mode": "fitted", "events": [{
            "fit_time": as_of, "max_feature_available_at": as_of, "uses_labels": True,
            "max_label_available_at": as_of + pd.Timedelta(days=5), "state_sha256": "a" * 64}]}
        return snap
    result = audit(bad)
    assert result["verdict"] == "not_evaluated"
    assert "not mature" in result["errors"][0]["error"]


def test_revision_not_available_at_decision_blocks_even_when_values_equal():
    def bad(data, as_of):
        snap = runner(data, as_of)
        snap.metadata["input_available_at"].iloc[0, 0] = as_of + pd.Timedelta(days=20)
        return snap
    assert audit(bad)["verdict"] == "not_evaluated"


def test_fitted_state_changes_detected_even_with_identical_predictions():
    def bad(data, as_of):
        snap = runner(data, as_of)
        snap.metadata["model_state"] = {"coefficient": [float(len(data))]}
        return snap
    assert audit(bad)["verdict"] == "failed"


def test_nat_training_end_cannot_pass():
    def bad(data, as_of):
        snap = runner(data, as_of)
        snap.metadata["training_end"] = pd.NaT
        return snap
    assert audit(bad)["verdict"] == "not_evaluated"


def test_unrelated_clean_runner_cannot_certify_production_factor():
    data = panel()
    result = audit_full_pipeline(runner, data, [data.index[25]],
                                 require_temporal_contract=True, expected_factor=data * 7)
    assert result["verdict"] == "not_evaluated"
    assert "does not match production" in result["errors"][0]["error"]
