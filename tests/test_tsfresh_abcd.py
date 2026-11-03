from __future__ import annotations

import copy
import hashlib

import numpy as np
import pandas as pd
import pytest

from certalpha.tsfresh_abcd import (
    FeatureGenome, FeatureSpaceGASearch, TSFreshExperimentError,
    assess_tsfresh_novelty, build_causal_windows, build_experiment_plan,
    ga_admission, load_protocol, select_diverse_features,
    transform_feature_genomes, verify_experiment_plan,
)


H = hashlib.sha256(b"fixture").hexdigest()


def _panels(days=80, codes=3):
    idx = pd.date_range("2020-01-01", periods=days, freq="B")
    cols = [f"{i:06d}.SZ" for i in range(codes)]
    base = np.arange(days, dtype=float)[:, None] + np.arange(codes)[None, :] + 10
    close = pd.DataFrame(base, index=idx, columns=cols)
    return {
        "close": close,
        "high": close * 1.01,
        "low": close * 0.99,
        "volume": close * 1000,
        "amount": close * close * 1000,
    }


def test_protocol_has_ordered_arms_and_ga_is_blocked():
    protocol = load_protocol()
    assert list(protocol["arms"]) == ["A", "B", "C", "D"]
    assert protocol["arms"]["D"]["execution_default"] == "BLOCKED_PENDING_BC_GATE"
    assert protocol["sealed_holdout"]["access_allowed"] is False
    assert protocol["data"]["use_secondary_cross_validation_values"] is False


def test_causal_windows_never_use_future_values():
    panels = _panels()
    asof = panels["close"].index[60]
    original, mapping = build_causal_windows(
        panels, asof_dates=[asof], lookback=40, minimum_observations=30)
    perturbed = {name: frame.copy() for name, frame in panels.items()}
    for frame in perturbed.values():
        frame.loc[frame.index > asof] = frame.loc[frame.index > asof] * 100000
    rerun, rerun_mapping = build_causal_windows(
        perturbed, asof_dates=[asof], lookback=40, minimum_observations=30)
    pd.testing.assert_frame_equal(original, rerun)
    pd.testing.assert_frame_equal(mapping, rerun_mapping)
    assert (mapping["window_end"] <= mapping["asof"]).all()
    assert not original.isna().any().any()


def test_window_builder_rejects_alignment_and_bad_asof():
    panels = _panels()
    bad = {name: frame.copy() for name, frame in panels.items()}
    bad["volume"] = bad["volume"].iloc[:-1]
    with pytest.raises(TSFreshExperimentError, match="misalignment"):
        build_causal_windows(bad)
    with pytest.raises(TSFreshExperimentError, match="not in source"):
        build_causal_windows(panels, asof_dates=["1999-01-01"])


def test_novelty_separates_duplicate_and_residual_signal():
    rng = np.random.default_rng(7)
    n = 120
    index = pd.Index([f"s{i}" for i in range(n)])
    base = rng.normal(size=n)
    extra = rng.normal(size=n)
    target = pd.Series(extra + rng.normal(scale=0.05, size=n), index=index)
    a = pd.DataFrame({"momentum": base}, index=index)
    b = pd.DataFrame({"duplicate": base * 2, "nonlinear_extra": extra}, index=index)
    report = assess_tsfresh_novelty(a, b, target, minimum_common=40)
    by_name = {row["feature"]: row for row in report["features"]}
    assert by_name["duplicate"]["novel"] is False
    assert by_name["duplicate"]["max_abs_corr_to_baseline"] > 0.99
    assert by_name["nonlinear_extra"]["novel"] is True
    assert abs(by_name["nonlinear_extra"]["residual_rankic"]) > 0.9


def test_diversity_selection_uses_target_relevance_and_prunes_redundancy():
    rng = np.random.default_rng(11)
    n = 120
    index = pd.Index([f"s{i}" for i in range(n)])
    signal = rng.normal(size=n)
    features = pd.DataFrame({
        "signal": signal,
        "signal_clone": signal + rng.normal(scale=0.001, size=n),
        "other": rng.normal(size=n),
    }, index=index)
    target = pd.Series(signal + rng.normal(scale=0.1, size=n), index=index)
    result = select_diverse_features(features, target, max_features=3,
                                     max_pair_abs_corr=0.85)
    assert "signal" in result["selected_features"] or "signal_clone" in result["selected_features"]
    assert not ({"signal", "signal_clone"} <= set(result["selected_features"]))
    assert result["rejected_for_redundancy"]


def test_ga_admission_is_incremental_and_fail_closed():
    protocol = load_protocol()
    novelty = {
        "novel_feature_count": 9,
        "median_abs_residual_rankic": 0.02,
        "tsfresh_feature_count": 200,
    }
    diversity = {"selected_count": 80}
    blocked = ga_admission(novelty, diversity, b_mean_inner_rankic=0.02,
                           c_mean_inner_rankic=0.02, protocol=protocol)
    assert blocked["status"] == "BLOCKED"
    assert blocked["arm_d_execution_allowed"] is False
    novelty["novel_feature_count"] = 20
    admitted = ga_admission(novelty, diversity, b_mean_inner_rankic=0.02,
                            c_mean_inner_rankic=0.0195, protocol=protocol)
    assert admitted["status"] == "ADMITTED"
    assert admitted["arm_d_execution_allowed"] is True


def test_plan_is_content_bound_and_does_not_claim_results():
    protocol = load_protocol()
    plan = build_experiment_plan(
        data_manifest_sha256=H,
        split_manifest_sha256=H,
        baseline_feature_manifest_sha256=H,
        code_sha256=H,
        protocol=protocol,
    )
    verify_experiment_plan(plan, protocol=protocol)
    assert plan["status"] == "REGISTERED_NOT_EXECUTED"
    assert plan["sealed_holdout_accessed"] is False
    assert plan["ga_status"] == "BLOCKED_PENDING_BC_GATE"
    assert "no performance" in plan["authorized_claim"]
    tampered = copy.deepcopy(plan)
    tampered["ga_status"] = "ADMITTED"
    with pytest.raises(TSFreshExperimentError, match="hash mismatch"):
        verify_experiment_plan(tampered, protocol=protocol)


def test_plan_rejects_placeholder_hashes():
    with pytest.raises(TSFreshExperimentError, match="64 lowercase hex"):
        build_experiment_plan(
            data_manifest_sha256="todo", split_manifest_sha256=H,
            baseline_feature_manifest_sha256=H, code_sha256=H)


def test_feature_space_ga_is_train_only_reproducible_and_transformable():
    rng = np.random.default_rng(123)
    dates = pd.Series(np.repeat(pd.date_range("2022-01-01", periods=20), 8))
    index = pd.Index([f"sample-{i}" for i in range(len(dates))])
    dates.index = index
    x = pd.DataFrame(rng.normal(size=(len(index), 5)), index=index,
                     columns=[f"f{i}" for i in range(5)])
    y = pd.Series(x["f0"] * x["f1"] + rng.normal(scale=0.1, size=len(index)),
                  index=index)
    first = FeatureSpaceGASearch(x, y, dates, population=8, generations=3,
                                 seed=9, max_output=3).run()
    second = FeatureSpaceGASearch(x, y, dates, population=8, generations=3,
                                  seed=9, max_output=3).run()
    assert first == second
    assert first["proposal_attempt_count"] == 8 + 3 * 6
    genomes = [FeatureGenome(**{k: row[k] for k in
                                ("operator", "left", "right", "fitness", "direction")})
               for row in first["selected"]]
    transformed = transform_feature_genomes(x, genomes)
    assert transformed.shape == (len(index), len(genomes))
    assert np.isfinite(transformed.to_numpy()).all()


def test_feature_genome_rejects_columns_outside_arm_c():
    x = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    with pytest.raises(TSFreshExperimentError, match="non-arm-C"):
        transform_feature_genomes(x, [FeatureGenome("product", "a", "missing")])
