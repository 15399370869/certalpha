from __future__ import annotations

import numpy as np
import pandas as pd

from certalpha.factor_diversity import (
    compare_behavior_profiles,
    daily_cross_section_similarity,
    expression_similarity,
    novelty_against_library,
    predictive_behavior_group_profile,
    predictive_behavior_profile,
)


def _frames(seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=80)
    codes = [f"S{i:03d}" for i in range(60)]
    a = pd.DataFrame(rng.normal(size=(80, 60)), index=dates, columns=codes)
    b = pd.DataFrame(rng.normal(size=(80, 60)), index=dates, columns=codes)
    return a, b


def test_expression_similarity_catches_window_variants_as_same_operator_family():
    rep = expression_similarity(
        "rank(ts_mean(close,20))", "rank(ts_mean(close,21))")
    assert not rep["exact_duplicate"]
    assert rep["operator_jaccard"] == 1.0
    assert rep["operator_novelty"] == 0.0
    assert rep["window_neighbour"] is True
    assert rep["window_distance_linf"] == 1.0


def test_daily_similarity_uses_average_absolute_cross_section_rank_corr():
    a, _ = _frames()
    rep = daily_cross_section_similarity(a, -a)
    assert rep["status"] == "computed"
    assert np.isclose(rep["mean_abs_cross_section_rank_corr"], 1.0)
    assert np.isclose(rep["novelty"], 0.0)
    assert rep["n_rank_dates"] == len(a)


def test_novelty_selects_nearest_incumbent_and_keeps_all_daily_evidence():
    a, b = _frames()
    candidate = 0.98 * a + 0.02 * b
    rep = novelty_against_library(candidate, {"A": a, "B": b})
    assert rep["status"] == "computed"
    assert rep["nearest_factor_id"] == "A"
    assert rep["novelty"] < 0.01
    assert len(rep["comparisons"][0]["daily"]) == len(a)


def test_empty_accepted_library_cannot_create_spurious_novelty_pass():
    a, _ = _frames()
    rep = novelty_against_library(a, {})
    assert rep["status"] == "insufficient"
    assert rep["novelty"] is None
    assert rep["n_references"] == 0


def test_output_diversity_is_insufficient_when_common_days_are_too_few():
    a, b = _frames()
    rep = daily_cross_section_similarity(a.iloc[:5], b.iloc[:5],
                                         min_common_days=20)
    assert rep["status"] == "insufficient"
    assert rep["novelty"] is None


def test_predictive_behavior_profile_preserves_regime_sample_sizes():
    a, noise = _frames()
    returns = 0.02 * a + 0.98 * noise
    mid = len(a) // 2
    regimes = {
        "bull": pd.Series([True] * mid + [False] * (len(a) - mid), index=a.index),
        "bear": pd.Series([False] * mid + [True] * (len(a) - mid), index=a.index),
    }
    profile = predictive_behavior_profile(a, returns, regimes,
                                          min_regime_days=20)
    assert profile["status"] == "computed"
    assert profile["components"]["bull"]["n_days"] == mid
    assert profile["components"]["bear"]["n_days"] == len(a) - mid
    comparison = compare_behavior_profiles(profile, profile)
    assert comparison["status"] == "computed"
    assert np.isclose(comparison["euclidean_distance"], 0.0)


def test_behavior_profile_does_not_promote_underpowered_groups():
    a, b = _frames()
    regimes = {"rare": pd.Series([True] * 3 + [False] * 77, index=a.index)}
    profile = predictive_behavior_profile(a, b, regimes, min_regime_days=20)
    assert profile["status"] == "insufficient"
    assert profile["components"]["rare"]["mean_rank_ic"] is None


def test_cell_group_profile_keeps_samples_and_applies_fdr():
    a, noise = _frames()
    returns = .1 * a + .9 * noise
    split = pd.DataFrame(np.tile(np.arange(a.shape[1]) < 30, (len(a), 1)),
                         index=a.index, columns=a.columns)
    profile = predictive_behavior_group_profile(
        a, returns, {"left": split, "right": ~split}, min_common_stocks=30,
        bootstrap_draws=40)
    assert profile["status"] == "computed"
    assert profile["multiplicity"]["method"] == "BH-FDR"
    assert profile["multiplicity"]["family_size"] == 2
    assert all(x["n_days"] == len(a) for x in profile["components"].values())

