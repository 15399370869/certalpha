from __future__ import annotations

import numpy as np
import pandas as pd

from certalpha.tsfresh_formula_dsl import (
    build_feature_registry, compile_feature_registry, name_to_alias,
)
from certalpha.tsfresh_stability_search import (
    InnerFold, StabilityObjectiveGASearch, StabilityRewardEvaluator,
    StabilityWeights,
)


def _fixture():
    rng = np.random.default_rng(29)
    columns = ["return__mean", "volume__std", "amount__max"]
    registry = compile_feature_registry(build_feature_registry(columns))
    folds = []
    for number, scale in enumerate((1.0, 0.7, 0.4), start=1):
        index = pd.RangeIndex((number - 1) * 24, number * 24)
        dates = pd.Series(pd.to_datetime(np.repeat([
            f"2025-0{number}-02", f"2025-0{number}-03"], 12)), index=index)
        x = pd.DataFrame({
            "return__mean": rng.normal(size=24),
            "volume__std": rng.normal(size=24),
            "amount__max": rng.normal(size=24),
        }, index=index)
        y = scale * x["return__mean"] - 0.2 * x["volume__std"]
        y = pd.Series(y + rng.normal(scale=0.2, size=24), index=index)
        folds.append(InnerFold(f"inner_{number}", x, y, dates))
    return registry, folds


def test_stability_reward_contains_every_registered_penalty() -> None:
    registry, folds = _fixture()
    alias = name_to_alias(registry)["return__mean"]
    weights = StabilityWeights()
    score = StabilityRewardEvaluator(folds, registry, weights=weights).evaluate(alias)
    assert set(score.penalties) == {
        "worst_fold_gap", "fold_std", "complexity", "redundancy", "missing"}
    assert score.direction in (-1, 1)
    assert len(score.directed_fold_rankic) == 3
    assert score.reward == score.mean_rankic - sum(score.penalties.values())
    assert score.worst_fold_rankic == min(score.directed_fold_rankic)


def test_negative_raw_direction_is_frozen_from_inner_folds() -> None:
    registry, folds = _fixture()
    alias = name_to_alias(registry)["return__mean"]
    score = StabilityRewardEvaluator(folds, registry).evaluate(f"neg({alias})")
    assert score.direction == -1
    assert score.mean_rankic > 0


def test_stability_ga_is_deterministic_and_keeps_failures_in_denominator() -> None:
    registry, folds = _fixture()
    evaluator = StabilityRewardEvaluator(folds, registry, max_depth=3, max_leaves=4)
    leaves = list(registry.alias_names)
    kwargs = dict(leaf_aliases=leaves, population=8, generations=2,
                  seed=41, max_output=4)
    first_search = StabilityObjectiveGASearch(evaluator, **kwargs)
    second_search = StabilityObjectiveGASearch(evaluator, **kwargs)
    first, second = first_search.run(), second_search.run()
    assert first == second
    assert first["proposal_attempt_count"] == (
        first["evaluated_attempt_count"] + first["engineering_rejection_count"])
    assert len(first["selected"]) <= 4
    assert all("reward" in row and "worst_fold_rankic" in row
               for row in first["selected"])
