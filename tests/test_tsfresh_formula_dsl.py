from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from certalpha.tsfresh_formula_dsl import (
    RestrictedFormulaGASearch, TSFreshFormulaError, build_feature_registry,
    evaluate_formula, identity_formula_frame, name_to_alias, parse_formula,
    validate_feature_registry,
)


def _fixture() -> tuple[pd.DataFrame, pd.Series, pd.Series, dict]:
    rng = np.random.default_rng(17)
    dates = pd.Series(pd.to_datetime(np.repeat([
        "2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"], 12)))
    x = pd.DataFrame({
        "return_1d__mean": rng.normal(size=len(dates)),
        "amount__standard_deviation": rng.normal(size=len(dates)),
        "volume__maximum": rng.normal(size=len(dates)),
    })
    y = 0.7 * x["return_1d__mean"] - 0.3 * x["amount__standard_deviation"]
    y += rng.normal(scale=0.2, size=len(y))
    return x, pd.Series(y), dates, build_feature_registry(x.columns)


def test_registry_is_complete_deterministic_and_hash_bound() -> None:
    x, _, _, registry = _fixture()
    reversed_registry = build_feature_registry(list(reversed(x.columns.tolist())))
    assert registry == reversed_registry
    assert registry["feature_count"] == len(x.columns)
    assert set(name_to_alias(registry)) == set(x.columns)
    validate_feature_registry(registry)
    tampered = copy.deepcopy(registry)
    tampered["entries"][0]["original_name"] = "changed"
    with pytest.raises(TSFreshFormulaError, match="hash mismatch"):
        validate_feature_registry(tampered)


@pytest.mark.parametrize("expression", [
    "unknown", "tf_0000.__class__", "tf_0000[0]", "1.0",
    "sum(tf_0000)", "add(tf_0000, 1)", "add(tf_0000)",
])
def test_parser_rejects_everything_outside_registry_and_whitelist(expression: str) -> None:
    _, _, _, registry = _fixture()
    with pytest.raises(TSFreshFormulaError):
        parse_formula(expression, registry)


def test_commutative_formulas_have_one_canonical_hash() -> None:
    _, _, _, registry = _fixture()
    left = parse_formula("add(tf_0000,tf_0001)", registry)
    right = parse_formula("add(tf_0001,tf_0000)", registry)
    assert left.canonical_expression == right.canonical_expression
    assert left.ast_hash == right.ast_hash
    noncommutative = parse_formula("sub(tf_0000,tf_0001)", registry)
    assert noncommutative.ast_hash != left.ast_hash


def test_identity_aliases_round_trip_original_values_exactly() -> None:
    x, _, dates, registry = _fixture()
    round_trip, expressions = identity_formula_frame(x.columns, x, dates, registry)
    assert expressions == [name_to_alias(registry)[name] for name in x.columns]
    pd.testing.assert_frame_equal(round_trip, x)


def test_rank_is_cross_sectional_by_date() -> None:
    x, _, dates, registry = _fixture()
    alias = name_to_alias(registry)["return_1d__mean"]
    actual = evaluate_formula(f"rank({alias})", x, dates, registry)
    expected = x["return_1d__mean"].groupby(dates).rank(method="average", pct=True)
    pd.testing.assert_series_equal(actual, expected, check_names=False)


def test_restricted_ga_is_deterministic_and_audits_rejections() -> None:
    x, y, dates, registry = _fixture()
    leaves = list(name_to_alias(registry).values())
    kwargs = dict(leaf_aliases=leaves, population=8, generations=2,
                  seed=23, max_output=4, max_depth=3, max_leaves=4)
    first = RestrictedFormulaGASearch(x, y, dates, registry, **kwargs).run()
    second = RestrictedFormulaGASearch(x, y, dates, registry, **kwargs).run()
    assert first == second
    assert first["proposal_attempt_count"] == (
        first["evaluated_attempt_count"] + first["rejected_attempt_count"])
    assert 1 <= len(first["selected"]) <= 4
    for row in first["selected"]:
        parse_formula(row["expression"], registry, max_depth=3, max_leaves=4)


def test_formula_cannot_reference_registry_feature_absent_from_frame() -> None:
    x, _, dates, registry = _fixture()
    reduced = x.drop(columns=["volume__maximum"])
    alias = name_to_alias(registry)["volume__maximum"]
    with pytest.raises(TSFreshFormulaError, match="absent"):
        evaluate_formula(alias, reduced, dates, registry)
