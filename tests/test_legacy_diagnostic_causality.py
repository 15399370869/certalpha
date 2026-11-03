from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from certalpha.legacy_diagnostics import asof_target
from certalpha.orchestrator import platform_style_metrics, tail_portfolio_metrics
from scripts._ws_run_factor import _chart_series, _execution_metrics


def fixture_panel():
    dates = pd.bdate_range("2020-01-01", periods=140)
    codes = [f"{i:06d}" for i in range(40)]
    prices = pd.DataFrame(100., index=dates, columns=codes)
    scores = pd.DataFrame(np.tile(np.arange(40., 0., -1.), (140, 1)), index=dates, columns=codes)
    return scores, pd.concat({"open": prices, "close": prices.copy()}, axis=1)


def run(kind, scores, panel, monkeypatch):
    if kind == "platform":
        return platform_style_metrics(scores, panel, top_n=10, impact_k=0)
    if kind == "tail":
        return tail_portfolio_metrics(scores, panel, top_n=10)
    monkeypatch.setattr("scripts._ws_run_factor._live", lambda *a, **k: None)
    forward = panel["close"].shift(-5) / panel["open"].shift(-1) - 1
    series, summary = _chart_series(lambda p: scores, panel, forward, "unused", top_n=10)
    return {**summary, "series": series}


@pytest.mark.parametrize("kind", ["platform", "tail", "chart"])
@pytest.mark.parametrize("replacement", [np.nan, np.inf, 200.0])
def test_future_price_and_missingness_never_change_historical_targets(kind, replacement, monkeypatch):
    scores, panel = fixture_panel()
    original = run(kind, scores, panel, monkeypatch)
    altered = panel.copy()
    altered.loc[scores.index[22], ("open", "000000")] = replacement
    altered.loc[scores.index[25], ("close", "000000")] = replacement
    if kind == "chart" and not np.isfinite(replacement):
        from certalpha.backtest_data_guard import BacktestDataGapError
        with pytest.raises(BacktestDataGapError):
            run(kind, scores, altered, monkeypatch)
        return
    changed = run(kind, scores, altered, monkeypatch)
    targets = lambda result: [(r["signal_date"], r["target_weights"]) for r in result["target_history"]]
    assert targets(original) == targets(changed)
    assert changed["eligible_for_formal_returns"] is False
    if not np.isfinite(replacement):
        assert changed["status"] == "INCOMPLETE_SELECTED_RETURNS"
        assert "ann_ret" not in changed and "sharpe" not in changed and "max_dd" not in changed
        if kind == "chart":
            assert changed["series"]["nav"] == []


@pytest.mark.parametrize("kind", ["platform", "tail", "chart"])
def test_truncation_preserves_all_common_target_weights(kind, monkeypatch):
    scores, panel = fixture_panel()
    full = run(kind, scores, panel, monkeypatch)
    prefix = run(kind, scores.iloc[:80], panel.iloc[:80], monkeypatch)
    by_date = {r["signal_date"]: r["target_weights"] for r in full["target_history"]}
    assert prefix["target_history"]
    for row in prefix["target_history"]:
        assert row["target_weights"] == by_date[row["signal_date"]]


def test_selection_is_finite_and_ties_are_deterministic():
    score = pd.Series([2., 2., np.inf, -np.inf, np.nan], index=["b", "a", "c", "d", "e"])
    assert asof_target(score, 1, minimum_extra=0) == ["a"]


def test_misaligned_tail_labels_do_not_silently_fallback():
    scores, panel = fixture_panel()
    with pytest.raises(ValueError, match="index/columns"):
        tail_portfolio_metrics(scores, panel, net_forward=scores.iloc[::-1])


def test_asof_universe_mask_applies_without_using_labels():
    scores, panel = fixture_panel()
    mask = scores.notna()
    mask["000000"] = False
    for function in (tail_portfolio_metrics, platform_style_metrics):
        result = function(scores, panel, top_n=10, universe_mask=mask)
        assert all("000000" not in row["target_weights"] for row in result["target_history"])


def test_both_workspace_modes_publish_only_execution_return_metrics():
    port = {"status": "COMPUTED", "portfolio": {"net": {
        "cagr": .12, "sharpe": .8, "max_drawdown": -.2}},
        "summary": {"net_return": .15, "gross_return": .18, "turnover": .3}}
    actual = _execution_metrics(port)
    assert actual["ann_ret"] == .12 and actual["sharpe"] == .8
    assert actual["max_dd"] == -.2 and actual["portfolio_turnover"] == .3
    assert actual["return_metrics_source"] == "portfolio_execution"
    assert "turnover" not in actual  # never overwrite prescreen turnover
    from pathlib import Path
    source = Path(__file__).parents[1].joinpath("scripts/_ws_run_factor.py").read_text(encoding="utf-8")
    assert 'metrics.update(_execution_metrics(result.get("portfolio_execution") or {}))' in source


@pytest.mark.parametrize("status", [None, "INSUFFICIENT_EXECUTION_EVIDENCE", "FAILED"])
def test_non_execution_outputs_cannot_fill_formal_metrics(status):
    actual = _execution_metrics({"status": status, "portfolio": {"net": {
        "cagr": 9., "sharpe": 99., "max_drawdown": -.001}}, "summary": {"net_return": 99.}})
    assert actual["return_metrics_source"] == "UNAVAILABLE"
    assert all(actual[field] is None for field in ("ann_ret", "sharpe", "max_dd", "portfolio_net_return"))


def test_nonfinite_execution_metrics_are_not_displayed_as_success():
    actual = _execution_metrics({"status": "COMPUTED", "portfolio": {"net": {
        "cagr": np.inf, "sharpe": np.nan, "max_drawdown": -np.inf}}})
    assert actual["return_metrics_source"] == "UNAVAILABLE"
    assert all(actual[field] is None for field in ("ann_ret", "sharpe", "max_dd"))
