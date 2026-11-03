from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from certalpha.prescreen import daily_rank_ic, coverage_of, prescreen
from certalpha.lookahead import detect_lookahead
from certalpha import combination


def test_rank_ic_rejects_reordered_or_duplicate_securities():
    x = pd.DataFrame([range(12)], columns=[str(i) for i in range(12)])
    with pytest.raises(ValueError, match="证券列"):
        daily_rank_ic(x, x[x.columns[::-1]])
    bad = x.copy(); bad.columns = ["duplicate"] * 12
    with pytest.raises(ValueError, match="重复"):
        daily_rank_ic(bad, bad)


def test_nonfinite_values_do_not_count_as_coverage_or_ic():
    x = pd.DataFrame([list(range(9)) + [np.inf, -np.inf, np.nan]])
    y = pd.DataFrame([range(12)])
    assert coverage_of(x) == 9 / 12
    assert daily_rank_ic(x, y, min_stocks=10).empty


def test_constant_factor_cannot_pass_prescreen_as_nan_ic():
    dates = pd.bdate_range("2020-01-01", periods=30)
    factor = pd.DataFrame(1.0, index=dates, columns=range(12))
    labels = pd.DataFrame(np.tile(np.arange(12), (30, 1)), index=dates, columns=factor.columns)
    result = prescreen(lambda p: p, factor, labels, info_metrics=False)
    assert not result.passed
    assert not result.icir_valid
    assert any("有效截面日不足" in x for x in result.failures)


def test_lookahead_requires_real_nonterminal_probe():
    panel = pd.DataFrame({"a": range(5)})
    for probes in ([], [4], [-1], [100]):
        with pytest.raises(ValueError):
            detect_lookahead(lambda p: p.shift(-1), panel, probe_dates=probes)
    assert detect_lookahead(lambda p: p.shift(-1), panel, probe_dates=[2])["lookahead"]
    with pytest.raises(ValueError, match="证据不足"):
        detect_lookahead(lambda p: p * np.nan, panel, probe_dates=[2])


def test_walkforward_requires_known_horizon_and_excludes_unmatured_labels(monkeypatch):
    dates = pd.bdate_range("2020-01-01", periods=80)
    cols = list(range(12))
    rng = np.random.default_rng(43)
    factors = {k: pd.DataFrame(rng.normal(size=(80, 12)), index=dates, columns=cols)
               for k in ("a", "b")}
    y = pd.DataFrame(rng.normal(size=(80, 12)), index=dates, columns=cols)
    pool = [{"expression": k, "mean_rankic": 0.1} for k in factors]
    assert combination.walkforward_weight_premium(pool, factors, y, list(factors),
        n_folds=2, min_train_days=10)["ic_weighted_wf"] is None
    real = combination.ic_weighted_combine
    weights_seen = []
    def wrapped(panels, weights, ids):
        weights_seen.append(dict(weights))
        return real(panels, weights, ids)
    monkeypatch.setattr(combination, "ic_weighted_combine", wrapped)
    def run(labels):
        weights_seen.clear()
        out = combination.walkforward_weight_premium(pool, factors, labels, list(factors),
            n_folds=2, min_train_days=10, label_horizon_days=5)
        return dict(weights_seen[0]), out
    first, out = run(y)
    altered = y.copy(); altered.iloc[35:40] *= -1
    second, _ = run(altered)
    assert first == second
    assert out["eval_start"].startswith(str(dates[40].date()))
    assert out["eval_days"] == 40
    assert out["ic_weighted_comparison_valid_days"] == 40
    missing = y.copy(); missing.iloc[40] = np.nan
    _, scoped = run(missing)
    assert scoped["eval_days"] == 40
    assert scoped["ic_weighted_comparison_valid_days"] == 39
