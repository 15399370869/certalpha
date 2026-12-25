from types import SimpleNamespace

import numpy as np
import pandas as pd

from certalpha.comparison_style_horizon import HORIZONS, labels, residual


def test_label_uses_next_close_and_specific_mature_tradable_exit():
    days = pd.bdate_range("2023-12-01", periods=14)
    close = pd.DataFrame({"A": np.arange(14) + 10., "B": np.arange(14) + 20.}, index=days)
    buy = close.notna()
    sell = close.notna()
    buy.loc[days[1], "A"] = False
    sell.loc[days[4], "B"] = False
    returns, starts = labels(SimpleNamespace(close=close, buy=buy, sell=sell), days, days)
    for h in HORIZONS:
        panel, ends = returns[h]
        assert starts.iloc[0] == days[1] and ends.iloc[0] == days[1+h]
        assert panel.iloc[-(1+h):].isna().all().all()
        assert pd.isna(panel.iloc[0].A)
        if h == 3:
            assert pd.isna(panel.iloc[0].B)
        else:
            assert panel.iloc[0].B == close.iloc[h+1].B / close.iloc[1].B - 1


def test_dual_residual_matches_full_dummy_regression():
    g = pd.Series(["a", "a", "a", "b", "b", "c"])
    x = pd.Series([3., 8., 2., 7., 11., 5.])
    y = pd.Series([2., 9., 7., 2., 12., 0.])
    design = np.column_stack((pd.get_dummies(g, dtype=float), x))
    expected = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    np.testing.assert_allclose(residual(y, x, g), expected, atol=1e-11)
