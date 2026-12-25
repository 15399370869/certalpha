"""Synthetic boundary tests; no reserved-market-period analysis is performed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from certalpha import pku_data as data
from certalpha import pku_factor_runtime as runtime


def _prices():
    idx = pd.bdate_range("2023-07-24", "2023-08-15")
    return pd.DataFrame({"A": np.arange(len(idx), dtype=float) + 10}, index=idx)


def test_forward_returns_cut_before_calculation():
    prices = _prices()
    dev, labels = data.development_forward_returns(prices)
    assert dev.index.max() < pd.Timestamp(data.FINAL_VAL_START)
    assert labels.iloc[-5:].isna().all().all()
    assert labels.iloc[0, 0] == pytest.approx(prices.iloc[5, 0] / prices.iloc[0, 0] - 1)
    changed = prices.copy()
    changed.loc[changed.index >= data.FINAL_VAL_START] *= 1000
    dev_changed, labels_changed = data.development_forward_returns(changed)
    pd.testing.assert_frame_equal(dev, dev_changed)
    pd.testing.assert_frame_equal(labels, labels_changed)


def test_both_production_entrypoints_use_boundary(monkeypatch):
    scripts = str(Path(__file__).resolve().parents[1] / "scripts")
    monkeypatch.syspath_prepend(scripts)
    import pku_ml
    import pku_alpha_select

    prices = _prices()
    limits = prices * 0
    monkeypatch.setattr(data, "load_panel", lambda split, col: prices if col == "close" else limits)
    close_ml, labels_ml, limit_ml = pku_ml.build_y5(prices)
    close_alpha, limit_alpha, labels_alpha = pku_alpha_select.build_y5()
    pd.testing.assert_frame_equal(close_ml, close_alpha)
    pd.testing.assert_frame_equal(labels_ml, labels_alpha)
    pd.testing.assert_frame_equal(limit_ml, limit_alpha)
    assert labels_ml.iloc[-5:].isna().all().all()


def test_expression_panel_is_cut_before_it_is_returned(monkeypatch):
    prices = _prices()
    monkeypatch.setattr(data, "load_panel", lambda split, col: prices)
    panel = runtime.build_multifield_panel("train", end=pd.Timestamp("2023-08-07"))
    assert panel.index.max() == pd.Timestamp("2023-08-07")
    assert set(panel.columns.get_level_values("field")) == set(runtime.FIELD_MAP)


@pytest.mark.parametrize("horizon", [0, -1, True, 1.5])
def test_invalid_horizon_is_rejected(horizon):
    with pytest.raises(ValueError):
        data.development_forward_returns(_prices(), horizon)


def test_unsorted_or_duplicate_dates_rejected():
    prices = _prices()
    for invalid in (prices.iloc[::-1], pd.concat([prices, prices.iloc[[-1]]])):
        with pytest.raises(ValueError):
            data.development_forward_returns(invalid)
