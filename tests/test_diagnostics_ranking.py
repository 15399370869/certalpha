# -*- coding: utf-8 -*-
"""诊断截面：排名只用当日可得信息，未来收益只用于评价。"""
import numpy as np
import pandas as pd
import pytest

from certalpha.multifactor_diagnostics import _rank_and_label


def test_missing_label_does_not_shrink_ranking_set():
    values = pd.Series({"A": 3.0, "B": 2.0, "C": 1.0})
    fwd = pd.Series({"A": 0.01, "B": 0.02, "C": np.nan})
    base = pd.Series({"A": True, "B": True, "C": True})

    rank, both, fwd_rank = _rank_and_label(values, fwd, base)

    # C 没有未来收益，但仍参与当日排名：A 在 3 只中最高 → +1。
    # 若先按未来收益筛股票再排名，A 只会得到 0.5，说明排序集合被未来信息污染。
    assert rank["A"] == 1.0
    assert rank["C"] == pytest.approx(-1 / 3)
    assert both.tolist() == [True, True, False]
    assert fwd_rank["B"] == 1.0
    assert np.isnan(fwd_rank["C"])


def test_mask_outside_universe_is_nan():
    values = pd.Series({"A": 1.0, "B": 2.0})
    fwd = pd.Series({"A": 0.01, "B": 0.02})
    base = pd.Series({"A": True, "B": False})
    rank, both, _ = _rank_and_label(values, fwd, base)
    assert np.isnan(rank["B"])
    assert not both["B"]