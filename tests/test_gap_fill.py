# -*- coding: utf-8 -*-
"""PCHIP 短缺口填补：只填 1–3 日内部缺口，并逐格留痕。"""
import numpy as np
import pandas as pd

from certalpha.gap_fill import fill_panel_gaps


def panel_with(close, *, code="000001"):
    idx = pd.date_range("2020-01-01", periods=len(close), freq="D")
    frame = pd.DataFrame({"close": close}, index=idx, dtype=float)
    for field in ("open", "high", "low", "volume", "amount"):
        frame[field] = frame["close"]
    return pd.concat({field: frame[[field]].rename(columns={"close": code})
                      if field == "close" else frame[[field]].rename(columns={field: code})
                      for field in ("open", "high", "low", "close", "volume", "amount")},
                     axis=1)


def test_fills_internal_gaps_up_to_three_days():
    close = [10.0, 11.0, np.nan, 13.0, np.nan, np.nan, 16.0,
             np.nan, np.nan, np.nan, 20.0, 21.0]
    panel, report = fill_panel_gaps(panel_with(close), fields=("close",), max_gap=3)
    values = panel[("close", "000001")].to_numpy()
    assert np.isfinite(values).all()
    assert np.allclose(values, np.arange(10.0, 22.0))
    assert report["filled_cells"] == 6
    assert report["gap_length_counts"] == {"1": 1, "2": 1, "3": 1}
    mask = panel.attrs["pchip_fill_mask"][("close", "000001")]
    assert mask.sum() == 6


def test_keeps_long_gap_and_edge_missing():
    close = [np.nan, 11.0, np.nan, np.nan, np.nan, np.nan, 16.0, 17.0]
    panel, report = fill_panel_gaps(panel_with(close), fields=("close",), max_gap=3)
    values = panel[("close", "000001")].to_numpy()
    assert np.isnan(values[0])
    assert np.isnan(values[2:6]).all()
    assert report["filled_cells"] == 0


def test_report_has_examples_and_remaining_missing():
    close = [10.0, np.nan, 12.0, 13.0, np.nan, np.nan, np.nan, np.nan, 18.0]
    panel, report = fill_panel_gaps(panel_with(close), fields=("close",), max_gap=3)
    assert report["filled_cells"] == 1
    assert report["unfilled_cells"] >= 4
    assert report["examples"][0]["code"] == "000001"
    assert report["examples"][0]["field"] == "close"


def test_max_gap_boundary():
    close = [10.0, np.nan, np.nan, 13.0]
    for max_gap, expected in ((1, 0), (2, 2), (3, 2)):
        _, report = fill_panel_gaps(panel_with(close), fields=("close",),
                                    max_gap=max_gap)
        assert report["filled_cells"] == expected


def test_suspended_gap_is_not_filled():
    panel = panel_with([10.0, np.nan, 12.0, 13.0])
    suspended = pd.DataFrame(False, index=panel.index, columns=["000001"])
    suspended.iloc[1, 0] = True
    _, report = fill_panel_gaps(panel, fields=("close",), max_gap=3,
                                block_mask=suspended)
    assert report["filled_cells"] == 0


def test_suspended_gap_is_filled_but_annotated():
    panel = panel_with([10.0, np.nan, 12.0, 13.0])
    suspended = pd.DataFrame(False, index=panel.index, columns=["000001"])
    suspended.iloc[1, 0] = True
    _, report = fill_panel_gaps(panel, fields=("close",), max_gap=3,
                                suspend_mask=suspended)
    assert report["filled_cells"] == 1
    assert report["suspended_cells"] == 1


def test_limitation_and_report_file(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from _ws_run_factor import _pchip_limitation, _attach_pchip_report

    report = {
        "method": "pchip", "max_gap": 3, "fields": ["close"],
        "filled_cells": 6, "stocks": 1, "by_field": {"close": 6},
        "gap_length_counts": {"1": 6}, "longest_gap": 1,
        "examples": [{"field": "close", "code": "000001",
                      "date": "2020-01-02", "value": 11.0}],
        "unfilled_cells": 2, "remaining_missing": {"close": 2},
        "ohlc_adjusted_cells": 0, "suspended_cells": 1,
        "cells": [{"field": "close", "code": "000001",
                   "date": "2020-01-02", "value": 11.0, "suspended": True}],
        "cells_truncated": False,
    }
    text = _pchip_limitation(report)
    assert "PCHIP" in text and "1–3" in text and "合成观测" in text
    assert "未填补" in text and "000001" in text and "停牌日" in text

    result, paper = {}, {"limitations": []}
    _attach_pchip_report(result, paper, {"pchip_fill": report}, tmp_path)
    assert result["pchip_fill"]["filled_cells"] == 6
    assert "cells" not in result["pchip_fill"]
    assert paper["limitations"]
    assert (tmp_path / "pchip_fill_report.json").exists()
    assert (tmp_path / "pchip_fill_cells.csv").exists()


def test_filled_panel_passes_backtest_guard():
    from certalpha.backtest_data_guard import require_complete_backtest_inputs

    close = [10.0, np.nan, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]
    panel, _ = fill_panel_gaps(panel_with(close), fields=("open", "close"), max_gap=3)
    fwd = pd.DataFrame(0.01, index=panel.index, columns=["000001"])
    require_complete_backtest_inputs(panel, fwd, hold=1, expression="close")
