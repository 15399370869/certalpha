"""Known-answer check: full-window quality diagnostics must not select PIT columns."""
from types import SimpleNamespace

import pandas as pd

from certalpha import pit_data


def test_pit_keeps_observed_columns_excluded_by_full_window_quality(monkeypatch):
    dates = pd.DatetimeIndex(["2020-01-02", "2020-01-03"])
    close = pd.DataFrame({"000001": [1., 2.], "000002": [3., 4.]}, index=dates)
    bundle = SimpleNamespace(close=close, codes=["000001"], universe_type="all_market_daily")
    monkeypatch.setattr(pit_data, "_load_base_bundle", lambda *args: (bundle, dates[0]))
    seen = []
    monkeypatch.setattr(pit_data, "_market_rows", lambda idx, codes: seen.extend(codes) or pd.DataFrame())
    monkeypatch.setattr(pit_data, "_market_panels", lambda raw, idx, codes, adj: {"close": close[codes]})
    monkeypatch.setattr(pit_data._csmar, "csmar_data_anchor", lambda: "x" * 64)
    result = pit_data.get_panel(["close"], "all", "2020-01-02", "2020-01-03", asof_rule="after_close")
    assert seen == ["000001", "000002"]
    assert list(result.field("close").columns) == seen
    assert "diagnostic only" in result.metadata["quality_screen_use"]


def test_market_limit_status_missing_is_distinct_from_normal():
    dates = pd.DatetimeIndex(["2022-01-03", "2022-01-04", "2022-01-05"])
    raw = pd.DataFrame({"dt": dates, "code": ["000001"] * 3,
        "Opnprc": [10., 10., 10.], "Hiprc": [10., 10., 10.],
        "Loprc": [10., 10., 10.], "Clsprc": [10., 10., 10.],
        "Dnshrtrd": [1000.] * 3, "Dnvaltrd": [10000.] * 3,
        "Adjprcwd": [10.] * 3, "Adjprcnd": [10.] * 3,
        "LimitStatus": [0., None, 1.], "Markettype": [1.] * 3})
    got = pit_data._market_panels(raw, dates, ["000001"], "raw")
    assert got["limit_status_known"]["000001"].tolist() == [True, False, True]
    assert got["is_one_price_limit_up"]["000001"].tolist() == [False, False, True]
