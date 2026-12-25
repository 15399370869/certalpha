# -*- coding: utf-8 -*-
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import certalpha.pit_data as pit  # noqa: E402
from certalpha.data_access_guard import (assert_no_market_data_bypasses,
                                         scan_market_data_bypasses)  # noqa: E402
from certalpha.panel_loader import PanelBundle  # noqa: E402

DATES = pd.bdate_range("2024-01-02", periods=4)
CODES = ["000001", "000002"]


def _df(v, dtype=float):
    return pd.DataFrame(v, index=DATES, columns=CODES, dtype=dtype)


@pytest.fixture
def fake_world(monkeypatch):
    close = _df([[10, 20], [11, 21], [12, 22], [13, 23]])
    panel = pd.concat({"close": close, "net_profit": close * 10,
                       "total_mv": close * 100}, axis=1)
    bundle = PanelBundle(panel, close, close, close, close, close, close,
                         CODES, [], {}, {"source": "synthetic"},
                         universe_mask=_df([[1, 0], [1, 1], [1, 1], [0, 1]], bool),
                         universe_type="point_in_time")
    monkeypatch.setattr(pit, "_load_base_bundle", lambda a, b, u, *options: (bundle, a))
    monkeypatch.setattr(pit._csmar, "csmar_data_anchor", lambda: "anchor-1")
    monkeypatch.setattr(pit._csmar, "load_finance_panels_b", lambda d, c, **kwargs: (
        {"net_profit": close * 10}, {"synthetic": True}))
    market = pd.DataFrame({
        "dt": np.repeat(DATES, 2), "code": CODES * 4,
        "Opnprc": [9, 19, 10, 20, 11, 21, 12, 22],
        "Hiprc": [10, 20, 11, 21, 12, 22, 13, 23],
        "Loprc": [9, 19, 10, 20, 11, 21, 12, 22],
        "Clsprc": [10, 20, 11, 21, 12, 22, 13, 23],
        "Dnshrtrd": 1, "Dnvaltrd": 2,
        "Adjprcwd": [100, 200, 110, 210, 120, 220, 130, 230],
        "Adjprcnd": [50, 100, 55, 105, 60, 110, 65, 115],
        "LimitStatus": [0, 0, 1, 0, 0, -1, 0, 0],
    })
    monkeypatch.setattr(pit, "_market_rows", lambda d, c: market.copy())
    monkeypatch.setattr(pit, "_listing_panels", lambda d, c: (
        {"is_listed": _df([[1, 1]] * 4, bool),
         "is_delisted": _df([[0, 0]] * 4, bool)}, {"synthetic": True}))
    monkeypatch.setattr(pit, "_suspension_panels", lambda d, c: {
        "is_suspended": _df([[0, 0], [0, 0], [0, 1], [0, 0]], bool),
        "is_partial_suspension": _df([[0, 0]] * 4, bool)})
    monkeypatch.setattr(pit, "_st_panels", lambda d, c: {
        "is_st": _df([[0, 0]] * 4, bool), "is_star_st": _df([[0, 0]] * 4, bool)})
    monkeypatch.setattr(pit, "load_industry_class", lambda d, c, **kw: (
        pd.DataFrame([["I1", "I2"]] * 4, index=DATES, columns=CODES),
        {"classification_id": "P0203"}))


def test_contract_is_complete_and_hashed():
    required = {"available_at", "frequency", "adjustment", "missing_means",
                "source", "same_day_use", "revision_policy", "raw_lineage",
                "cleaning_lineage"}
    exported = pit.field_contracts()
    assert {"close", "universe_member", "is_suspended", "is_st", "is_star_st",
            "industry", "net_profit"} <= set(exported)
    assert all(required <= set(v) for v in exported.values())
    assert len(pit.contract_hash()) == 64


def test_get_panel_adjustment_status_and_lineage(fake_world):
    fields = ["close", "adjustment_factor", "universe_member", "is_suspended",
              "is_limit_up", "is_tradable", "industry", "net_profit"]
    got = pit.get_panel(fields, "hs300", str(DATES[0].date()),
                        str(DATES[-1].date()), asof_rule="after_close",
                        adjustment="csmar_total_return")
    assert got.field("close").loc[DATES[0], "000001"] == 100
    assert got.field("adjustment_factor").loc[DATES[0], "000001"] == 10
    assert bool(got.field("universe_member").loc[DATES[0], "000002"]) is False
    assert bool(got.field("is_suspended").loc[DATES[2], "000002"]) is True
    assert bool(got.field("is_tradable").loc[DATES[2], "000002"]) is False
    assert got.metadata["query_hash"]
    assert got.lineage["net_profit"]["source_manifest_anchor"] == "anchor-1"


@pytest.mark.parametrize(("version", "lag"), [("legacy_v1", 0), ("periods_roster_v2", 1)])
def test_before_open_lag_rules(fake_world, version, lag):
    got = pit.get_panel(["close", "net_profit", "universe_member"], "hs300",
                        str(DATES[0].date()), str(DATES[-1].date()),
                        asof_rule="before_open", adjustment="raw", pit_version=version)
    assert np.isnan(got.field("close").iloc[0, 0])
    assert got.field("close").iloc[1, 0] == 10
    assert np.isnan(got.field("net_profit").iloc[0, 0])
    members = got.field("universe_member")
    if lag:
        assert members.iloc[0].isna().all()
    assert bool(members.iloc[lag, 0]) is True
    assert got.metadata["query"]["availability_lag"] == {
        "close": 1, "net_profit": 1, "universe_member": lag}


def test_fail_closed_inputs(fake_world):
    with pytest.raises(ValueError, match="负数"):
        pit.get_panel(["close"], "hs300", str(DATES[0].date()),
                      str(DATES[-1].date()), availability_lag=-1)
    with pytest.raises(KeyError, match="未登记"):
        pit.get_panel(["magic_alpha"], "hs300", str(DATES[0].date()),
                      str(DATES[-1].date()))
    with pytest.raises(ValueError, match="adjustment"):
        pit.get_panel(["close"], "hs300", str(DATES[0].date()),
                      str(DATES[-1].date()), adjustment="mystery")


def test_static_guard_rejects_market_parquet_bypass(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("import pandas as pd\nDATA='panel_train'\n"
                   "x=pd.read_parquet(DATA + '/close.parquet')\n", encoding="utf-8")
    hits = scan_market_data_bypasses(tmp_path, [bad])
    assert len(hits) == 1 and hits[0].line == 3
    with pytest.raises(RuntimeError, match="绕开 get_panel"):
        assert_no_market_data_bypasses(tmp_path, [bad])


def test_repository_has_no_market_parquet_bypass():
    # 全仓业务代码受门禁约束；只有 data_access_guard.DATA_ADAPTERS 可触碰物理表。
    assert_no_market_data_bypasses(ROOT)


if __name__ == "__main__":
    class Counter:
        passed = total = 0
        def pytest_runtest_logreport(self, report):
            if report.when == "call":
                self.total += 1
                self.passed += int(report.passed)
    c = Counter()
    rc = int(pytest.main([__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
                         plugins=[c]))
    print(json.dumps({"passed": c.passed, "total": c.total, "skipped": 0,
                      "status": "pass" if rc == 0 else "fail",
                      "static_only": False}))
    raise SystemExit(rc)
