# -*- coding: utf-8 -*-
"""fund_loader 测试: estimate/finance asof 语义与因果派生.

T1 estimate asof + 首条前 NaN
T2 eps_chg 只用之前研报(diff 因果)
T3 finance 保守滞后生效日 asof
T4 finance 90 日过期
T5 同一生效日多条取最后
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.fund_loader import (load_estimate_panels,   # noqa: E402
                                   load_finance_panels)


def _est_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def test_estimate_asof_and_eps_chg(tmp_path):
    """T1+T2: asof 合并; eps_chg = 相邻研报差(因果)。"""
    vd = tmp_path / "estimate"
    vd.mkdir()
    _est_csv(vd / "000001.csv", [
        {"date": "2018-01-10", "rating": "买入", "rpt_cnt_1m": 2,
         "eps_y1": 1.0, "rating_num": 4},
        {"date": "2018-01-20", "rating": "买入", "rpt_cnt_1m": 3,
         "eps_y1": 1.2, "rating_num": 4},
    ])
    dates = pd.bdate_range("2018-01-08", "2018-01-31")
    vp = load_estimate_panels(vd, dates, ["000001"])
    assert set(vp.keys()) == {"eps_now", "eps_chg", "rpt_cnt_3m", "rating_num"}
    eps = vp["eps_now"]["000001"]
    assert np.isnan(eps["2018-01-08"])          # 首条前
    assert eps["2018-01-10"] == 1.0
    assert eps["2018-01-19"] == 1.0             # asof: 仍用 01-10
    assert eps["2018-01-22"] == 1.2
    chg = vp["eps_chg"]["000001"]
    assert chg["2018-01-22"] == pytest.approx(0.2)
    assert np.isnan(chg["2018-01-10"])          # 第一篇无修正


def test_estimate_missing_code_nan(tmp_path):
    vd = tmp_path / "estimate"
    vd.mkdir()
    _est_csv(vd / "000001.csv", [
        {"date": "2018-01-10", "rpt_cnt_1m": 2, "eps_y1": 1.0}])
    dates = pd.DatetimeIndex(["2018-01-11"])
    vp = load_estimate_panels(vd, dates, ["000001", "999999"])
    assert vp["eps_now"]["999999"].isna().all()
    # 无 rating_num 列的 CSV → rating_num 全 NaN
    assert vp["rating_num"]["000001"].isna().all()


def test_finance_conservative_lag_asof(tmp_path):
    """T3: effective_date 已写入 CSV → asof 只用生效前的最近报告。"""
    vd = tmp_path / "finance"
    vd.mkdir()
    pd.DataFrame([
        {"report_period": "20180331", "effective_date": "2018-04-30",
         "常用指标|归母净利润": 100.0},
        {"report_period": "20180630", "effective_date": "2018-08-31",
         "常用指标|归母净利润": 220.0},
    ]).to_csv(vd / "000001.csv", index=False, encoding="utf-8-sig")
    dates = pd.DatetimeIndex(["2018-04-15", "2018-05-02", "2018-07-15",
                              "2018-09-02"])
    vp = load_finance_panels(vd, dates, ["000001"])
    np_ = vp["net_profit"]["000001"]
    assert np.isnan(np_.iloc[0])         # 04-15: 年报未生效
    assert np_.iloc[1] == 100.0          # 05-02: Q1 已生效(04-30)
    assert np_.iloc[2] == 100.0          # 07-15: 中报未生效
    assert np_.iloc[3] == 220.0          # 09-02: 中报生效(08-31)


def test_finance_stale_90d(tmp_path):
    """T4: 生效日距今 >90 天 → NaN(季频天然间隔内有效)。"""
    vd = tmp_path / "finance"
    vd.mkdir()
    pd.DataFrame([
        {"report_period": "20180331", "effective_date": "2018-01-30",
         "常用指标|归母净利润": 100.0},
    ]).to_csv(vd / "000001.csv", index=False, encoding="utf-8-sig")
    dates = pd.DatetimeIndex(["2018-02-01", "2018-06-01"])
    vp = load_finance_panels(vd, dates, ["000001"])
    np_ = vp["net_profit"]["000001"]
    assert np_.iloc[0] == 100.0
    assert np.isnan(np_.iloc[1])           # 121 天 → 过期


def test_finance_same_effective_keep_last(tmp_path):
    """T5: 同一生效日两条 → 取最后(最新报告期)。"""
    vd = tmp_path / "finance"
    vd.mkdir()
    pd.DataFrame([
        {"report_period": "20180331", "effective_date": "2018-04-30",
         "常用指标|归母净利润": 100.0},
        {"report_period": "20180630", "effective_date": "2018-04-30",
         "常用指标|归母净利润": 999.0},
    ]).to_csv(vd / "000001.csv", index=False, encoding="utf-8-sig")
    dates = pd.DatetimeIndex(["2018-05-02"])
    vp = load_finance_panels(vd, dates, ["000001"])
    assert vp["net_profit"]["000001"].iloc[0] == 999.0


if __name__ == "__main__":
    class _Counter:
        def __init__(self):
            self.passed = self.total = 0
        def pytest_runtest_logreport(self, report):
            if report.when == "call":
                self.total += 1
                self.passed += int(report.passed)
    counter = _Counter()
    r = pytest.main([__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
                    plugins=[counter])
    print(f"\n== 汇总: {counter.passed} / {counter.total} ==")
    sys.exit(r)
