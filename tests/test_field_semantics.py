# -*- coding: utf-8 -*-
"""field_semantics v1 预注册验收 (docs/field_semantics_v1.md §6).

覆盖: 用例4 单季还原 / 用例5 跨年TTM / 用例8 89-90-91边界 /
      ROE_TTM 冻结公式与显式缺失 / 语义分类与未登记拒绝 / 断季显式NaN。
用例1/2/3/6/7 (PIT披露可见性与版本链) 在 csmar_loader 版本链测试 (test_pit_version_chain)。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from certalpha.field_semantics import (  # noqa: E402
    FIELD_SEMANTICS,
    classify_field,
    estimate_ttl,
    financial_disclosure_deadline,
    financial_ttl,
    roe_ttm,
    rolling_ttm,
    semantics_export,
    single_quarter_from_ytd,
    ttm_from_ytd,
    ttl_for,
)


def _ytd(rows):
    """rows: [(报告期末, 值)] → Series"""
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d, _ in rows])
    return pd.Series([v for _, v in rows], index=idx, dtype="float64")


# ---------- 用例4: Q1/H1/Q3/FY 单季还原逐位相等 ----------

def test_case4_single_quarter_ytd_diff():
    # 某股 2022 年累计净利: Q1=10, H1=25, 9M=45, FY=80 → 单季 10,15,20,35
    ytd = _ytd([("2022-03-31", 10.0), ("2022-06-30", 25.0),
                ("2022-09-30", 45.0), ("2022-12-31", 80.0)])
    sq = single_quarter_from_ytd(ytd)
    assert sq.tolist() == pytest.approx([10.0, 15.0, 20.0, 35.0])
    # TTM(FY2022) = 4 季和 = 80 (累计与 TTM 在整年闭合时相等是自然性质)
    assert float(ttm_from_ytd(ytd).iloc[-1]) == pytest.approx(80.0)


def test_case4_partial_year_ttm_requires_4_quarters():
    # 只有两季 → 不满 4 季, TTM 显式缺失 (不冒充)
    ytd = _ytd([("2023-03-31", 10.0), ("2023-06-30", 25.0)])
    ttm = ttm_from_ytd(ytd)
    assert ttm.isna().all(), "不足4季的 TTM 必须 NaN, 不得用已有季冒充"


# ---------- 用例5: 跨年 TTM (FY 与次年 Q1 组合滚动) ----------

def test_case5_cross_year_ttm_window():
    rows = [
        ("2021-03-31", 5.0), ("2021-06-30", 14.0),
        ("2021-09-30", 26.0), ("2021-12-31", 40.0),   # 单季 5,9,12,14
 ("2022-03-31", 12.0),   # 新财年 Q1: YTD=单季 12 (财年从零累计, 非跨年累计)
 ]
    ytd = _ytd(rows)
    sq = single_quarter_from_ytd(ytd)
    assert sq.tolist() == pytest.approx([5.0, 9.0, 12.0, 14.0, 12.0])
    ttm = rolling_ttm(sq)
    # TTM(2022Q1) = 单季(2021Q2..Q4) + 单季(2022Q1) = 9+12+14+12 = 47
    assert float(ttm.iloc[-1]) == pytest.approx(47.0)
    # 窗口首末边界: FY2021 TTM=40 (5+9+12+14)
    assert float(ttm.iloc[3]) == pytest.approx(40.0)


def test_case5_broken_quarter_explicit_nan():
    # 缺 2021-09-30 报告 → Q4 无法差分 → 显式 NaN (坑: 断季不猜)
    ytd = _ytd([("2021-03-31", 5.0), ("2021-06-30", 14.0),
                ("2021-12-31", 40.0)])
    sq = single_quarter_from_ytd(ytd)
    assert np.isnan(sq.iloc[-1]), "断季后 Q4 单季必须 NaN (显式缺失)"


def test_case4_illegal_report_period_rejected():
    ytd = _ytd([("2022-04-30", 10.0)])   # 月份非 3/6/9/12
    with pytest.raises(ValueError, match="报告期月份"):
        single_quarter_from_ytd(ytd)


# ---------- ROE_TTM 冻结公式 + 显式缺失 ----------

def test_roe_ttm_frozen_formula():
    idx = pd.bdate_range("2023-01-02", periods=3)
    cols = ["000001", "000002"]
    np_ttm = pd.DataFrame([[12.0, 24.0]] * 3, index=idx, columns=cols)
    eq_t = pd.DataFrame([[100.0, 200.0]] * 3, index=idx, columns=cols)
    eq_lag = pd.DataFrame([[80.0, 160.0]] * 3, index=idx, columns=cols)
    out = roe_ttm(np_ttm, eq_t, eq_lag)
    # 000001: 12 / ((100+80)/2) = 12/90
    assert float(out.iloc[0, 0]) == pytest.approx(12.0 / 90.0, rel=1e-6)
    # 000002: 24 / ((200+160)/2) = 24/180
    assert float(out.iloc[0, 1]) == pytest.approx(24.0 / 180.0, rel=1e-6)


def test_roe_ttm_missing_lag_is_nan_not_silent_fallback():
    idx = pd.bdate_range("2023-01-02", periods=2)
    np_ttm = pd.DataFrame([[12.0, 24.0]] * 2, index=idx, columns=["a", "b"])
    eq_t = pd.DataFrame([[100.0, 200.0]] * 2, index=idx, columns=["a", "b"])
    eq_lag = pd.DataFrame([[np.nan, 160.0]] * 2, index=idx, columns=["a", "b"])
    out = roe_ttm(np_ttm, eq_t, eq_lag)
    # 缺 4Q 前净资产 → NaN (禁止静默改用期末净资产, 冻结稿 §2/坑5)
    assert np.isnan(out["a"].iloc[0])
    assert np.isfinite(out["b"].iloc[0])


def test_roe_ttm_zero_denominator_nan():
    idx = pd.bdate_range("2023-01-02", periods=1)
    z = pd.DataFrame([[0.0]], index=idx, columns=["a"])
    out = roe_ttm(pd.DataFrame([[1.0]], index=idx, columns=["a"]), z, z)
    assert np.isnan(out.iloc[0, 0]), "分母为 0 → NaN (不除出 inf)"


# ---------- 用例8: 89/90/91 天边界 ----------

def test_case8_estimate_ttl_89_90_91():
    t0 = pd.Timestamp("2026-01-01")
    assert estimate_ttl(t0, t0 + pd.Timedelta(days=89))["state"] == "valid"
    assert estimate_ttl(t0, t0 + pd.Timedelta(days=90))["state"] == "warn"
    assert estimate_ttl(t0, t0 + pd.Timedelta(days=91))["state"] == "expired"


# ---------- 财务法定 TTL (§4 表) ----------

def test_financial_ttl_statutory_deadline_plus_15():
    # Q1 报告期 2026-03-31 → 截止 4-30, +15 → 5-15
    assert financial_disclosure_deadline(pd.Timestamp("2026-03-31")) == \
        pd.Timestamp("2026-04-30")
    rp = pd.Timestamp("2026-03-31")
    assert financial_ttl(rp, pd.Timestamp("2026-04-25"))["state"] == "valid"
    assert financial_ttl(rp, pd.Timestamp("2026-05-10"))["state"] == "warn"
    assert financial_ttl(rp, pd.Timestamp("2026-05-16"))["state"] == "expired"
    # FY2025 (2025-12-31) → 截止 次年4-30
    assert financial_disclosure_deadline(pd.Timestamp("2025-12-31")) == \
        pd.Timestamp("2026-04-30")
    # H1 8-31, Q3 10-31
    assert financial_disclosure_deadline(pd.Timestamp("2026-06-30")) == \
        pd.Timestamp("2026-08-31")
    assert financial_disclosure_deadline(pd.Timestamp("2026-09-30")) == \
        pd.Timestamp("2026-10-31")


# ---------- 语义分类: 三分类齐全 + 未登记拒绝 ----------

def test_classify_three_buckets_and_unregistered_rejected():
    assert classify_field("revenue") == "flow"
    assert classify_field("equity_parent") == "stock"
    assert classify_field("roe") == "ratio"
    assert classify_field("close") == "price_volume"
    assert classify_field("industry") == "industry"
    with pytest.raises(KeyError, match="未在 field_semantics"):
        classify_field("definitely_not_a_field")


def test_ratio_never_rolls_ratio_values():
    # 冻结稿 §1: ratio 聚合 = 由底层重算; 分类器必须把比率标成 ratio
    # (滚动平均历史比率的实现路径被 classify 拦在语义层 — 用例的语义断言)
    for f in ("roe", "pb", "pe_ttm", "gross_margin", "debt_ratio"):
        assert FIELD_SEMANTICS[f]["value_semantics"] == "ratio"
        assert "rolling" not in FIELD_SEMANTICS[f]["aggregation"]


def test_ttl_for_dispatch_requires_context():
    t = pd.Timestamp("2026-06-01")
    # 财务字段不给 report_period → 拒绝 (不猜)
    with pytest.raises(ValueError, match="report_period"):
        ttl_for("revenue", t)
    with pytest.raises(ValueError, match="announced_at"):
        ttl_for("rating_num", t)
    assert ttl_for("close", t)["state"] == "valid"


def test_semantics_export_versioned_and_serializable():
    import json
    ex = semantics_export()
    assert ex["version"] == "field-semantics-v1"
    json.dumps(ex, ensure_ascii=False)   # 可序列化 (前端/合同导出前提)
    assert "financial_statutory_15d" in ex["ttl_rules"]
    # 24 可生成 + held_back 11 均已登记 (静态可生成清单见冻结稿 §5.1)
    for f in ("roe", "pe_ttm", "revenue", "equity_parent"):
        assert f in ex["fields"]


if __name__ == "__main__":
    class _Counter:
        def __init__(self):
            self.passed = self.total = 0

        def pytest_runtest_logreport(self, report):
            if report.when == "call":
                self.total += 1
                self.passed += int(report.passed)

    _c = _Counter()
    _r = pytest.main([__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
                     plugins=[_c])
    print('{"passed": %d, "total": %d, "status": "%s"}'
          % (_c.passed, _c.total, "pass" if _r == 0 else "fail"))
    sys.exit(_r)
