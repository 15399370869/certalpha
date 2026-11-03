# -*- coding: utf-8 -*-
"""字段语义 v1 用例9-12 (PIT 行业 + 真实流通市值中性化) + industry_pit as-of.

用例9  行业切换日: 切换日之前用旧行业、之后用新行业 (ImplementDate <= t 生效)
用例10 缺失市值: 显式降级标记 + 残差 NaN, 不静默
用例11 小行业: n<最少样本 → 并入参考组 + diag 诊断
用例12 病态矩阵: 条件数超阈 → fail-closed (LinAlgError)
另: build_size_mv 对数防护、industry_pit 未覆盖诊断、空体系拒绝。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from certalpha.industry_pit import (  # noqa: E402
    industry_pit_asof,
)
from certalpha.neutralize import (  # noqa: E402
    build_size_mv,
    neutralize_with_industry,
)

DATES = pd.bdate_range("2023-01-02", periods=60)


def _mk_records(rows):
    return pd.DataFrame(rows, columns=[
        "Symbol", "IndustryClassificationID", "ImplementDate",
        "IndustryCode", "IndustryName", "InstitutionID"])


# ---------------- 用例9: 行业切换日 PIT 生效 ----------------

def test_case9_industry_switch_boundary():
    rec = _mk_records([
        ("000001", "P0203", "2020-01-01", "430101", "房地产开发", 1),
        ("000001", "P0203", "2023-02-01", "431105", "白酒", 1),   # 切换日
        ("000002", "P0203", "2020-01-01", "430101", "房地产开发", 1),
    ])
    panel, diag = industry_pit_asof(rec, DATES, ["000001", "000002"])
    # 切换日 2023-02-01 之前 (最后一日 < 02-01) → 旧行业
    before = panel.loc[DATES[DATES < "2023-02-01"], "000001"]
    after = panel.loc[DATES[DATES >= "2023-02-01"], "000001"]
    assert (before == "430101").all(), "切换日前必须用旧行业 (不读未来)"
    assert (after == "431105").all(), "切换日起必须用新行业 (边界日生效)"
    # 000002 无切换 → 恒旧行业; 未覆盖股票不在入参 → 不出现
    assert (panel["000002"] == "430101").all()
    assert diag["n_switches"] == 1


def test_industry_pit_uncovered_is_nan_explicit():
    rec = _mk_records([("000001", "P0203", "2020-01-01", "A", "x", 1)])
    panel, diag = industry_pit_asof(rec, DATES, ["000001", "999999"])
    assert panel["999999"].isna().all(), "无记录 → NaN 显式, 不回填默认行业"
    assert diag["n_uncovered"] == 1


def test_industry_pit_empty_classification_rejected():
    rec = _mk_records([("000001", "P0203", "2020-01-01", "A", "x", 1)])
    with pytest.raises(ValueError, match="拒绝空集"):
        industry_pit_asof(rec, DATES, ["000001"], classification_id="P9999")


# ---------------- build_size_mv 对数防护 ----------------

def test_build_size_mv_log_guard():
    mv = pd.DataFrame([[100.0, 0.0, -5.0, np.nan]], index=DATES[:1],
                      columns=["a", "b", "c", "d"])
    out = build_size_mv(mv)
    assert np.isclose(out["a"].iloc[0], np.log(100.0))
    assert np.isnan(out["b"].iloc[0]) and np.isnan(out["c"].iloc[0])


# ---------------- 用例10: 缺失市值显式降级 ----------------

def _two_industry_frame(n_per=30, switch=False):
    """合成: 30 股行业A + 30 股行业B; 因子与规模弱相关。"""
    cols = [f"s{i:03d}" for i in range(60)]
    rng = np.random.default_rng(7)
    size = pd.DataFrame(rng.normal(24, 1, (len(DATES), 60)), DATES, cols)
    fac = pd.DataFrame(0.3 * size + rng.normal(0, 1, (len(DATES), 60)),
                       DATES, cols)
    ind = pd.DataFrame(np.where(np.arange(60) < 30, "A", "B")[None, :].repeat(
        len(DATES), axis=0), DATES, cols, dtype=object)
    return fac, size, ind


def test_case10_missing_mv_degraded_not_silent():
    fac, size, ind = _two_industry_frame()
    # 每日一半股票市值缺失
    size.iloc[:, ::2] = np.nan
    resid, diag = neutralize_with_industry(fac, size, ind)
    assert diag["degraded"] is True
    assert diag["missing_mv_n"] > 0
    # 缺市值股票的残差必须 NaN (不静默给值)
    day0_missing = size.iloc[0][size.iloc[0].isna()].index
    assert resid.loc[DATES[0], day0_missing].isna().all()
    # 有市值的股票正常出残差
    day0_ok = size.iloc[0][size.iloc[0].notna()].index
    assert resid.loc[DATES[0], day0_ok].notna().all()


def test_case10_all_mv_missing_skips_day_explicit():
    fac, size, ind = _two_industry_frame()
    size[:] = np.nan
    resid, diag = neutralize_with_industry(fac, size, ind)
    assert diag["days_neutralized"] == 0
    assert diag["degraded"] is True
    assert any("size_mv_all_missing" in r for r in diag["degraded_reasons"])
    assert resid.isna().all().all()


# ---------------- 用例11: 小行业并入参考组 + 诊断 ----------------

def test_case11_small_industry_folded_into_reference():
    cols = [f"s{i:03d}" for i in range(60)]
    rng = np.random.default_rng(11)
    size = pd.DataFrame(rng.normal(24, 1, (len(DATES), 60)), DATES, cols)
    fac = pd.DataFrame(0.2 * size + rng.normal(0, 1, (len(DATES), 60)),
                       DATES, cols)
    # 55 股行业A(大) + 5 股行业C(小, n=5<10) — 不炸, 小行业并入参考组
    ind = pd.DataFrame(np.where(np.arange(60) < 55, "A", "C")[None, :].repeat(
        len(DATES), axis=0), DATES, cols, dtype=object)
    resid, diag = neutralize_with_industry(fac, size, ind)
    assert diag["days_neutralized"] == len(DATES), "小行业不得导致中止"
    assert diag["small_industry_days"] > 0, "小行业必须计入诊断 (用例11)"
    assert resid.notna().all().all()


# ---------------- 用例12: 条件数超阈 fail-closed ----------------

def test_case12_degenerate_design_fail_closed():
    # 构造病态: size 与 y 完全共线且行业哑变量与 size 同构 → 近奇异
    cols = [f"s{i:03d}" for i in range(40)]
    rng = np.random.default_rng(12)
    base = rng.normal(0, 1, (len(DATES), 40))
    size = pd.DataFrame(base.copy(), DATES, cols)      # log(mv) 数值上= base
    fac = pd.DataFrame(base.copy(), DATES, cols)       # y 完全 = size
    # 行业: 前20 "X" 后20 "Y" → 哑变量 = size 的符号型共线 → 条件数爆炸
    ind = pd.DataFrame(np.where(np.arange(40) < 20, "X", "Y")[None, :].repeat(
        len(DATES), axis=0), DATES, cols, dtype=object)
    with pytest.raises(np.linalg.LinAlgError, match="条件数"):
        # cond_max 放宽到不可能满足的阈值来验证 fail-closed 通道
        neutralize_with_industry(fac, size, ind, cond_max=1.0)


# ---------------- 正常路径: 中性化确实去掉规模暴露 ----------------

def test_happy_path_removes_size_exposure():
    fac, size, ind = _two_industry_frame()
    resid, diag = neutralize_with_industry(fac, size, ind)
    # 残差与规模的截面相关应显著低于原因子
    def _mean_cs_corr(a, b):
        cs = []
        for d in a.index:
            m = a.loc[d].notna() & b.loc[d].notna()
            if m.sum() > 10:
                cs.append(np.corrcoef(a.loc[d, m], b.loc[d, m])[0, 1])
        return float(np.nanmean(cs))
    before = abs(_mean_cs_corr(fac, size))
    after = abs(_mean_cs_corr(resid, size))
    assert after < before * 0.5, f"中性化后规模相关未显著下降: {before:.3f}→{after:.3f}"
    assert diag["covariate"] == "log(float_mv) 真实流通市值"
    assert diag["industry"] == "PIT(asof ImplementDate)"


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
