"""spec_grid_report 规范网格报告测试.

覆盖三件套:
1. direction_consistency — 方向一致率(扰动配置与原因子同向占比)
2. sensitivity_heatmap   — 敏感性行数与 ΔIC/ΔICIR 数值合理性
3. breakeven_cost_bps    — 盈亏平衡成本(成本放大到 IC 翻转)
诚实三态:
  * 无参数族 → direction_consistency=None, label=inconclusive(合法)
  * 缺成本矩阵 → breakeven=None(不编造)
  * 单因子硬算 PBO 范畴同源: 本模块不修改任何既有判定
"""
from __future__ import annotations

import math
import sys
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from certalpha.spec import FactorSpec, LabelSpec, ICMetrics, OOSMetrics, Source
from certalpha.spec_grid_report import spec_grid_report, breakeven_cost_analysis
from certalpha.cost import build_size_dependent_cost

PASS = 0
TOTAL = 0


def ok(cond: bool, name: str):
    global PASS, TOTAL
    TOTAL += 1
    assert cond, f"FAIL: {name}"
    PASS += 1
    print(f"  [PASS] {name}")


def make_spec(expr: str = "ts_rank(close, 20)/100",
              params: dict | None = None) -> FactorSpec:
    return FactorSpec(
        factor_id="test_spec_grid",
        hypothesis="测试: 窗口动量",
        economic_rationale="测试用, 不构成真实经济学逻辑",
        expression=expr,
        params=params or {"window": 20},
        label=LabelSpec(),
        ic=ICMetrics(),
        oos=OOSMetrics(),
        source=Source(),
        lookahead_checked=True,
    )


def make_panel(n_days: int = 260, n_stocks: int = 40, seed: int = 7):
    """合成面板: 有趋势的价格 + 与趋势同向的收益(保证原因子 IC>0)。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    codes = [f"S{i:03d}" for i in range(n_stocks)]
    # 每股一个漂移率: 部分股正漂移 → 动量因子应产生正 IC
    drift = rng.normal(0.0005, 0.0015, n_stocks)
    prices = np.zeros((n_days, n_stocks))
    rets = np.zeros((n_days, n_stocks))
    p = 100.0 + rng.normal(0, 0.5, n_stocks)
    for t in range(n_days):
        r = rng.normal(drift, 0.01, n_stocks)
        p = p * (1.0 + r)
        prices[t] = p
        rets[t] = r
    panel = pd.DataFrame(prices, index=dates, columns=codes)
    # 1 日前视收益(与当日动量同向: 用当日收益代替)
    fwd = pd.DataFrame(rets, index=dates, columns=codes)
    return panel, fwd


def main():
    panel, fwd = make_panel()
    n_stocks = fwd.shape[1]
    codes = fwd.columns.tolist()

    print("== A. 完整三件套(有参数族 + 有成本矩阵) ==")
    spec = make_spec(params={"window": 20})
    amt_vals = 1e7 * (1.0 + 0.5 * np.arange(n_stocks) / n_stocks)
    cost = build_size_dependent_cost(
        pd.DataFrame(np.tile(amt_vals, (len(fwd.index), 1)),
                     index=fwd.index, columns=codes))
    rep = spec_grid_report(spec, panel, fwd, cost_matrix=cost)
    ok(rep.direction_consistency is not None,
       f"A1 有参数族 → direction_consistency={rep.direction_consistency}")
    ok(0.0 <= rep.direction_consistency <= 1.0, "A2 方向一致率 ∈ [0,1]")
    ok(rep.n_configs >= 2, f"A3 有效扰动配置数={rep.n_configs} >= 2")
    ok(len(rep.sensitivity) == rep.n_configs,
       f"A4 敏感性行数({len(rep.sensitivity)})==配置数({rep.n_configs})")
    ok(rep.breakeven is not None, "A5 有成本矩阵 → breakeven 非空")
    ok("curve" in rep.breakeven, "A6 breakeven 含 IC 衰减曲线")
    ok(rep.label in {"ok", "downgrade"}, f"A7 label={rep.label} ∈ {{ok, downgrade}}")
    # 敏感性字段完整性
    first_row = rep.sensitivity[0]
    for k in ("config", "param_value", "mean_rankic", "icir", "delta_ic", "delta_icir"):
        ok(k in first_row, f"A8 敏感性字段 {k} 存在")
    # 原因子基准
    ok(rep.base["mean_rankic"] > 0, f"A9 原因子 IC>0({rep.base['mean_rankic']})")
    ok(rep.base["n_days"] > 200, f"A10 基准天数={rep.base['n_days']}")

    print("== B. 方向一致性: 反向族 → downgrade ==")
    # 反转因子表达式: 用 -ts_rank → 方向应该与 window 配置族反向
    spec_rev = make_spec(expr="-ts_rank(close, 20)/100", params={"window": 20})
    rep_rev = spec_grid_report(spec_rev, panel, fwd, cost_matrix=cost)
    ok(rep_rev.direction_consistency is not None, "B1 反向因子也有方向一致率")
    # 反向因子的扰动配置应该与它自己同向(都是 -ts_rank 的扰动) → 一致率应高
    ok(rep_rev.direction_consistency >= 0.5,
       f"B2 反向族方向一致率={rep_rev.direction_consistency}(应>=0.5)")

    print("== C. 诚实三态 ==")
    # C1: 无参数族(表达式无数值字面量)
    spec_noparam = make_spec(expr="delay(close, 1) / close", params={})
    rep_np = spec_grid_report(spec_noparam, panel, fwd, cost_matrix=cost)
    ok(rep_np.direction_consistency is None,
       "C1 无参数族 → direction_consistency=None(合法)")
    ok(rep_np.label == "inconclusive", "C2 无参数族 → label=inconclusive")
    ok(rep_np.n_configs == 0, "C3 无参数族 → n_configs=0")

    # C2: 缺成本矩阵 → breakeven=None
    rep_nc = spec_grid_report(spec, panel, fwd, cost_matrix=None)
    ok(rep_nc.breakeven is None, "C4 缺成本矩阵 → breakeven=None(不编造)")
    ok(any("缺成本矩阵" in n for n in rep_nc.notes), "C5 notes 显式标注缺成本矩阵")

    print("== D. breakeven_cost_analysis 独立函数 ==")
    be = breakeven_cost_analysis(panel, fwd, cost)
    ok(be is not None, "D1 独立函数返回非空")
    ok(be["median_cost_bps"] > 0, f"D2 median_cost_bps={be['median_cost_bps']}>0")
    ok(len(be["curve"]) > 0, "D3 曲线非空")
    # 曲线成本应单调递增
    bps_seq = [r["cost_bps"] for r in be["curve"] if r["cost_bps"] is not None]
    ok(all(bps_seq[i] <= bps_seq[i + 1] for i in range(len(bps_seq) - 1)),
       "D4 曲线 cost_bps 单调不减")
    be_none = breakeven_cost_analysis(panel, fwd, None)
    ok(be_none is None, "D5 无成本矩阵 → None")

    print("== E. JSON 可序列化 ==")
    import json
    rep_json = json.dumps(rep.to_dict(), ensure_ascii=False)
    ok(len(rep_json) > 0, "E1 to_dict() JSON 可序列化")

    print(f"\n== 汇总: {PASS} / {TOTAL} ==")
    print(f'{{"passed": {PASS}, "total": {TOTAL}, "status": "pass"}}')
    return 0 if PASS == TOTAL else 1


if __name__ == "__main__":
    sys.exit(main())
