"""E-07: 换手约束真实生效 — max_turnover 配置后必须参与 pass-fail.

V1 换手计算: Top-N 等权组合单边换手 = 0.5*Σ|w_t-w_{t-1}|
V2 真实拒绝: 频繁换手的因子(每期换一批)超阈值 → prescreen fail
V3 高粘性因子: 排名几乎不变 → 换手≈0 → 通过
V4 不查开关: max_turnover=None → 不参与判定(换手仍落档为0)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from certalpha.prescreen import (prescreen, PrescreenThresholds,
                                 PrescreenResult, turnover_of, turnover_stats)

results = []
def check(name, ok):
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name)

rng = np.random.default_rng(11)
n_days, n_stk = 200, 40
dates = pd.bdate_range("2023-01-02", periods=n_days)
cols = [f"{c:06d}" for c in range(1, n_stk + 1)]
fwd = pd.DataFrame(rng.normal(0, 0.01, (n_days, n_stk)), index=dates, columns=cols)

# ---- V1 换手计算: 高频翻转因子(每日完全换一批)→ 单边换手≈1.0 ----
# 构造: 因子值每 10 日整批翻转(第 t 日 Top10 是 A, 第 t+1 日变成 B)
factor_flip = pd.DataFrame(0.0, index=dates, columns=cols)
group_a = cols[:10]
group_b = cols[10:20]
for i, d in enumerate(dates):
    if (i // 10) % 2 == 0:
        factor_flip.loc[d, group_a] = 10.0
    else:
        factor_flip.loc[d, group_b] = 10.0
to_flip = turnover_of(factor_flip, n_top=10)
# P1-3 口径: 分母=完整有效交易日(含零换手日) → 每10日换一批 = 1.0/10 ≈ 0.1
check(f"V1a 整批换仓 Top10 → 日均换手≈0.1(零换手日计入分母, 实际={to_flip:.3f})",
      0.05 <= to_flip <= 0.15)

# ---- V1b 换手统计明细(调仓日平均=1.0, 零换手日数>0) ----
detail = turnover_stats(factor_flip, n_top=10)
check(f"V1b 调仓日平均换手≈1.0(实际={detail['mean_turnover_days']:.3f}) "
      f"且零换手日计入({detail['n_zero_days']}天)",
      abs(detail["mean_turnover_days"] - 1.0) < 0.05 and detail["n_zero_days"] > 0)

# ---- V2 真实拒绝: 每日整批翻转因子(日均换手≈1.0)超 max_turnover=0.5 → fail ----
factor_flip_daily = pd.DataFrame(0.0, index=dates, columns=cols)
for i, d in enumerate(dates):
    grp = [group_a, group_b][i % 2]          # 每日轮换两批
    factor_flip_daily.loc[d, grp] = 10.0
r_flip = prescreen(lambda p: factor_flip_daily, pd.concat({"close": factor_flip_daily}, axis=1),
                   fwd, thresholds=PrescreenThresholds(
                       min_abs_rankic=0.0, min_icir=-1.0, min_coverage=0.0,
                       max_turnover=0.5, turnover_n_top=10))
check("V2a 换手≈1.0 > 0.5 → fail(failures 含 turnover)",
      r_flip.passed is False and any("换手" in f for f in r_flip.failures)
      and r_flip.turnover > 0.5)

# ---- V3 高粘性因子: 排名几乎不变 → 换手≈0 → 通过 ----
factor_sticky = pd.DataFrame(0.0, index=dates, columns=cols)
sticky_order = cols  # 排名永远按列序, 不变
for d in dates:
    factor_sticky.loc[d] = np.arange(n_stk)  # 每期相同的单调排名
r_sticky = prescreen(lambda p: factor_sticky, pd.concat({"close": factor_sticky}, axis=1),
                     fwd, thresholds=PrescreenThresholds(
                         min_abs_rankic=0.0, min_icir=-1.0, min_coverage=0.0,
                         max_turnover=0.5, turnover_n_top=10))
check(f"V3a 粘性因子换手≈0(实际={r_sticky.turnover:.4f}) → 通过",
      r_sticky.turnover < 0.05 and r_sticky.passed is True)

# ---- V4 不查开关: max_turnover=None → 不因换手拒绝 ----
r_none = prescreen(lambda p: factor_flip, pd.concat({"close": factor_flip}, axis=1),
                   fwd, thresholds=PrescreenThresholds(
                       min_abs_rankic=0.0, min_icir=0.0, min_coverage=0.0,
                       max_turnover=None))
check("V4a max_turnover=None 不参与判定(failures 不含换手)",
      not any("换手" in f for f in r_none.failures))

# ---- V5 全 NaN 因子: 换手 0 不误杀 ----
factor_nan = pd.DataFrame(np.nan, index=dates, columns=cols)
to_nan = turnover_of(factor_nan, n_top=10)
check("V5a 全 NaN 因子换手=0(不误判)", to_nan == 0.0)

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
