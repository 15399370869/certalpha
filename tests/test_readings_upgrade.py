# 读数升级 #1-#9 统一验证
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
results = []

def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)

rng = np.random.default_rng(11)
dates = pd.date_range("2020-01-01", periods=500, freq="B")
codes = [f"S{i}" for i in range(30)]
close = pd.DataFrame(100 + rng.normal(0, 1, (500, 30)).cumsum(axis=0),
                     index=dates, columns=codes)
fwd = close.shift(-5) / close - 1.0
f1 = -close.pct_change(5)

# ---- #4 monotonicity_permutation_pvalue ----
from certalpha.prescreen import (monotonicity_permutation_pvalue,
                                 cross_sectional_autocorr_curve)
p_strong = monotonicity_permutation_pvalue([0.1, 0.08, 0.05, 0.03, 0.01])
p_none = monotonicity_permutation_pvalue([0.05, 0.01, 0.09, 0.02, 0.07])
p_insuff = monotonicity_permutation_pvalue([0.1, None, 0.05])
check("#4 严格单调 p 值小(显著)", p_strong is not None and p_strong <= 0.05)
check("#4 无序组均值 p 值大", p_none is not None and p_none >= 0.2)
check("#4 组均值含 None 返回 None", p_insuff is None)

# ---- #5 信号半衰期 ----
# 构造一个粘滞因子(缓慢演变): 半衰期应可估出
slow = close.rolling(20).mean().rank(axis=1)   # 平滑信号, 高自相关
curve = cross_sectional_autocorr_curve(slow, lags=(1, 2, 3, 5, 10))
check("#5 自相关曲线覆盖 5 个 lag", len(curve["autocorr_lags"]) == 5)
check("#5 平滑信号 lag1 高", curve["autocorr_lags"][1] > 0.9)
check("#5 平滑信号半衰期可估且 > lag5", curve["signal_halflife_days"] is not None
      and curve["signal_halflife_days"] >= 5)
noise = pd.DataFrame(rng.normal(0, 1, (500, 30)), index=dates, columns=codes)
curve_n = cross_sectional_autocorr_curve(noise)
check("#5 噪声因子 lag1 低或半衰期 None",
      curve_n["autocorr_lags"].get(1, 1) < 0.5 or curve_n["signal_halflife_days"] is None)

# ---- #9 ic_decay_after_cost ----
from certalpha.cost import ic_decay_after_cost, build_size_dependent_cost
cost_m = build_size_dependent_cost(close) if "build_size_dependent_cost" in dir() else None
if cost_m is None:
    # 兜底: 用固定成本矩阵
    cost_m = pd.DataFrame(0.0015, index=close.index, columns=close.columns)
dec = ic_decay_after_cost(f1, fwd, cost_m, horizons=(1, 5, 10, 20))
check("#9 gross/net/ic_decay 读数存在", all(k in dec for k in ("gross_ic", "net_ic", "ic_decay")))
check("#9 ic_decay >= 0(成本侵蚀非负)", dec["ic_decay"] >= 0)
check("#9 per_horizon 4 行", len(dec["per_horizon"]) == 4)
check("#9 盈亏平衡持有期为正整数", dec["breakeven_holding_days"] is None
      or dec["breakeven_holding_days"] >= 1)
check("#9 每行含 net_to_gross_ratio", all("net_to_gross_ratio" in r for r in dec["per_horizon"]))

# ---- #6 param_curve_shape ----
from certalpha.spec_grid_report import _param_curve_shape
mono_rows = [{"param_value": "5", "mean_rankic": 0.02}, {"param_value": "10", "mean_rankic": 0.015},
             {"param_value": "15", "mean_rankic": 0.010}, {"param_value": "20", "mean_rankic": 0.005}]
peak_rows = [{"param_value": "5", "mean_rankic": 0.01}, {"param_value": "10", "mean_rankic": 0.03},
             {"param_value": "15", "mean_rankic": 0.012}, {"param_value": "20", "mean_rankic": 0.008}]
noisy_rows = [{"param_value": "5", "mean_rankic": 0.02}, {"param_value": "10", "mean_rankic": 0.005},
              {"param_value": "15", "mean_rankic": 0.018}, {"param_value": "20", "mean_rankic": 0.004}]
check("#6 单调衰减形态", _param_curve_shape(mono_rows)["shape"] == "monotonic_decay")
check("#6 单峰形态", _param_curve_shape(peak_rows)["shape"] == "peak")
check("#6 噪声形态", _param_curve_shape(noisy_rows)["shape"] == "noisy")
check("#6 配置<3 返回 None", _param_curve_shape(mono_rows[:2])["shape"] is None)

# ---- #1 premium(复验 deterministic_combinations 集成) ----
from certalpha.combination import deterministic_combinations
E1, E2 = "rev5", "mom60"
panels = {E1: f1, E2: close.pct_change(60)}
pool = [
    {"expression": E1, "mean_rankic": 0.02, "icir": 0.30,
     "spread_t": 1.0, "coverage": 0.9, "rationale": "reversal"},
    {"expression": E2, "mean_rankic": 0.015, "icir": 0.25,
     "spread_t": 0.8, "coverage": 0.9, "rationale": "momentum"},
]
res = deterministic_combinations(pool, panels, fwd, label_horizon_days=5)
for k in ("ic_weighted", "directional_weighted"):
    r = res.get(k, {})
    check(f"#1 {k} 含 premium/wf 读数",
          r.get("walkforward_mean_rankic") is not None
          and r.get("in_sample_premium") is not None)

n_ok = sum(1 for _, ok in results if ok)
print("\n== 汇总: %d / %d ==" % (n_ok, len(results)))
print('{"passed": %d, "total": %d, "status": "%s"}' % (
    n_ok, len(results), "pass" if n_ok == len(results) else "fail"))
sys.exit(0 if n_ok == len(results) else 1)
