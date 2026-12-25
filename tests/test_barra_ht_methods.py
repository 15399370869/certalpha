# -*- coding: utf-8 -*-
"""barra.py + ht_methods.py 专项测试 (合成数据, 因果性+数学正确性)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.barra import (cross_section_regression, bp_test_residual,
                             factor_return_series, expected_factor_return,
                             factor_covariance, residual_risk,
                             optimize_portfolio, backtest_weights)
from certalpha.ht_methods import historical_ic_weight, classify_return_vs_risk

PASS = 0
FAIL = []


def check(name, cond):
    global PASS
    if cond:
        PASS += 1
    else:
        FAIL.append(name)


def _synthetic(n_dates=40, n_codes=80, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    codes = [f"{i:06d}" for i in range(n_codes)]
    f1 = pd.DataFrame(rng.normal(0, 1, (n_dates, n_codes)), index=dates, columns=codes)
    f2 = pd.DataFrame(rng.normal(0, 1, (n_dates, n_codes)), index=dates, columns=codes)
    r = 0.05 * f1 + 0.02 * f2 + rng.normal(0, 0.02, (n_dates, n_codes))
    r = pd.DataFrame(r, index=dates, columns=codes)
    return f1, f2, r, dates, codes


# ---- 1. 截面回归: 恢复已知载荷 ----
f1, f2, r, dates, codes = _synthetic()
E = pd.concat([f1.iloc[0].rename("f1"), f2.iloc[0].rename("f2")], axis=1)
res = cross_section_regression(E, r.iloc[0])
check("回归恢复f1载荷≈0.05", abs(res["f"]["f1"] - 0.05) < 0.02)
check("回归恢复f2载荷≈0.02", abs(res["f"]["f2"] - 0.02) < 0.02)
check("f1 的 t 显著", abs(res["t"]["f1"]) > 2)
check("r2 合理", 0.3 < res["r2"] < 1.0)

# ---- 2. 行业哑变量模式(过原点) ----
ind = pd.DataFrame(0.0, index=E.index, columns=["A", "B"])
half = len(E) // 2
ind.iloc[:half, 0] = 1.0
ind.iloc[half:, 1] = 1.0
res2 = cross_section_regression(E, r.iloc[0], dummies=ind)
check("哑变量模式仍恢复载荷", abs(res2["f"]["f1"] - 0.05) < 0.025)

# ---- 3. BP 检验: 异方差可检出 ----
het = r.iloc[0].values * np.linspace(0.2, 3.0, len(codes))
size = pd.Series(np.linspace(1e9, 1e11, len(codes)), index=E.index)
p_het = bp_test_residual(pd.Series(het, index=E.index), size)
p_hom = bp_test_residual(pd.Series(np.random.default_rng(1).normal(0, 1, len(codes)),
                                   index=E.index), size)
check("异方差 p 值更小", p_het < p_hom)

# ---- 4. 因子收益时序 + 因果性 ----
exp_by = {d: pd.concat([f1.loc[d].rename("f1"), f2.loc[d].rename("f2")], axis=1) for d in dates}
ret_by = {d: r.loc[d] for d in dates}
F, T, U = factor_return_series(exp_by, ret_by)
check("F 形状", F.shape == (len(dates), 2))
check("F 均值≈载荷", abs(F["f1"].mean() - 0.05) < 0.015)
check("U 残差方差小", U.std().mean() < 0.025)
# 因果性: 用前 20 期算的 F 与全量的前 20 期一致(无未来信息)
F2, _, _ = factor_return_series({d: exp_by[d] for d in dates[:20]},
                                {d: ret_by[d] for d in dates[:20]})
check("无未来信息(截断重算一致)", np.allclose(F2["f1"].values, F["f1"].values[:20]))

# ---- 5. 预期收益: 方向置0纪律 ----
prior = pd.Series({"f1": 1.0, "f2": -1.0})  # f2 先验与真实方向相反
mu = expected_factor_return(F, prior_sign=prior, method="ewma")
check("f1 预期>0", mu["f1"] > 0)
check("f2 方向冲突置0", mu["f2"] == 0.0)
mu_mean = expected_factor_return(F, prior_sign=None, method="mean", window=20)
check("mean 法≈F 尾均值", abs(mu_mean["f1"] - F["f1"].tail(20).mean()) < 1e-9)
mu_hp = expected_factor_return(F, prior_sign=None, method="hp")
check("hp 法有限", np.isfinite(mu_hp["f1"]))

# ---- 6. 协方差矩阵: 对称正定 ----
C = factor_covariance(F, window=30)
check("协方差对称", np.allclose(C.values, C.values.T))
check("协方差对角>0", (np.diag(C.values) > 0).all())

# ---- 7. 残差风险分解 ----
S, v = residual_risk(U, window=30)
check("S 水平>0", S["level"] > 0)
check("v 有界", v.between(-0.9, 3.0).all())

# ---- 8. QP 优化: 约束满足 ----
mu_stock = pd.Series(np.linspace(-0.01, 0.01, len(codes)), index=codes)
cov_stock = pd.Series(0.0004, index=codes)
ind_map = pd.Series(["A"] * half + ["B"] * (len(codes) - half), index=codes)
h = optimize_portfolio(mu_stock, cov_stock, industry=ind_map,
                       factor_exposure=E, factor_limit=0.3, max_active=0.02)
check("主动权重和≈0", abs(h.sum()) < 1e-6)
check("个股主动上限", (h.abs() <= 0.02 + 1e-6).all())
check("多头约束 w>=0", (h + 1.0 / len(codes) >= -1e-9).all())
check("行业中性(|和|<0.006)", abs(h[ind_map == "A"].sum()) < 0.006)
check("因子暴露受限", abs(h.values @ E["f1"].values) <= 0.3 + 1e-6)

# ---- 9. 权重回测 ----
w_by = {d: pd.Series(np.linspace(0, 2.0 / len(codes), len(codes)), index=codes) for d in dates[:5]}
w_by = {d: w / w.sum() for d, w in w_by.items()}
bt = backtest_weights(w_by, r)
check("回测行数", len(bt) == 5)
check("换手非负", (bt["turnover"] >= 0).all())

# ---- 10. sV^-1b 合成器 ----
rng = np.random.default_rng(3)
ic = pd.DataFrame({"fA": 0.03 + rng.normal(0, 0.01, 24),
                   "fB": 0.01 + rng.normal(0, 0.01, 24),
                   "fC": rng.normal(0, 0.01, 24)}).T  # index=因子, columns=期
w = historical_ic_weight(ic)
check("权重和=1", abs(w.sum() - 1.0) < 1e-9)
check("强因子权重为正且最大", w["fA"] > 0 and w["fA"] == w.max())
w_short = historical_ic_weight(ic.iloc[:, :3])  # 期数不足→显式等权
check("历史不足→显式等权", abs(w_short["fA"] - 1 / 3) < 1e-9)

# ---- 11. 收益/风险类二分 ----
t_s = pd.DataFrame({"alpha_f": rng.normal(3.0, 1.0, 40),      # 方向一致显著
                    "risk_f": rng.normal(0.0, 3.0, 40),       # 幅度大方向乱
                    "noise_f": rng.normal(0.0, 0.3, 40)})     # 都不显著
cls = classify_return_vs_risk(t_s)
check("收益类识别", cls.loc["alpha_f", "class"] == "return")
check("风险类识别", cls.loc["risk_f", "class"] == "risk")
check("噪声识别", cls.loc["noise_f", "class"] == "noise")

print(f"barra/ht_methods: {PASS} passed, {len(FAIL)} failed")
import json as _json
print(_json.dumps({"passed": PASS, "total": PASS + len(FAIL)}))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
