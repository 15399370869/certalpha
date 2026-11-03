# -*- coding: utf-8 -*-
"""pricing_power.py 专项测试 (合成数据, 数学正确性)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.pricing_power import (grs_test, wild_bootstrap_grs, alpha_profile,
                                     oos_split_test, subsample_test,
                                     param_sensitivity, lasso_select)

PASS, FAIL = 0, []


def check(name, cond):
    global PASS
    if cond:
        PASS += 1
    else:
        FAIL.append(name)


rng = np.random.default_rng(11)
T, N = 120, 20

# ---- 1. GRS: 无 alpha 数据不拒绝; 有共同 alpha 拒绝 ----
A0 = pd.DataFrame(rng.normal(0, 0.001, (T, N)),
                  index=pd.bdate_range("2024-01-01", periods=T))
r0 = grs_test(A0)
check("GRS 无alpha不拒绝", r0["p"] > 0.05)
A1 = A0 + 0.0008  # 全资产同向 alpha
r1 = grs_test(A1)
check("GRS 有alpha拒绝", r1["p"] < 0.05)
check("GRS F 非负", r1["F"] >= 0)

# ---- 2. Wild Bootstrap: 同向结论 + 波动聚集下仍有效 ----
w0 = wild_bootstrap_grs(A0, n_boot=199)
w1 = wild_bootstrap_grs(A1, n_boot=199)
check("Wild 无alpha p大", w0["p_wild"] > 0.05)
check("Wild 有alpha p小", w1["p_wild"] < 0.10)
# 波动聚集: 后半段方差 x5, Rademacher 重抽应保留结构 → 无alpha仍不拒绝
A2 = A0.copy()
A2.iloc[T // 2:] *= 5.0
w2 = wild_bootstrap_grs(A2, n_boot=199)
check("Wild 波动聚集无alpha不拒绝", w2["p_wild"] > 0.05)

# ---- 3. Alpha profile ----
ap = alpha_profile(A1)
check("mean_abs_alpha 反映水平", 1e-5 < ap["mean_abs_alpha"] < 1e-3)
check("集中度∈[0,1]", 0 <= ap["share_within_1bp"] <= 1)

# ---- 4. OOS 衰减 ----
perf = pd.Series(np.r_[np.full(60, 0.05), np.full(40, 0.01)],
                 index=pd.bdate_range("2023-01-01", periods=100))
split = perf.index[60]
o = oos_split_test(perf, split)
check("IS>OOS 衰减为正", o["decay_pct"] > 50)
perf_flat = pd.Series(0.02, index=perf.index)
o2 = oos_split_test(perf_flat, split)
check("无衰减≈0", abs(o2["decay_pct"]) < 1e-6)

# ---- 5. 子样本 ----
ss = subsample_test(perf, {"前段": (str(perf.index[0].date()), str(perf.index[59].date())),
                           "后段": (str(perf.index[60].date()), str(perf.index[-1].date()))})
check("子样本均值区分", ss.loc["前段", "均值"] > ss.loc["后段", "均值"])

# ---- 6. 参数敏感性 ----
ps = param_sensitivity(1.0, {"频率10d": 0.8, "池zz500": 0.3})
check("漂移计算", abs(ps.loc["频率10d", "相对基准漂移%"] - (-20.0)) < 1e-6)

# ---- 7. LASSO: 稀疏恢复 ----
n, p = 300, 10
X = pd.DataFrame(rng.normal(0, 1, (n, p)), columns=[f"x{i}" for i in range(p)])
beta_true = np.zeros(p); beta_true[2] = 0.5; beta_true[7] = -0.3
y = pd.Series(X.values @ beta_true + rng.normal(0, 0.1, n))
b = lasso_select(X, y, alpha=0.05, l1_ratio=1.0)
check("LASSO 保留真信号", abs(b["x2"]) > 0.2 and abs(b["x7"]) > 0.1)
check("LASSO 压缩噪声", (b[["x0", "x1", "x3", "x4", "x5", "x6", "x8", "x9"]].abs() < 0.05).all())
b_enet = lasso_select(X, y, alpha=0.05, l1_ratio=0.5)
check("弹性网可用", np.isfinite(b_enet.values).all())

print(f"pricing_power: {PASS} passed, {len(FAIL)} failed")
import json as _json
print(_json.dumps({"passed": PASS, "total": PASS + len(FAIL)}))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
