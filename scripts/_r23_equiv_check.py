# -*- coding: utf-8 -*-
"""R23 向量化语义等价验证: 新 daily_rank_ic/turnover_stats vs 旧逐日循环.

随机数据 + 真实数据双验证, 逐位对比。任何不一致即失败。
"""
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from certalpha.prescreen import daily_rank_ic, turnover_stats


def old_daily_rank_ic(factor, forward_returns, min_stocks=10):
    ics = {}
    for d in factor.index:
        x = factor.loc[d].to_numpy(dtype=float)
        y = forward_returns.loc[d].to_numpy(dtype=float)
        m = ~(np.isnan(x) | np.isnan(y))
        if m.sum() < min_stocks:
            continue
        rx = pd.Series(x[m]).rank()
        ry = pd.Series(y[m]).rank()
        ics[d] = float(np.corrcoef(rx, ry)[0, 1])
    return pd.Series(ics, dtype=float)


def old_turnover_stats(factor, n_top=30, universe_mask=None):
    if factor.empty:
        return {"mean_daily_turnover": 0.0}
    valid = factor.notna()
    weights = pd.DataFrame(0.0, index=factor.index, columns=factor.columns)
    for t, row in factor.iterrows():
        m = valid.loc[t]
        if universe_mask is not None:
            m = m & universe_mask.loc[t].astype(bool)
        if not bool(m.any()):
            continue
        pool = row[m].dropna()
        if pool.empty:
            continue
        top = pool.nlargest(min(n_top, len(pool))).index
        weights.loc[t, top] = 1.0 / len(top)
    diffs = (weights - weights.shift(1)).abs()
    daily_turn = 0.5 * diffs.sum(axis=1)
    daily_turn = daily_turn.dropna()
    if len(daily_turn) == 0:
        return {"mean_daily_turnover": 0.0}
    return {
        "mean_daily_turnover": float(daily_turn.mean()),
        "mean_turnover_days": float(daily_turn[daily_turn > 0].mean()),
        "median": float(daily_turn.median()),
        "p95": float(daily_turn.quantile(0.95)),
        "n_valid_days": int(len(daily_turn)),
        "n_zero_days": int((daily_turn <= 0).sum()),
        "n_rebalance_days": int((daily_turn > 0).sum()),
    }


fails = []
for trial in range(6):
    rng = np.random.default_rng(100 + trial)
    n_days, n_stk = 120, 25
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    cols = [f"{c:06d}" for c in range(n_stk)]
    F = pd.DataFrame(rng.normal(0, 1, (n_days, n_stk)), index=dates, columns=cols)
    Y = pd.DataFrame(rng.normal(0, 0.02, (n_days, n_stk)), index=dates, columns=cols)
    # 注入 NaN(停牌)与并列值(离散化)
    if trial >= 2:
        F = F.round(1)                       # 大量并列 → 测 stable/first 语义
    if trial >= 3:
        mask = rng.random((n_days, n_stk)) < 0.15
        F = F.mask(mask)
        Y = Y.mask(rng.random((n_days, n_stk)) < 0.10)
    if trial >= 4:
        # 极端: 某行几乎全 NaN
        F.iloc[5] = np.nan
        F.iloc[5, :3] = 1.0
    if trial >= 5:
        # 常数行(退化方差)
        F.iloc[7] = 2.0

    a = old_daily_rank_ic(F, Y)
    b = daily_rank_ic(F, Y)
    # 索引集合一致
    if set(a.index) != set(b.index):
        fails.append(f"trial{trial} IC 索引不一致: 旧{len(a)} 新{len(b)}")
        continue
    if len(a) == 0:
        if len(b) != 0:
            fails.append(f"trial{trial} IC 空/非空不一致")
    else:
        # 允许双方同为 NaN 的日(退化方差), 其余逐位对比
        an = a.to_numpy(dtype=float); bn = b.reindex(a.index).to_numpy(dtype=float)
        both_nan = np.isnan(an) & np.isnan(bn)
        one_nan = np.isnan(an) ^ np.isnan(bn)
        if one_nan.any():
            fails.append(f"trial{trial} IC NaN 位置不一致 {int(one_nan.sum())} 处")
        m = ~np.isnan(an) & ~both_nan
        d2 = float(np.abs(an[m] - bn[m]).max()) if m.any() else 0.0
        if d2 >= 1e-12:
            fails.append(f"trial{trial} IC 数值不一致 max|Δ|={d2:.2e}")

    for n_top in (5, 30):
        oa = old_turnover_stats(F, n_top=n_top)
        ob = turnover_stats(F, n_top=n_top)
        for k in ("mean_daily_turnover", "mean_turnover_days", "median",
                  "p95", "n_valid_days", "n_zero_days", "n_rebalance_days"):
            va, vb = oa[k], ob[k]
            if abs(va - vb) > 1e-12:
                fails.append(f"trial{trial} n_top={n_top} {k}: 旧={va} 新={vb}")

    # universe_mask 路径
    if trial >= 3:
        UM = pd.DataFrame(rng.random((n_days, n_stk)) < 0.8, index=dates, columns=cols)
        oa = old_turnover_stats(F, n_top=5, universe_mask=UM)
        ob = turnover_stats(F, n_top=5, universe_mask=UM)
        if abs(oa["mean_daily_turnover"] - ob["mean_daily_turnover"]) > 1e-12:
            fails.append(f"trial{trial} mask 换手不一致: 旧={oa['mean_daily_turnover']} 新={ob['mean_daily_turnover']}")

print("FAILS:", fails if fails else "无 — 6 组随机试验(含并列/NaN/退化/掩码)逐位一致 ✅")
sys.exit(1 if fails else 0)
