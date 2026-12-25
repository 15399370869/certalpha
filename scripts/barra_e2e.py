# -*- coding: utf-8 -*-
"""端到端实测: 真实面板上跑 Barra 中后段全链.

用 R24 官方过闸 4 因子 + 池A 因子做暴露, zz1000 面板, 行业映射, 输出:
因子收益序列 → 预期收益 → 协方差 → 残差风险 → QP 组合 → 回测。
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np
import pandas as pd

from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.value_loader import attach_value_panels
from certalpha.fund_loader import load_estimate_panels, load_finance_panels
from certalpha.orchestrator import compile_expression, FactorSpec
from certalpha.barra import (factor_return_series, expected_factor_return,
                             factor_covariance, residual_risk,
                             optimize_portfolio, backtest_weights)
from certalpha.ht_methods import historical_ic_weight, classify_return_vs_risk

from pathlib import Path as _P
_FUND = _P("../data/fund_cache")
t0 = time.time()
bundle = build_panel(Path("../data/akshare_cache/zz1000"))
attach_value_panels(bundle, _FUND / "value")
est = load_estimate_panels(_FUND / "estimate",
                           bundle.panel.index, bundle.codes)
fin = load_finance_panels(_FUND / "finance",
                          bundle.panel.index, bundle.codes)
from certalpha.value_loader import attach_panels
attach_panels(bundle, {**est, **fin})
panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
close = bundle.close.loc[:, bundle.codes]
open_ = bundle.open_.loc[:, bundle.codes]
fwd5 = build_fwd_returns(close, 5, open_, timing="next_open")
print(f"面板 {close.shape} | {time.time()-t0:.0f}s", flush=True)

# 行业映射
ind_map = pd.read_csv(_FUND / "industry" / "industry_map.csv", dtype={"code": str})
ind_map["code"] = ind_map["code"].str.zfill(6)
code2ind = dict(zip(ind_map["code"], ind_map["industry"]))
print(f"行业映射 {len(code2ind)} 票, 覆盖 {sum(c in code2ind for c in bundle.codes)}/{len(bundle.codes)}", flush=True)

# 暴露: R24 官方过闸 4 因子 (combine_r24.log 实测表达式)
EXPRS = [
    "ts_mean(rank(-corr(volume,close,20)) + rank(-total_mv),5)",
    "ts_mean(rank(-corr(volume,close,20)) + rank(-total_mv),20)",
    "rank(-ts_std(close/delay(close,1)-1,20)) + rank(-total_mv)",
    "ts_mean(rank(-ts_delta(close,5)/ts_std(close,5)) + rank(-total_mv),5)",
]
facs = {}
for e in EXPRS:
    fn = compile_expression(FactorSpec(factor_id=e, hypothesis="ht", economic_rationale="ht",
                                       expression=e), panel)
    facs[e] = fn(panel)
X = pd.DataFrame({f"f{i}": v.stack() for i, v in enumerate(facs.values())})
X = X.groupby(level=0).apply(lambda g: (g - g.mean()) / g.std())  # 截面标准化
print(f"暴露堆叠 {X.shape} | {time.time()-t0:.0f}s", flush=True)

# 逐期回归 (5日非重叠: 每5天取一个截面)
dates = sorted(close.index)[::5]
exp_by, ret_by, size_by, ind_by = {}, {}, {}, {}
float_mv = bundle.panel["float_mv"] if ("float_mv" in bundle.panel.columns.get_level_values(0)) else None
for d in dates:
    try:
        xd = X.loc[d].unstack()
    except KeyError:
        continue
    if d not in fwd5.index or xd.isna().all().any():
        continue
    xd = xd.dropna()
    if len(xd) < 60:
        continue
    exp_by[d] = xd
    ret_by[d] = fwd5.loc[d].reindex(xd.index)
    if float_mv is not None:
        size_by[d] = float_mv.loc[d].reindex(xd.index)
    dummies = pd.DataFrame(0.0, index=xd.index, columns=sorted(set(code2ind.get(c, "NA") for c in xd.index)))
    for c in xd.index:
        g = code2ind.get(c, "NA")
        dummies.loc[c, g] = 1.0
    ind_by[d] = dummies
print(f"有效截面 {len(exp_by)} 个 | {time.time()-t0:.0f}s", flush=True)

F, T, U = factor_return_series(exp_by, ret_by, size_by_date=size_by or None,
                               industry_by_date=ind_by)
print("因子收益 F:", F.shape, "| 均值:", F.mean().round(5).to_dict(), flush=True)
cls = classify_return_vs_risk(T)
print("收益/风险类二分:\n", cls, flush=True)

mu = expected_factor_return(F.iloc[:-1], prior_sign=pd.Series({"f0": 1, "f1": 1, "f2": 1, "f3": 1}),
                            method="ewma")
print("预期因子收益(ewma):", mu.round(5).to_dict(), flush=True)
C = factor_covariance(F)
S, v = residual_risk(U)
print("因子协方差对角:", np.diag(C.values).round(7).tolist(), "| S:", round(S["level"], 6), flush=True)

# IC 矩阵 (因子暴露 vs 下期收益的截面 Spearman) → sV^-1b
from scipy.stats import spearmanr
ic_rows = {}
for d in exp_by:
    xd = exp_by[d]
    yd = ret_by[d]
    ok = yd.notna()
    row = []
    for c in xd.columns:
        m = ok & xd[c].notna()
        row.append(spearmanr(xd.loc[m, c], yd[m]).statistic if m.sum() > 30 else np.nan)
    ic_rows[d] = row
ic_mat = pd.DataFrame(ic_rows, index=list(exp_by[list(exp_by)[0]].columns)).T
w_sv = historical_ic_weight(ic_mat)
print("sV^-1b 权重:", w_sv.round(3).to_dict(), "| IC均值:", ic_mat.mean().round(4).to_dict(), flush=True)

# 最后一期: 股票预期收益 → QP → 回测链
d_last = list(exp_by)[-1]
xd = exp_by[d_last]
f_hat = expected_factor_return(F, prior_sign=None, method="ewma")
mu_stock = xd @ f_hat
cov_stock = pd.Series(S["level"] * (1 + v.reindex(xd.index).fillna(0.0)), index=xd.index)
h = optimize_portfolio(mu_stock, cov_stock, industry=pd.Series(
    [code2ind.get(c, "NA") for c in xd.index], index=xd.index),
    factor_exposure=xd, factor_limit=0.3, max_active=0.02)
w_port = (h + 1.0 / len(xd))
print(f"组合: n={len(w_port)} 多头占比={(w_port>0).mean():.2f} "
      f"主动和={h.sum():.2e} 前5权重={w_port.nlargest(5).round(4).to_dict()}", flush=True)
bt = backtest_weights({d_last: w_port}, fwd5, cost_bps=18.8)
print("回测样例:", bt.round(5).to_dict() if len(bt) else "N/A", flush=True)
print(f"端到端完成 | {time.time()-t0:.0f}s", flush=True)
