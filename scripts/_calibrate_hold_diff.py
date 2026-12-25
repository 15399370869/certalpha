# 口径对齐实验: 用真实缓存面板跑 E4 因子, 复现本地报告的 5日调仓净值 vs 每日调仓净值,
# 定量归因 "聚宽/BigQuant 收益率 与 本地报告差很多"
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"D:\Quantity Finance\ai挖掘因子\certalpha")
from certalpha._paths import CACHE_DIR
from certalpha.panel_loader import build_panel
from certalpha.orchestrator import compile_expression
from certalpha.spec import FactorSpec, LabelSpec

bundle = build_panel(CACHE_DIR)
panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
# E4 表达式
spec = FactorSpec(factor_id="e4", hypothesis="h", economic_rationale="m",
                  expression="rank(-ts_mean((high-close)/(high-low+0.01),10) - ts_mean(corr(volume,close,10),10) - ts_std(close/ts_mean(close,20)-1,20))",
                  label=LabelSpec(horizon=5))
factor = compile_expression(spec, panel)(panel)
if isinstance(factor.columns, pd.MultiIndex):
    factor = factor.droplevel(0, axis=1)

close = panel["close"]
open_ = panel["open"] if "open" in panel.columns.get_level_values(0) else None
print("panel:", panel.shape, "| factor:", factor.shape,
      "| range:", factor.index[0].date(), "~", factor.index[-1].date())


def run_nav(hold: int, top_n: int, cost: float = 0.00155,
            bench: bool = False):
    """复刻本地 _chart_series 的组合逻辑, hold=5(本地报告口径) vs 1(平台日频口径)。"""
    dates = factor.index
    nav, prev_pick, rets = 1.0, set(), []
    fwd = close.shift(-hold) / close - 1.0      # 近似: 收盘到收盘
    for t in dates[::hold][:-1]:
        i = dates.get_loc(t)
        if i + hold + 1 >= len(dates):
            break
        f = factor.iloc[i]
        r = fwd.iloc[i]
        ok = f.notna() & r.notna()
        if ok.sum() < top_n + 10:
            continue
        pick = set(f[ok].nlargest(top_n).index)
        ret = float(r[list(pick)].mean())
        to = 1 - len(pick & prev_pick) / top_n if prev_pick else 1.0
        nav *= (1 + ret - cost * to)
        rets.append(ret - cost * to)
        prev_pick = pick
    s = pd.Series(rets)
    yrs = (dates[-1] - dates[0]).days / 365.25
    ann = (nav ** (1 / yrs) - 1)
    ppy = len(s) / yrs
    sharpe = s.mean() / s.std(ddof=1) * np.sqrt(ppy)
    nav_s = pd.Series([1.0] + [np.nan] * 0 + [1.0])
    # max_dd 用 nav 序列
    navs = [1.0]
    prev = set()
    nav = 1.0
    for t in dates[::hold][:-1]:
        i = dates.get_loc(t)
        if i + hold + 1 >= len(dates):
            break
        f = factor.iloc[i]
        r = fwd.iloc[i]
        ok = f.notna() & r.notna()
        if ok.sum() < top_n + 10:
            continue
        pick = set(f[ok].nlargest(top_n).index)
        ret = float(r[list(pick)].mean())
        to = 1 - len(pick & prev) / top_n if prev else 1.0
        nav *= (1 + ret - cost * to)
        navs.append(nav)
        prev = pick
    navs = pd.Series(navs)
    mdd = (navs / navs.cummax() - 1).min()
    return {"ann": round(ann, 4), "sharpe": round(sharpe, 3), "mdd": round(mdd, 4),
            "n_periods": len(s), "total": round(nav - 1, 4)}


print("\nE4 因子, 真实缓存面板, 同一 Top-30/成本 0.155%:")
for hold, label in [(5, "5日非重叠调仓(本地报告口径)"),
                    (1, "每日调仓(平台日频口径)")]:
    r = run_nav(hold, 30)
    print(f"  hold={hold} {label}: 总收益={r['total']:+.1%} 年化={r['ann']:+.1%} "
          f"Sharpe={r['sharpe']:.2f} MDD={r['mdd']:.1%} 期数={r['n_periods']}")
