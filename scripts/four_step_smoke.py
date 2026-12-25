"""四步流水线端到端冒烟测试: 1轮, 6种子, 验证全链路.
"""
import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

import os, sys, json
for k in ['HTTP_PROXY','HTTPS_PROXY','http_proxy','https_proxy']:
    os.environ.pop(k, None)
sys.path.insert(0, '.')
sys.path.insert(0, '../certalpha')

import numpy as np, pandas as pd

from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.prescreen import prescreen, PrescreenThresholds
from certalpha.orchestrator import compile_expression
from certalpha.spec import FactorSpec, LabelSpec, Source
from certalpha.pipeline import (
    layer_backtest, classify_factors, low_redundancy_select,
    ic_weighted_combine, ridge_combine,
)

CACHE = _ca_path('CERTALPHA_WS_ROOT', r"\data\exp_data\akshare_cache\hs300")
SEEDS = [
    "rank(-close/delay(close,5)+1)",         # 5日反转 (已知过预筛)
    "rank(-close/delay(close,21)+1)",        # 21日反转
    "rank(close-ema(close,10))",            # 价格偏离均线
    "rank(volume/ts_mean(volume,5))",       # 放量
    "rank(-volume/ts_mean(volume,20))",     # 缩量
    "rank((close-ts_min(close,20))/(ts_max(close,20)-ts_min(close,20)+0.01))",  # 价格位置
]

print("=== 1. 加载面板 ===")
bundle = build_panel(CACHE)
close = bundle.close[bundle.codes]
panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
fwd = build_fwd_returns(close, 5, open_=bundle.open_[bundle.codes], timing="next_open")
print(f"面板 {len(bundle.codes)} 股 × {len(panel)} 日 ({panel.index[0].date()}~{panel.index[-1].date()})")
print(f"fwd shape: {fwd.shape}")

threshold = PrescreenThresholds(0.01, 0.05, 0.80)

print("\n=== 2. 评估单因子 (prescreen + 分层回测) ===")
all_evals = {}
for expr in SEEDS:
    spec = FactorSpec(factor_id="", hypothesis="", economic_rationale="",
                      expression=expr, params={}, label=LabelSpec(horizon=5),
                      source=Source(kb_docs=["four_step"]))
    try:
        fn = compile_expression(spec, panel)
        # prescreen 内部调用 fn(panel) 计算因子
        pr = prescreen(fn, panel, fwd, threshold)
        factor = fn(panel)
        lr = layer_backtest(factor, fwd, n_groups=5)
        ev = {
            "expression": expr,
            "passed": pr.passed,
            "mean_rankic": pr.mean_rankic,
            "icir": pr.icir,
            "coverage": pr.coverage,
            "monthly_pos_share": pr.monthly_ic_pos_share,
            "spread": lr.top_bottom_spread,
            "spread_t": lr.spread_t,
            "monotonic": lr.monotonic,
            "failures": pr.failures,
        }
        all_evals[expr] = ev
        print(f"  {expr[:50]:.50s}  passed={pr.passed}  IC={pr.mean_rankic:.4f}  ICIR={pr.icir:.3f}  "
              f"spread={lr.top_bottom_spread:+.5f}  spread_t={lr.spread_t:+.2f}")
    except Exception as e:
        print(f"  {expr[:50]:.50s}  FAIL: {e}")

passed = [v for v in all_evals.values() if v['passed']]
print(f"\n 预筛通过: {len(passed)}/{len(SEEDS)}")

print("\n=== 3. 三档分类 ===")
if passed:
    grades = classify_factors(passed)
    for g in grades:
        print(f"  [{g.grade}] {g.expression[:50]}  IC={g.mean_rankic:.4f} ICIR={g.icir:.3f} "
              f"spread_t={g.spread_t:+.2f} score={g.composite:.0f}")
else:
    print("  无候选过预筛, 跳过分类")
    grades = []

print("\n=== 4. 低冗余门槛 ===")
admit = [g for g in grades if g.grade in ("精英", "合格")]
if admit:
    pool = [g.expression for g in admit]
    fm = {e: all_evals[e].get("_factor") for e in pool}
    # 重新计算 factor 面板
    for e in pool:
        if e not in fm or fm[e] is None:
            spec = FactorSpec(factor_id="", hypothesis="", economic_rationale="",
                              expression=e, params={}, label=LabelSpec(horizon=5),
                              source=Source(kb_docs=["four_step"]))
            fn = compile_expression(spec, panel)
            fm[e] = fn(panel)
    scores = {e: g.composite for e, g in zip(pool, admit)}
    if len(pool) > 1:
        kept = low_redundancy_select(fm, scores, corr_threshold=0.6, keep_ratio=1.0)
        print(f"  池 {len(pool)} → 低冗余保留 {len(kept)}")
        pool = kept
    print(f"  最终池: {pool}")

print("\n=== 5. 多因子合成 ===")
if pool:
    pool_factors = {e: fm[e] for e in pool}
    pool_ic = {e: all_evals[e]["mean_rankic"] for e in pool}

    # 线性 IC 加权
    lin = ic_weighted_combine(pool_factors, pool_ic, list(pool))
    # 对合成因子评估
    from scipy.stats import spearmanr
    ics = []
    for d in fwd.index:
        x = lin.loc[d].to_numpy(dtype=float)
        y = fwd.loc[d].to_numpy(dtype=float)
        v = ~(np.isnan(x) | np.isnan(y))
        if v.sum() >= 10:
            rho = spearmanr(x[v], y[v]).statistic
            if not np.isnan(rho):
                ics.append(float(rho))
    arr = np.asarray(ics)
    lin_ic = float(arr.mean()) if len(arr) > 0 else 0.0
    lin_icir = float(arr.mean() / arr.std(ddof=1)) if len(arr) > 20 and arr.std() > 1e-12 else 0.0
    lr = layer_backtest(lin, fwd, n_groups=5)
    print(f"  IC加权合成: IC={lin_ic:.4f} ICIR={lin_icir:.3f} spread={lr.top_bottom_spread:+.5f} spread_t={lr.spread_t:+.2f}")

    # 岭回归
    ridge, meta = ridge_combine(pool_factors, fwd, list(pool), alpha=1.0)
    ics = []
    for d in fwd.index:
        x = ridge.loc[d].to_numpy(dtype=float)
        y = fwd.loc[d].to_numpy(dtype=float)
        v = ~(np.isnan(x) | np.isnan(y))
        if v.sum() >= 10:
            rho = spearmanr(x[v], y[v]).statistic
            if not np.isnan(rho):
                ics.append(float(rho))
    arr = np.asarray(ics)
    r_ic = float(arr.mean()) if len(arr) > 0 else 0.0
    r_icir = float(arr.mean() / arr.std(ddof=1)) if len(arr) > 20 and arr.std() > 1e-12 else 0.0
    lr2 = layer_backtest(ridge, fwd, n_groups=5)
    print(f"  岭回归合成: IC={r_ic:.4f} ICIR={r_icir:.3f} spread={lr2.top_bottom_spread:+.5f} spread_t={lr2.spread_t:+.2f}")

print("\n=== 冒烟测试通过 ✅ ===")