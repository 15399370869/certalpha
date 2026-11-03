# -*- coding: utf-8 -*-
"""R24 组合层: 官方复核7因子 + 跨风格池组合 + B2重跑(判据=val2023转正).

1. 官方 prescreen 复核 mine_r24 选出的 7 个(快速口径保守带);
2. 跨风格池 = 新7(含市值/复合) + 池A 7(纯价量) → 等权/IC加权/PCA 组合,
   train/val2023/holdout 三段;
3. B2 滚动IC加权在跨风格池上重跑 —— 上轮结论"单风格池自适应无解",
   本轮判据: val2023 是否转正。
"""
import sys, json, time
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from pathlib import Path

from certalpha._paths import CACHE_DIR, DATA_DIR
from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.prescreen import prescreen, PrescreenThresholds, daily_rank_ic
from certalpha.orchestrator import compile_expression, FactorSpec
from certalpha.value_loader import attach_value_panels, attach_panels
from certalpha.fund_loader import load_estimate_panels, load_finance_panels

t0 = time.time()
bundle = build_panel(Path(f"{DATA_DIR}/akshare_cache/zz1000"))
attach_value_panels(bundle, Path(f"{DATA_DIR}/fund_cache/value"))
est = load_estimate_panels(Path(f"{DATA_DIR}/fund_cache/estimate"),
                           bundle.panel.index, bundle.codes,
                           fields=("rpt_cnt_3m", "rating_num"))
fin = load_finance_panels(Path(f"{DATA_DIR}/fund_cache/finance"),
                          bundle.panel.index, bundle.codes)
attach_panels(bundle, {**est, **fin})
panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
close = bundle.close.loc[:, bundle.codes]
open_ = bundle.open_.loc[:, bundle.codes]
fwd = build_fwd_returns(close, 5, open_, timing="next_open")
print(f"面板 {close.shape} | {time.time()-t0:.0f}s", flush=True)

sel = json.load(open("certalpha_runs/mine_r24_sel_zz1000.json", encoding="utf-8"))["selected"]
poolA = json.load(open("certalpha_runs/poolA_verified.json", encoding="utf-8"))
a_items = poolA if isinstance(poolA, list) else poolA.get("passed", [])
a_exprs = [p.get("expression") or p.get("expr") for p in a_items]
a_exprs = [e for e in a_exprs if e]

def eval_window(f):
    ratio = f.notna().mean(axis=1)
    valid = ratio.index[ratio >= 0.5]
    return valid[0] if len(valid) else None

def factor(expr):
    spec = FactorSpec("x", "x", "x", expr)
    fn = compile_expression(spec, panel)
    f = fn(panel)
    return f.loc[f.index >= eval_window(f)]

# ── 1. 官方复核 ──
th = PrescreenThresholds()
print("\n== 官方 prescreen 复核(7新因子) ==", flush=True)
verified = []
for r in sel:
    expr = r["expr"]
    f = factor(expr)
    pr = prescreen(lambda p, f=f: f, panel.loc[f.index], fwd.loc[fwd.index.isin(f.index)],
                   thresholds=th, info_metrics=False)
    tag = "PASS" if pr.passed else "FAIL"
    print(f"  {tag} IC={pr.mean_rankic:+.4f} ICIR={pr.icir:.3f} "
          f"cov={pr.coverage:.3f} turn={pr.turnover:.2f} | {expr[:55]}")
    if pr.passed:
        verified.append({"expr": expr, "icir": pr.icir, "ic": pr.mean_rankic})
print(f"官方过闸: {len(verified)}/7", flush=True)

# ── 2. 跨风格池组合 ──
print("\n== 跨风格池组合(新 + 池A价量) ==", flush=True)
factors, names = [], []
for v in verified:
    factors.append(factor(v["expr"])); names.append("NEW")
for e in a_exprs:
    try:
        f = factor(e)
        factors.append(f); names.append("PV")
    except Exception:
        pass
print(f"池: {len(factors)} 因子 (NEW={names.count('NEW')} PV={names.count('PV')})")

# 公共日期轴
common = factors[0].index
for f in factors[1:]:
    common = common.intersection(f.index)
common = common[common <= pd.Timestamp("2026-08-24")]
Zs = np.stack([f.reindex(common).rank(axis=1).to_numpy(np.float32)
               for f in factors])          # (F, T, N)
fwd_c = fwd.reindex(common)
fwd_np = fwd_c.to_numpy(np.float32)

tr = common <= pd.Timestamp("2022-12-31")
va = (common > pd.Timestamp("2022-12-31")) & (common <= pd.Timestamp("2023-12-31"))
ho = common > pd.Timestamp("2024-12-31")

def daily_ic(Z):
    """(T,N) 组合分 vs fwd → 日 IC 序列."""
    ics = []
    for t in range(len(Z) - 5):
        x, y = Z[t], fwd_np[t]
        ok = ~np.isnan(x) & ~np.isnan(y)
        if ok.sum() < 50:
            ics.append(np.nan); continue
        rx = pd.Series(x[ok]).rank().to_numpy()
        ry = pd.Series(y[ok]).rank().to_numpy()
        ics.append(np.corrcoef(rx, ry)[0, 1])
    return np.array(ics)

def seg_stats(ics, mask):
    s = ics[mask[:-5] if len(mask) == len(ics)+5 else mask]
    s = s[~np.isnan(s)]
    if len(s) < 20: return 0.0, 0.0
    return float(s.mean()), float(s.mean() / (s.std(ddof=1) + 1e-12))

def report(tag, Z):
    ics = daily_ic(Z)
    tr_ic, tr_i = seg_stats(ics, tr); va_ic, va_i = seg_stats(ics, va)
    ho_ic, ho_i = seg_stats(ics, ho)
    print(f"  {tag:22s} train IC={tr_ic:+.4f}/{tr_i:+.2f} "
          f"val23={va_ic:+.4f}/{va_i:+.2f} holdout={ho_ic:+.4f}/{ho_i:+.2f}")
    return {"train_icir": tr_i, "val_icir": va_i, "holdout_ic": ho_ic,
            "holdout_icir": ho_i}

res = {}
res["equal_new"] = report("等权(仅新)", Zs[[i for i, n in enumerate(names) if n == "NEW"]].mean(0))
res["equal_all"] = report("等权(跨风格全池)", Zs.mean(0))
# train IC 加权
w_tr = np.array([np.nanmean(daily_ic(Zs[i])[tr[:len(daily_ic(Zs[i]))]]) for i in range(len(Zs))])
w_norm = w_tr / np.abs(w_tr).max()
res["icw_all"] = report("IC加权(train拟合)", np.einsum("f,ftn->tn", w_norm, Zs))
# PCA 第一主成分
Zf = np.nan_to_num(Zs - np.nanmean(Zs, axis=(1, 2), keepdims=True))
flat = Zf.reshape(len(Zs), -1).T
U, S, Vt = np.linalg.svd(flat - flat.mean(0), full_matrices=False)
pc1 = (U[:, :1] * S[0]).reshape(Zs.shape[1], Zs.shape[2])
res["pca_all"] = report("PCA-PC1(跨风格)", pc1)

# ── 3. B2 重跑: 滚动IC加权(12月) 在跨风格池 ──
print("\n== B2 重跑(跨风格池, 判据=val2023转正) ==", flush=True)
ics_all = np.array([daily_ic(Zs[i]) for i in range(len(Zs))])   # (F, T-5)
T = ics_all.shape[1]
month_end = pd.Series(range(T), index=common[:T]).groupby(
    [common[:T].year, common[:T].month]).max().to_numpy()
K = 12
W = np.zeros((len(Zs), T), np.float32)
cur = np.ones(len(Zs)) / len(Zs)
for mi, me in enumerate(month_end):
    if mi > 0:
        lo = max(0, month_end[mi - 1] - K * 21)
        win = ics_all[:, lo:month_end[mi - 1]]
        wm = np.nanmean(win, axis=1)
        if np.isfinite(wm).all() and np.abs(wm).max() > 1e-9:
            cur = wm / np.abs(wm).max()
    W[:, (month_end[mi - 1] + 1 if mi else 0): me + 1] = cur[:, None]
# W 长 T-5 → 尾部5日用最后权重延伸, 对齐 Zs 的 T_c
W_full = np.concatenate([W, np.repeat(W[:, -1:], Zs.shape[1] - T, axis=1)], axis=1)
Z_roll = np.einsum("ft,ftn->tn", W_full, Zs)
res["rolling12"] = report("滚动IC加权(12月)", Z_roll)

json.dump(res, open("certalpha_runs/combine_r24.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"\n写出 combine_r24.json | {time.time()-t0:.0f}s")
