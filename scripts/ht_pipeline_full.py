# -*- coding: utf-8 -*-
"""华泰17步全链实测: 12大类因子库 → 标准化 → 筛选 → 回归 → 风险 → QP → 回溯 → 归因.

产物: certalpha_runs/ht_pipeline/step*.json|csv
诚实边界: 行业为当前快照(非PIT); 股东因子无数据跳过; 挖掘段面板 2023-09 起。
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np
import pandas as pd

from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.value_loader import attach_value_panels, attach_panels
from certalpha.fund_loader import load_estimate_panels, load_finance_panels
from certalpha.factor_library import (build_style_factors, mad_winsorize,
                                      cross_section_zscore, SKIPPED_CATEGORIES,
                                      CATEGORY_ORDER)
from certalpha.barra import (cross_section_regression, bp_test_residual,
                             factor_return_series, expected_factor_return,
                             factor_covariance, residual_risk,
                             optimize_portfolio, backtest_weights)
from certalpha.ht_methods import historical_ic_weight, classify_return_vs_risk

OUT = Path("certalpha_runs/ht_pipeline")
OUT.mkdir(exist_ok=True)
t0 = time.time()


def log(msg):
    print(f"[{time.time()-t0:6.0f}s] {msg}", flush=True)


# ============ 1.1 基础数据采集: 行情+估值+预期+财务 → 12大类因子池 ============
bundle = build_panel(Path("../data/akshare_cache/zz1000"))
attach_value_panels(bundle, Path("../data/fund_cache/value"))
attach_panels(bundle, {**load_estimate_panels(Path("../data/fund_cache/estimate"),
                                              bundle.panel.index, bundle.codes),
                       **load_finance_panels(Path("../data/fund_cache/finance"),
                                             bundle.panel.index, bundle.codes)})
close = bundle.close
open_ = bundle.open_
idx_df = pd.read_csv(Path("../data/fund_cache/index/sh000001.csv"), dtype={"date": str})
idx_close = pd.Series(idx_df["close"].values,
                      index=pd.to_datetime(idx_df["date"])).sort_index()
fwd20 = build_fwd_returns(close, 20, open_, timing="next_open")  # 20日调仓口径(对齐研报)
built = build_style_factors(bundle.panel, index_close=idx_close)
log(f"1.1 因子池: {len(built)} 个, 大类: "
    f"{sorted(set(c for c, _ in built.values()))}")
log(f"1.1 跳过: {SKIPPED_CATEGORIES}")
pd.DataFrame([{"因子": k, "大类": v[0]} for k, v in built.items()]).to_csv(
    OUT / "step11_factor_pool.csv", index=False, encoding="utf-8-sig")

# ============ 1.2 数据标准化: MAD去极值(n=5) + 截面Z ============
std = {}
for name, (cat, mat) in built.items():
    w = mat.apply(lambda c: mad_winsorize(c))
    z = w.apply(lambda c: cross_section_zscore(c))
    std[name] = (cat, z)
log("1.2 标准化完成 (MAD n=5 + Z-score, 逐截面)")

# 行业映射(快照)
ind_map = pd.read_csv(Path("../data/fund_cache/industry/industry_map.csv"),
                      dtype={"code": str})
ind_map["code"] = ind_map["code"].str.zfill(6)
code2ind = dict(zip(ind_map["code"], ind_map["industry"]))

# ============ 1.3 识别有效因子: 单因子回归(行业控制) t三看 + IC + 分层 ============
from scipy.stats import spearmanr
dates_all = list(close.index)
sample_dates = dates_all[::20]  # 20日调仓网格
float_mv = None
try:
    float_mv = bundle.panel["float_mv"]
except KeyError:
    pass

single = []
for name, (cat, z) in std.items():
    abs_ts, gt2s, ics, top_bot = [], [], [], []
    for d in sample_dates:
        if d not in fwd20.index:
            continue
        x = z.loc[d]
        y = fwd20.loc[d]
        ok = x.notna() & y.notna()
        if ok.sum() < 60:
            continue
        xs, ys = x[ok], y[ok]
        dummies = pd.DataFrame(0.0, index=xs.index,
                               columns=sorted({code2ind.get(c, "NA") for c in xs.index}))
        for c in xs.index:
            dummies.loc[c, code2ind.get(c, "NA")] = 1.0
        r = cross_section_regression(xs.to_frame("f"), ys, dummies=dummies)
        abs_ts.append(abs(r["t"]["f"]))
        gt2s.append(abs(r["t"]["f"]) > 2)
        ics.append(spearmanr(xs, ys).statistic)
        q = pd.qcut(xs.rank(method="first"), 5, labels=False)
        gm = ys.groupby(q).mean()
        top_bot.append(gm.iloc[-1] - gm.iloc[0])
    if len(abs_ts) < 12:
        continue
    at = np.array(abs_ts)
    overall_t = float(np.mean(at) / (np.std(at, ddof=1) / np.sqrt(len(at)))) if np.std(at) > 0 else 0.0
    ic = np.array(ics, dtype=float)
    single.append({"因子": name, "大类": cat,
                   "abs_t_mean": round(float(at.mean()), 2),
                   "gt2_share": round(float(np.mean(gt2s)), 3),
                   "overall_t": round(overall_t, 2),
                   "IC_mean": round(float(np.nanmean(ic)), 4),
                   "IC_std": round(float(np.nanstd(ic)), 4),
                   "IC_pos_share": round(float(np.nanmean(ic > 0)), 3),
                   "分层多空均值": round(float(np.nanmean(top_bot)), 4),
                   "类别": "收益类" if abs(overall_t) > 2 and np.mean(gt2s) > 0.2 else
                          ("风险类" if at.mean() > 0.5 else "噪声")})
sig = pd.DataFrame(single)
sig.to_csv(OUT / "step13_single_factor.csv", index=False, encoding="utf-8-sig")
log(f"1.3 单因子检验: {len(sig)} 个 | 收益类 {(sig['类别']=='收益类').sum()} / "
    f"风险类 {(sig['类别']=='风险类').sum()} / 噪声 {(sig['类别']=='噪声').sum()}")

# ============ 2.1 大类因子分析: 类内相关 + 取舍法(每大类留|IC|最强) ============
# 联合回归可用性: PIT 稀疏字段(成长/情绪覆盖<30%)不适合进窄截面联合回归,
# 只进单因子检验(1.3 已含), 联合集要求覆盖率≥40% (诚实降级, 不伪造填充)
cov_ok = {f: float(std[f][1].notna().mean().mean()) for f in std}
valid = [f for f in sig[sig["类别"] == "收益类"]["因子"].tolist() if cov_ok[f] >= 0.40]
log(f"2.1 收益类 {len(sig[sig['类别']=='收益类'])} 个, 覆盖率≥40% 可进联合回归 {len(valid)} 个")
corr_rows = []
for cat in CATEGORY_ORDER:
    fs = [f for f in valid if std[f][0] == cat]
    if len(fs) < 2:
        continue
    M = pd.concat({f: std[f][1].stack() for f in fs}, axis=1)
    C = M.corr()
    off = C.values[np.triu_indices_from(C.values, 1)]
    corr_rows.append({"大类": cat, "因子": "|".join(fs), "类内|ρ|均值": round(float(np.nanmean(np.abs(off))), 3)})
pd.DataFrame(corr_rows).to_csv(OUT / "step21_within_category_corr.csv", index=False, encoding="utf-8-sig")
keep = []
for cat in CATEGORY_ORDER:
    fs = [f for f in valid if std[f][0] == cat]
    if fs:
        best = sig[sig["因子"].isin(fs)].copy()
        best["absIC"] = best["IC_mean"].abs()
        keep.append(best.loc[best["absIC"].idxmax(), "因子"])
log(f"2.1 大类取舍法代表因子 {len(keep)}: {keep}")

# ============ 2.2 共线性: |ρ|>0.7 贪心剔除 + VIF ============
Xk = pd.concat({f: std[f][1].stack() for f in keep}, axis=1)
Xk = Xk.groupby(level=0).apply(lambda g: (g - g.mean()) / g.std())
Xk = Xk.droplevel(0)  # groupby.apply 会重复加 date 层, 剥掉
Ck = Xk.corr()
sel = []
for f in Ck.columns:
    if all(abs(Ck.loc[f, s]) <= 0.7 for s in sel):
        sel.append(f)
from certalpha.pipeline import vif_screen
try:
    _fm = {f: std[f][1] for f in sel}  # date x code 宽矩阵
    sel2, vif_meta = vif_screen(_fm, ids=sel, threshold=10.0)
    sel = sel2
    vifs = vif_meta.get("vif", {})
except Exception as e:
    vifs = {"_error": str(e)}
log(f"2.2 共线性剔除后 {len(sel)}/{len(keep)}: {sel} | VIF: "
    f"{ {k: round(v,1) for k,v in (vifs.items() if isinstance(vifs, dict) else [])} }")

# ============ 2.3 残差异方差: BP 检验 + WLS(流通市值平方根) ============
bp_before, bp_after = [], []
for d in sample_dates[:40]:
    if d not in fwd20.index or not sel:
        break
    xd = Xk.loc[d][sel].dropna()
    if len(xd) < 60:
        continue
    y = fwd20.loc[d].reindex(xd.index)
    r_ols = cross_section_regression(xd, y)
    size = float_mv.loc[d].reindex(xd.index) if float_mv is not None else None
    w_sqrt = np.sqrt(size.clip(lower=1e6)).values if size is not None else None
    r_wls = cross_section_regression(xd, y, weights=w_sqrt)
    p1 = bp_test_residual(r_ols["u"], size)
    p2 = bp_test_residual(r_wls["u"], size)
    if np.isfinite(p1):
        bp_before.append(p1)
    if np.isfinite(p2):
        bp_after.append(p2)
log(f"2.3 BP检验: OLS 中位p={np.median(bp_before):.3f} → WLS 中位p={np.median(bp_after):.3f} "
    f"(p升高=异方差消除) | 通过率 OLS {(np.array(bp_before)>0.05).mean():.0%} → "
    f"WLS {(np.array(bp_after)>0.05).mean():.0%}")

# ============ 2.4 多元回归: 行业哑变量过原点 + WLS → 因子收益序列 ============
exp_by, ret_by, size_by, ind_by = {}, {}, {}, {}
for d in dates_all[::20]:
    if d not in fwd20.index or not sel:
        continue
    try:
        xd = Xk.loc[d][sel]
    except KeyError:
        continue
    xd = xd.dropna()
    if len(xd) < 60:
        continue
    exp_by[d] = xd
    ret_by[d] = fwd20.loc[d].reindex(xd.index)
    if float_mv is not None:
        size_by[d] = float_mv.loc[d].reindex(xd.index)
    dm = pd.DataFrame(0.0, index=xd.index,
                      columns=sorted({code2ind.get(c, "NA") for c in xd.index}))
    for c in xd.index:
        dm.loc[c, code2ind.get(c, "NA")] = 1.0
    ind_by[d] = dm
F, T, U = factor_return_series(exp_by, ret_by, size_by_date=size_by or None,
                               industry_by_date=ind_by)
log(f"2.4 因子收益序列 {F.shape} | 均值 {F.mean().round(5).to_dict()}")
cls2 = classify_return_vs_risk(T)
cls2.to_csv(OUT / "step24_return_risk_class.csv", encoding="utf-8-sig")

# ============ 三、定价能力: GRS / Wild Bootstrap / Alpha 分布 ============
# 经典做法: 测试资产 = 模型外排序组合(BP 5分位 + 动量60 5分位 = 10 组合),
# 时序回归 r_p = α + β'F + e, 联合检验 H0: 所有 α=0。
test_names, port_rets = [], {}
for basis in ("BP", "relative_strength_2m"):
    zb = std[basis][1]
    for q in range(5):
        rows = {}
        for d in exp_by:
            xq = zb.loc[d].dropna() if d in zb.index else pd.Series(dtype=float)
            if len(xq) < 50:
                continue
            lab = pd.qcut(xq.rank(method="first"), 5, labels=False)
            y = ret_by[d].reindex(xq.index[lab == q]).dropna()
            if len(y) >= 10:
                rows[d] = float(y.mean())
        if len(rows) > 30:
            test_names.append(f"{basis}_Q{q+1}")
            port_rets[f"{basis}_Q{q+1}"] = pd.Series(rows)
P = pd.DataFrame(port_rets)
common = P.index.intersection(F.index)
Pc, Fc = P.loc[common], F.loc[common]
Fc1 = np.column_stack([np.ones(len(Fc)), Fc.values])
alpha_vec, resid_mat = [], []
for nm in Pc.columns:
    beta = np.linalg.lstsq(Fc1, Pc[nm].values, rcond=None)[0]
    alpha_vec.append(beta[0])
    resid_mat.append(Pc[nm].values - Fc1 @ beta)
alpha_vec = np.array(alpha_vec)
Rm = np.column_stack(resid_mat)
Tn, Nn = len(Pc), len(Pc.columns)
Sig = np.cov(Rm, rowvar=False) + 1e-14 * np.eye(Nn)
Sig_inv = np.linalg.inv(Sig)
df1, df2 = Nn, Tn - Nn - 1
F_grs = (df2 / (df1 * Tn)) * float(alpha_vec @ Sig_inv @ alpha_vec) * Tn
from scipy import stats as sstats
p_grs = float(1 - sstats.f.cdf(F_grs, df1, df2))
# Wild Bootstrap GRS: 残差乘 Rademacher 权重(保留波动聚集), α 固定, 重算 F
rng_wb = np.random.default_rng(42)
cnt = wb_valid = 0
for _ in range(499):
    w = rng_wb.choice([-1.0, 1.0], size=Tn)
    Rb = Rm * w[:, None]
    ab = Rb.mean(axis=0) + alpha_vec  # H0 下 α 不显著: 用重抽残差+原α
    Sb = np.cov(Rb, rowvar=False) + 1e-14 * np.eye(Nn)
    try:
        Fb = (df2 / (df1 * Tn)) * float(ab @ np.linalg.inv(Sb) @ ab) * Tn
    except np.linalg.LinAlgError:
        continue
    wb_valid += 1
    if Fb >= F_grs:
        cnt += 1
p_wild = (cnt + 1) / (wb_valid + 1)
ap = {"mean_abs_alpha": round(float(np.abs(alpha_vec).mean()), 6),
      "median_abs_alpha": round(float(np.median(np.abs(alpha_vec))), 6),
      "share_within_1bp": round(float((np.abs(alpha_vec) < 1e-5).mean()), 3),
      "max_abs_alpha": round(float(np.abs(alpha_vec).max()), 6),
      "alphas": {nm: round(float(a), 6) for nm, a in zip(Pc.columns, alpha_vec)}}
grs = {"F": round(F_grs, 3), "p": round(p_grs, 4), "df1": df1, "df2": df2,
       "n_T": Tn, "n_N": Nn, "test_portfolios": test_names}
log(f"三、GRS: F={grs['F']} p={grs['p']} | Wild p={p_wild:.4f} | "
    f"mean|α|={ap['mean_abs_alpha']} 零附近占比={ap['share_within_1bp']}")
json.dump({"grs": grs, "wild_bootstrap": {"p_wild": round(p_wild, 4), "n_boot": valid},
           "alpha_profile": ap},
          open(OUT / "step3_pricing_power.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

# ============ 2.5 因子预期收益: 四法 + 方向纪律 ============
prior = sig.set_index("因子").loc[sel, "IC_mean"].apply(lambda x: float(np.sign(x)))
mu_by_method = {}
for m in ("mean", "ewma", "ar", "hp"):
    mu_by_method[m] = expected_factor_return(F, prior_sign=prior, method=m).round(6).to_dict()
pd.DataFrame(mu_by_method).to_csv(OUT / "step25_expected_factor_return.csv", encoding="utf-8-sig")
log(f"2.5 预期收益(ewma): {mu_by_method['ewma']}")

# ============ 2.6 股票预期收益 = X·f ============
d_last = list(exp_by)[-1]
xd = exp_by[d_last]
f_hat = expected_factor_return(F, prior_sign=prior, method="ewma")
mu_stock = xd @ f_hat
log(f"2.6 股票预期收益 {mu_stock.shape} | 范围 [{mu_stock.min():.5f}, {mu_stock.max():.5f}]")

# ============ 3.1 因子协方差矩阵 (60期≈24个月, 5日频) ============
Cov = factor_covariance(F, window=60)
Cov.to_csv(OUT / "step31_factor_cov.csv", encoding="utf-8-sig")
log(f"3.1 因子协方差 {Cov.shape} | 对角 {np.diag(Cov.values).round(7).tolist()}")

# ============ 3.2 残差风险 u²=S(t)(1+v_j) ============
S, v = residual_risk(U, window=60)
log(f"3.2 特异风险水平 S={S['level']:.6f} | v_j 范围 [{v.min():.2f}, {v.max():.2f}]")

# ============ 4.1-4.6 QP: 双范式 + 全约束 ============
ind_series = pd.Series([code2ind.get(c, "NA") for c in xd.index], index=xd.index)
cov_stock = pd.Series(S["level"] * (1 + v.reindex(xd.index).fillna(0.0)), index=xd.index)
h_max = optimize_portfolio(mu_stock, cov_stock, industry=ind_series,
                           factor_exposure=xd, factor_cov=Cov, factor_limit=0.3,
                           max_active=0.02, mode="max_return")
h_min = optimize_portfolio(mu_stock, cov_stock, industry=ind_series,
                           factor_exposure=xd, factor_cov=Cov, factor_limit=0.3,
                           max_active=0.02,
                           mode="min_risk", target_return=float(mu_stock.mean()))
w_port = h_max + 1.0 / len(xd)
log(f"4.6 QP: max_return 预期收益={float(mu_stock[h_max+h_max>0].sum() if (h_max+h_max>0).any() else mu_stock.mean()):.5f} "
    f"风险={float(np.sqrt(np.maximum(h_max.values @ np.diag(cov_stock.values) @ h_max.values, 0))):.5f} | "
    f"min_risk 非零持仓={(h_min+1/len(xd) > 1e-6).sum()}")

# ============ 4.7 模拟业绩回溯: 滚动重优化(每20日) ============
nav_rows = []
prev_w = None
for i, d in enumerate(list(exp_by)[:-1]):
    xd_i = exp_by[d]
    f_i = expected_factor_return(F.loc[:d], prior_sign=prior, method="ewma")
    mu_i = xd_i @ f_i
    cov_i = pd.Series(S["level"] * (1 + v.reindex(xd_i.index).fillna(0.0)), index=xd_i.index)
    ind_i = pd.Series([code2ind.get(c, "NA") for c in xd_i.index], index=xd_i.index)
    h_i = optimize_portfolio(mu_i, cov_i, industry=ind_i, factor_exposure=xd_i,
                             factor_cov=Cov, factor_limit=0.3, max_active=0.02,
                             mode="max_return", maxiter=60)
    w_i = h_i + 1.0 / len(xd_i)
    w_i = w_i[w_i > 0]
    w_i = w_i / w_i.sum()
    nxt = dates_all[dates_all.index(d) + 20] if dates_all.index(d) + 20 < len(dates_all) else None
    if nxt is None or nxt not in close.index:
        continue
    ret = (close.loc[nxt].reindex(w_i.index) / close.loc[d].reindex(w_i.index) - 1.0)
    port_ret = float((w_i * ret).sum(skipna=True))
    bench = close.loc[nxt] / close.loc[d] - 1.0
    bench = bench[bench.index.isin([c for c in close.columns if c in code2ind])]
    if prev_w is None:
        to = 0.0
    else:
        uidx = w_i.index.union(prev_w.index)
        to = float((w_i.reindex(uidx, fill_value=0.0)
                    - prev_w.reindex(uidx, fill_value=0.0)).abs().sum() / 2)
    nav_rows.append({"date": str(nxt), "port": port_ret,
                     "bench": float(bench.mean(skipna=True)), "turnover": to})
    prev_w = w_i
bt = pd.DataFrame(nav_rows).set_index("date")
bt.index = pd.to_datetime(bt.index)
bt["nav"] = (1 + bt["port"]).cumprod()
bt["nav_bench"] = (1 + bt["bench"]).cumprod()
bt.to_csv(OUT / "step47_backtest.csv", encoding="utf-8-sig")
ex = bt["port"] - bt["bench"]
ppy = 244 / 20  # 每年 20日期数
ann_port = float(bt["nav"].iloc[-1] ** (ppy / len(bt)) - 1) if len(bt) > 1 else 0.0
log(f"4.7 回溯 {len(bt)} 期: 组合年化 {ann_port:.2%} (净值 {bt['nav'].iloc[-1]:.3f} vs "
    f"基准 {bt['nav_bench'].iloc[-1]:.3f}) | "
    f"超额年化 {ex.mean()*ppy:.2%} | 超额Sharpe {ex.mean()/ex.std()*np.sqrt(ppy):.2f} | "
    f"单边换手均值 {bt['turnover'].mean():.1%}/期")

# ============ 四、稳健性: OOS / 子样本 / 参数敏感性 / LASSO ============
from certalpha.pricing_power import oos_split_test, subsample_test, param_sensitivity, lasso_select
# 组合构建只用 <=T 数据, 但因子选择(1.3/2.1/2.2)用了全样本 → OOS 切分诚实标注
split_d = bt.index[len(bt) // 2]
oos = oos_split_test(ex, split_d)
# 子样本: 按自然年切
years = sorted({pd.Timestamp(d).year for d in bt.index})
sub = subsample_test(ex, {str(y): (f"{y}-01-01", f"{y}-12-31") for y in years})
# 参数敏感性: 因子集扰动(去换手族/去动量族)与加权方式对比 — 用组合IC近似
ic_series = pd.Series({d: float(np.corrcoef(exp_by[d].values @ f_hat.values,
                                            ret_by[d].reindex(exp_by[d].index).fillna(0.0).values)[0, 1])
                       for d in exp_by if ret_by[d].notna().all()})
base_ic = float(ic_series.mean())
variants = {}
for drop in sel:
    keep_i = [c for c in sel if c != drop]
    f_i = expected_factor_return(F, prior_sign=None, method="ewma")[keep_i]
    ic_i = pd.Series({d: float(np.corrcoef(exp_by[d][keep_i].values @ f_i.values,
                                           ret_by[d].reindex(exp_by[d].index).fillna(0.0).values)[0, 1])
                      for d in exp_by if ret_by[d].notna().all()})
    variants[f"剔除{drop}"] = float(ic_i.mean())
ps = param_sensitivity(base_ic, variants)
ps.to_csv(OUT / "step4_param_sensitivity.csv", encoding="utf-8-sig")
# LASSO 因子筛选: 逐期截面弹性网, 与非正则集对比 IC
Xl = pd.concat({f: std[f][1].stack() for f in valid}, axis=1).droplevel(0)
Xl = Xl.groupby(level=0).apply(lambda g: (g - g.mean()) / g.std()).droplevel(0)
lasso_kept = {}
for d in list(exp_by)[::5]:
    xd_l = Xl.loc[d].dropna() if d in Xl.index else None
    if xd_l is None or len(xd_l) < 100:
        continue
    y_l = ret_by[d].reindex(xd_l.index)
    ok = y_l.notna()
    b_l = lasso_select(xd_l[ok], y_l[ok], alpha=2e-3, l1_ratio=0.5)
    for f_, v_ in b_l.items():
        if abs(v_) > 1e-6:
            lasso_kept[f_] = lasso_kept.get(f_, 0) + 1
lasso_top = sorted(lasso_kept.items(), key=lambda x: -x[1])[:8]
log(f"四、OOS: IS={oos.get('is')} OOS={oos.get('oos')} 衰减={oos.get('decay_pct')}% | "
    f"子样本t值 {sub['t值'].to_dict()} | LASSO高频入选 {lasso_top}")
json.dump({"oos": oos, "subsample": sub.to_dict(), "lasso_top": lasso_top,
           "param_base_ic": round(base_ic, 4)},
          open(OUT / "step4_robustness.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1, default=str)

# ============ 五、绩效归因: Brinson 行业分解 + 因子贡献 ============
w_last = prev_w
d_prev = list(exp_by)[-2] if len(exp_by) > 1 else d_last
ret_last = (close.loc[dates_all[min(dates_all.index(d_prev)+20, len(dates_all)-1)]].reindex(w_last.index)
            / close.loc[d_prev].reindex(w_last.index) - 1.0)
bench_ret = (close.loc[dates_all[min(dates_all.index(d_prev)+20, len(dates_all)-1)]]
             / close.loc[d_prev] - 1.0)
bench_ret = bench_ret[bench_ret.index.isin([c for c in close.columns if c in code2ind])]
w_bench = pd.Series(1.0 / len(bench_ret), index=bench_ret.index)
df_g = pd.DataFrame({"w_p": w_last.groupby([code2ind.get(c, "NA") for c in w_last.index]).sum(),
                     "w_b": w_bench.groupby([code2ind.get(c, "NA") for c in w_bench.index]).sum(),
                     "r_p": ret_last.groupby([code2ind.get(c, "NA") for c in ret_last.index]).mean(),
                     "r_b": bench_ret.groupby([code2ind.get(c, "NA") for c in bench_ret.index]).mean()}).fillna(0)
df_g["配置效应"] = (df_g["w_p"] - df_g["w_b"]) * (df_g["r_b"] - w_bench.mul(bench_ret).sum() / w_bench.sum())
df_g["选择效应"] = df_g["w_b"] * (df_g["r_p"] - df_g["r_b"])
df_g.to_csv(OUT / "step5_attribution_industry.csv", encoding="utf-8-sig")
# 风格因子贡献 = X·f 分解
contrib = float((xd * f_hat).sum().sum()) / len(xd)
log(f"五、归因: 行业配置效应合计 {df_g['配置效应'].sum():.5f} | 选择效应 {df_g['选择效应'].sum():.5f} | "
    f"风格因子平均贡献 {contrib:.5f}")

json.dump({"n_factors": len(built), "valid_return": int((sig['类别']=='收益类').sum()),
           "selected": sel, "bp_ols_median": float(np.median(bp_before)),
           "bp_wls_median": float(np.median(bp_after)),
           "backtest_periods": len(bt), "final_nav": float(bt["nav"].iloc[-1]),
           "final_nav_bench": float(bt["nav_bench"].iloc[-1]),
           "excess_ann": float(ex.mean()*244/20), "excess_sharpe": float(ex.mean()/ex.std()*np.sqrt(244/20)),
           "skipped": SKIPPED_CATEGORIES},
          open(OUT / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
log("全链完成 → certalpha_runs/ht_pipeline/")
