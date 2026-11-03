# -*- coding: utf-8 -*-
"""Barra 式中后段: 截面回归 → 因子收益 → 预期收益 → 风险模型 → 组合优化.

对齐华泰《多因子模型体系初探》四部曲中 CertAlpha 缺失的环节:
  2.3 残差异方差分析 (BP 检验 + WLS 流通市值平方根加权)
  2.4 多元线性回归算因子收益 (行业哑变量过原点, 与研报方式(b)一致)
  2.5 因子预期收益 (历史均值/EWMA/HP滤波 + 方向置0纪律)
  3.1 因子收益协方差矩阵 (36/60 月窗口)
  3.2 残差风险估计 (u^2 = S(t) * (1 + v_j), 空间平均 + 横截面起伏)
  4.x 二次规划组合优化 (行业中性/因子暴露上限/个股上限/跟踪误差)

纪律:
  - 全部只用截至 T 的数据算 T+1 权重 (无前视): 回归用 <=T 的因子暴露与
    已实现收益; 预期收益用 <=T 的因子收益历史。
  - 无行业数据时自动降级为无行业哑变量模式并显式标注。
  - 不引入新依赖: numpy/pandas/scipy 足够 (scipy.optimize 解 QP)。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 2.4 截面多元回归: r = X f + u  (WLS, 可选行业哑变量)
# ---------------------------------------------------------------------------

def cross_section_regression(exposures: pd.DataFrame, returns: pd.Series,
                             weights: np.ndarray | None = None,
                             dummies: pd.DataFrame | None = None,
                             drop_intercept: bool = True) -> dict:
    """单截面 WLS 回归求因子收益 f 与残差 u.

    exposures: index=code, columns=factor (已标准化暴露)
    returns:   index=code, 已实现收益 (与 exposures 对齐)
    weights:   WLS 权重 (Barra: 流通市值平方根); None=OLS
    dummies:   行业哑变量 (code x industry); 给定时过原点(方式b, 市场含在行业中)
    返回 {f: Series, u: Series, t: Series, r2, n}
    """
    common = exposures.index.intersection(returns.index)
    if dummies is not None:
        common = common.intersection(dummies.index)
    if len(common) < max(30, exposures.shape[1] * 5):
        return {"f": None, "u": None, "t": None, "r2": np.nan, "n": len(common)}
    X = exposures.loc[common].values.astype(float)
    y = returns.loc[common].values.astype(float)
    if dummies is not None:
        D = dummies.loc[common].values.astype(float)
        X = np.hstack([X, D])
    if not drop_intercept or dummies is None:
        X = np.hstack([X, np.ones((len(common), 1))])
    # 行内 NaN 处理: 任一因子缺失的票剔除
    mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
    X, y = X[mask], y[mask]
    if len(X) < max(30, exposures.shape[1] * 5):
        # mask 后样本不足(如收益全 NaN): 显式拒绝, 不返回假 0
        return {"f": None, "u": None, "t": None, "r2": np.nan, "n": int(len(X))}
    w = None if weights is None else np.asarray(weights)[mask]
    if w is not None:
        sw = np.sqrt(np.maximum(w, 1e-12))
        Xw, yw = X * sw[:, None], y * sw
    else:
        Xw, yw = X, y
    try:
        beta, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
    except np.linalg.LinAlgError:
        return {"f": None, "u": None, "t": None, "r2": np.nan, "n": int(mask.sum())}
    resid = yw - Xw @ beta
    n, k = Xw.shape
    dof = max(n - k, 1)
    s2 = float(resid @ resid) / dof
    try:
        cov = s2 * np.linalg.pinv(Xw.T @ Xw)
        se = np.sqrt(np.maximum(np.diag(cov), 1e-24))
    except np.linalg.LinAlgError:
        se = np.full(k, np.nan)
    nf = exposures.shape[1]
    names = list(exposures.columns) + (["__intercept__"] if (not drop_intercept or dummies is None) else [])
    f = pd.Series(beta[:nf], index=list(exposures.columns))
    t = pd.Series(beta[:nf] / se[:nf], index=list(exposures.columns))
    u = pd.Series(np.nan, index=common)
    u.loc[common[mask]] = resid if w is None else (y - X @ beta)
    ss_tot = float(((yw - yw.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else np.nan
    return {"f": f, "t": t, "u": u, "r2": r2, "n": int(mask.sum())}


def bp_test_residual(resid: pd.Series, size_proxy: pd.Series) -> float:
    """2.3 简化 BP 异方差检验: u^2 对 ln(size) 回归的 F 统计量近似 p 值.

    返回 p 值 (<0.05 判定存在异方差, 应启用 WLS)。
    """
    from scipy import stats
    common = resid.index.intersection(size_proxy.index)
    u2 = np.log(np.maximum(resid.loc[common].values ** 2, 1e-16))
    x = np.log(np.maximum(size_proxy.loc[common].values, 1.0))
    ok = ~(np.isnan(u2) | np.isnan(x))
    if ok.sum() < 30:
        return np.nan
    r = stats.pearsonr(x[ok], u2[ok])
    return float(r.pvalue)


# ---------------------------------------------------------------------------
# 因子收益时序: 逐期回归
# ---------------------------------------------------------------------------

def factor_return_series(exposures_by_date: dict, returns_by_date: dict,
                         size_by_date: dict | None = None,
                         industry_by_date: dict | None = None,
                         winsorize: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """逐截面回归, 返回 (F: date x factor 因子收益, T: 同形状 t 值, U: date x code 残差).

    exposures_by_date: {date: DataFrame(code x factor)}
    returns_by_date:   {date: Series(code)} 已实现收益(与暴露同期)
    size_by_date:      {date: Series(code) 流通市值} → WLS 权重 sqrt(市值), BP 判定后启用
    """
    dates = sorted(set(exposures_by_date) & set(returns_by_date))
    Fs, Ts, Us, used = [], [], [], []
    use_wls = None
    for d in dates:
        E, r = exposures_by_date[d], returns_by_date[d]
        if winsorize:
            E = _cs_winsor(E)
        D = None if industry_by_date is None else industry_by_date.get(d)
        w = None
        if size_by_date is not None and d in size_by_date:
            sz = size_by_date[d]
            if use_wls is None:  # 首期做 BP 判定
                res0 = cross_section_regression(E, r, dummies=D)
                p = bp_test_residual(res0["u"], sz) if res0["u"] is not None else np.nan
                use_wls = bool(np.isfinite(p) and p < 0.05)
            if use_wls:
                w = np.sqrt(np.maximum(sz.reindex(E.index).fillna(1.0).values, 1e-6))
        res = cross_section_regression(E, r, weights=w, dummies=D)
        if res["f"] is None:
            continue
        Fs.append(res["f"]); Ts.append(res["t"])
        Us.append(res["u"]); used.append(d)
    F = pd.DataFrame(Fs)
    T = pd.DataFrame(Ts)
    U = pd.DataFrame(Us)
    F.index = used; T.index = used[: len(T)]; U.index = used[: len(U)]
    return F, T, U


def _cs_winsor(E: pd.DataFrame, lo: float = 0.01, hi: float = 0.99) -> pd.DataFrame:
    ql, qh = E.quantile(lo), E.quantile(hi)
    return E.clip(lower=ql, upper=qh, axis=1)


# ---------------------------------------------------------------------------
# 2.5 因子预期收益: 历史均值 / EWMA / HP滤波 + 方向置0纪律
# ---------------------------------------------------------------------------

def expected_factor_return(F_hist: pd.DataFrame, prior_sign: pd.Series | None = None,
                           method: str = "ewma", halflife: int = 12,
                           window: int = 60) -> pd.Series:
    """用截至当前的因子收益历史预测下一期因子收益.

    method: mean(近 window 期均值) | ewma | hp(HP滤波趋势项终值/步长)
    prior_sign: 事前经济方向 (+1/-1/0=无先验); 预测方向与先验相反 → 置0 (研报纪律)
    """
    if F_hist.empty:
        return pd.Series(dtype=float)
    if method == "mean":
        mu = F_hist.tail(window).mean()
    elif method == "ewma":
        mu = F_hist.ewm(halflife=halflife).mean().iloc[-1]
    elif method == "ar":
        # AR(1): f_T = c + φ·f_{T-1} → 预期 = c + φ·f_T (逐因子 OLS)
        mu = {}
        for col in F_hist.columns:
            v = F_hist[col].dropna().values
            if len(v) < 12:
                mu[col] = float(np.mean(v)) if len(v) else np.nan
                continue
            y_, x_ = v[1:], v[:-1]
            phi = float(np.dot(x_ - x_.mean(), y_ - y_.mean()) / max(np.dot(x_ - x_.mean(), x_ - x_.mean()), 1e-18))
            c = float(y_.mean() - phi * x_.mean())
            mu[col] = c + phi * v[-1]
        mu = pd.Series(mu)
    elif method == "hp":
        mu = F_hist.apply(_hp_trend_last)
    else:
        raise ValueError(method)
    if prior_sign is not None:
        s = prior_sign.reindex(mu.index).fillna(0)
        mu = mu.where((s == 0) | (np.sign(mu) == s), 0.0)
    return mu


def _hp_trend_last(x: pd.Series) -> float:
    """HP 滤波(λ=100)趋势项终值 / 样本期长度 (研报口径: 趋势斜率作预期收益)."""
    v = x.dropna().values
    if len(v) < 12:
        return float(np.nan)
    lam = 100.0
    n = len(v)
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    D = sparse.diags([1.0, -1.0], [0, 1], shape=(n - 1, n))
    S = sparse.eye(n) + lam * (D.T @ D)
    g = spsolve(S.tocsc(), v)
    return float(g[-1]) / max(n - 1, 1)


# ---------------------------------------------------------------------------
# 3.1 因子收益协方差矩阵 (Newey-West 简化: 对角+一阶自协方差)
# ---------------------------------------------------------------------------

def factor_covariance(F_hist: pd.DataFrame, window: int = 252, nw_lags: int = 5) -> pd.DataFrame:
    rows = F_hist.tail(window).dropna(how="all")
    if len(rows) < 30:
        return pd.DataFrame(np.nan, index=F_hist.columns, columns=F_hist.columns)
    X = rows.values - rows.values.mean(axis=0)
    n = len(X)
    S = X.T @ X / n
    for L in range(1, nw_lags + 1):
        w = 1.0 - L / (nw_lags + 1.0)
        G = X[L:].T @ X[:-L] / n
        S += w * (G + G.T)
    return pd.DataFrame(S, index=F_hist.columns, columns=F_hist.columns)


# ---------------------------------------------------------------------------
# 3.2 残差风险: u^2_j = S(t) * (1 + v_j)
# ---------------------------------------------------------------------------

def residual_risk(U_hist: pd.DataFrame, window: int = 252) -> tuple[pd.Series, pd.Series]:
    """返回 (S: 空间平均特异方差水平, v: 各票横截面起伏系数).

    S = 近 window 期截面残差方差均值的时间序列 (此处返回标量水平=末值);
    v_j = 个股残差方差 / 截面平均 - 1 (逐票, 截断到 [-0.9, 3])。
    """
    rows = U_hist.tail(window)
    if rows.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    per_day = rows.var(axis=1, skipna=True)
    S_level = float(per_day.tail(60).mean())
    vj = rows.var(axis=0, skipna=True) / max(float(per_day.mean()), 1e-12) - 1.0
    return pd.Series({"level": S_level}), vj.clip(-0.9, 3.0)


# ---------------------------------------------------------------------------
# 4.x 二次规划组合优化: min x'Qx - λ·x'μ  s.t. 约束
# ---------------------------------------------------------------------------

def optimize_portfolio(mu: pd.Series, cov_stock: pd.Series,
                       industry: pd.Series | None = None,
                       factor_exposure: pd.DataFrame | None = None,
                       factor_cov: pd.DataFrame | None = None,
                       factor_limit: float = 0.3,
                       bench_weights: pd.Series | None = None,
                       max_active: float = 0.02,
                       lambda_risk: float = 1.0,
                       long_only: bool = True,
                       mode: str = "max_return",
                       target_return: float | None = None,
                       risk_budget: float | None = None,
                       maxiter: int = 100) -> pd.Series:
    """标准二次规划 (对齐研报 4.1-4.6):

      min  1/2 hᵀQh - κ·hᵀμ
      s.t. Σh = 0 (主动权重和)
           |Σ_i∈g h_i| ≤ ind_tol   (4.3 行业中性)
           |hᵀX_k| ≤ factor_limit  (4.4 因子暴露)
           -bench_j ≤ h_j ≤ max_active (4.5 个股上下限, 纯多头 w=h+bench≥0)
           [4.1 范式A max_return] κ=1, 可选 hᵀΣh ≤ risk_budget (控制风险最大化收益)
           [4.2 范式B min_risk]   κ=0 + hᵀμ ≥ target_return (保证收益最小化风险)

    Q = X F Xᵀ + diag(特异方差) (3.1+3.2 全风险结构; 无 factor_cov 时退化为对角)。
    返回主动权重 h。
    """
    from scipy.optimize import minimize
    codes = mu.index
    mu_v = mu.reindex(codes).fillna(0.0).values
    d_spec = np.maximum(cov_stock.reindex(codes).fillna(1e-6).values, 1e-12)
    bench = (bench_weights.reindex(codes).fillna(0.0).values if bench_weights is not None
             else np.full(len(codes), 1.0 / len(codes)))
    n = len(codes)

    # 风险二次型用因子空间技巧: h'Qh = (X'h)·F·(X'h) + Σ h²d, 避免 n×n 矩阵
    Xf = (factor_exposure.reindex(codes).fillna(0.0).values
          if factor_exposure is not None else np.zeros((n, 0)))
    Fm = None
    if factor_cov is not None and Xf.shape[1] > 0:
        fc = factor_cov.reindex(index=factor_exposure.columns,
                                columns=factor_exposure.columns).fillna(0.0).values
        Fm = (fc + fc.T) / 2.0
        ev = np.linalg.eigvalsh(Fm)
        if ev.min() < 0:
            Fm = Fm + (abs(ev.min()) + 1e-12) * np.eye(Fm.shape[0])

    def _quad(h):
        q = float(np.sum(h * h * d_spec))
        if Fm is not None and Xf.shape[1] > 0:
            g = Xf.T @ h
            q += float(g @ Fm @ g)
        return q

    def _qgrad(h):
        v = 2.0 * h * d_spec
        if Fm is not None and Xf.shape[1] > 0:
            v += 2.0 * (Xf @ (Fm @ (Xf.T @ h)))
        return v

    kappa = 0.0 if mode == "min_risk" else 1.0

    def obj(h):
        return 0.5 * _quad(h) - kappa * lambda_risk * float(h @ mu_v)

    def grad(h):
        return 0.5 * _qgrad(h) - kappa * lambda_risk * mu_v

    cons = [{"type": "eq", "fun": lambda h: h.sum(), "jac": lambda h: np.ones(n)}]
    if mode == "min_risk" and target_return is not None:
        cons.append({"type": "ineq", "fun": (lambda m: (lambda h: h @ m - target_return))(mu_v),
                     "jac": (lambda m: (lambda h: m))(mu_v)})
    if mode == "max_return" and risk_budget is not None:
        cons.append({"type": "ineq", "fun": (lambda rb: (lambda h: rb - _quad(h)))(risk_budget),
                     "jac": (lambda rb: (lambda h: -_qgrad(h)))(risk_budget)})
    ind_tol = 0.005
    if industry is not None:
        ind = industry.reindex(codes).fillna("NA").values
        for g in np.unique(ind):
            m = (ind == g).astype(float)
            cons.append({"type": "ineq", "fun": (lambda mm: (lambda h: ind_tol - abs(h @ mm)))(m),
                         "jac": (lambda mm: (lambda h: -np.sign(h @ mm) * mm))(m)})
    if Xf.shape[1] > 0:
        for j in range(Xf.shape[1]):
            col = Xf[:, j]
            if np.abs(col).max() < 1e-12:
                continue
            cons.append({"type": "ineq", "fun": (lambda c: (lambda h: factor_limit - abs(h @ c)))(col),
                         "jac": (lambda c: (lambda h: -np.sign(h @ c) * c))(col)})
    bounds = [(-bench[i], max_active) if long_only else (-max_active, max_active)
              for i, b in enumerate(bench)]
    h0 = np.clip(mu_v / max(float(np.abs(mu_v).max()), 1e-9), -max_active, max_active) * 0.1
    h0 -= h0.mean()
    try:
        res = minimize(obj, h0, jac=grad, method="SLSQP", bounds=bounds, constraints=cons,
                       options={"maxiter": maxiter, "ftol": 1e-10})
        h = res.x if res.success else h0
    except Exception:
        h = h0
    h = h - h.mean()
    return pd.Series(h, index=codes)


def backtest_weights(weights_by_date: dict, fwd_returns: pd.DataFrame,
                     cost_bps: float = 0.0) -> pd.DataFrame:
    """按日权重序列回测: 返回 date x {gross, net, turnover}."""
    dates = sorted(weights_by_date)
    rows = []
    prev = None
    for d in dates:
        w = weights_by_date[d]
        r = fwd_returns.loc[d].reindex(w.index) if d in fwd_returns.index else None
        if r is None or r.isna().all():
            continue
        gross = float((w * r).sum())
        to = 0.0 if prev is None else float((w - prev).abs().sum()) / 2.0
        rows.append({"date": d, "gross": gross, "net": gross - to * cost_bps * 2 / 1e4,
                     "turnover": to})
        prev = w
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()
