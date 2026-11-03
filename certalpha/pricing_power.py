# -*- coding: utf-8 -*-
"""定价能力 + 稳健性检验 (对齐用户指定的检验方法论).

三、定价能力:
  grs_test            经典 GRS: 全 Alpha=0 联合检验 (需残差协方差逆)
  wild_bootstrap_grs  波动聚集下的稳健版: 残差符号/幅度野生重抽 GRS 统计量分布
  alpha_profile       平均|Alpha|、|Alpha|中位数、零附近集中度

四、稳健性:
  oos_split_test      样本内/样本外分段表现对比 (过拟合诊断)
  subsample_test      牛熊子区间稳定性
  param_sensitivity   股票池/调仓频率/加权方式扰动下结果漂移
  lasso_select        弹性网坐标下降 (纯 numpy, 无 sklearn 依赖)

纪律: 全部只用给定数据窗口, 无前视; 统计量与 p 值一并返回。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 3.1 GRS 检验
# ---------------------------------------------------------------------------
def grs_test(alphas: pd.DataFrame) -> dict:
    """alphas: T x N 逐期因子收益(把每个测试资产当作'因子'回归后的 alpha 序列).

    实操口径(截面回归框架): 对 N 个测试资产, 用模型因子回归得逐期截距 α_t (向量),
    GRS 统计量 F = (T-N-k+1)/(N*T) * a' Σ^-1 a, a=mean(α_t), Σ=α_t 的协方差。
    返回 {F, p, df1, df2}。
    """
    from scipy import stats
    A = alphas.dropna(how="any").values  # T x N
    T, N = A.shape
    if N < 2 or T < N + 3:
        return {"F": np.nan, "p": np.nan, "df1": N, "df2": max(T - N - 1, 1), "n_T": T, "n_N": N}
    a = A.mean(axis=0)
    S = np.cov(A, rowvar=False)
    S = S + 1e-12 * np.eye(N)
    try:
        Sinv = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        Sinv = np.linalg.pinv(S)
    t2 = float(a @ Sinv @ a) * T
    k = alphas.shape[1]
    df1, df2 = N, T - N - 1
    F = (df2 / (df1 * T)) * t2 if df2 > 0 else np.nan
    p = float(1 - stats.f.cdf(F, df1, df2)) if np.isfinite(F) else np.nan
    return {"F": round(float(F), 3), "p": round(p, 4), "df1": df1, "df2": df2,
            "n_T": T, "n_N": N}


def wild_bootstrap_grs(alphas: pd.DataFrame, n_boot: int = 999, seed: int = 42) -> dict:
    """Wild Bootstrap GRS: 对逐期 α 向量乘 Rademacher 权重 ±1 重抽,
    保留波动聚集结构。返回经验 p 值。"""
    rng = np.random.default_rng(seed)
    A = alphas.dropna(how="any").values
    T, N = A.shape
    if N < 2 or T < N + 3:
        return {"p_wild": np.nan, "n_boot": 0}
    a0 = A.mean(axis=0)
    S0 = np.cov(A, rowvar=False) + 1e-12 * np.eye(N)
    F0 = float(a0 @ np.linalg.inv(S0) @ a0) * T * (T - N - 1) / (N * T)

    def _F(X):
        a = X.mean(axis=0)
        S = np.cov(X, rowvar=False) + 1e-12 * np.eye(N)
        try:
            return float(a @ np.linalg.inv(S) @ a) * T * (T - N - 1) / (N * T)
        except np.linalg.LinAlgError:
            return np.nan
    cnt, valid = 0, 0
    for _ in range(n_boot):
        w = rng.choice([-1.0, 1.0], size=T)
        Fb = _F(A * w[:, None])
        if np.isfinite(Fb):
            valid += 1
            if Fb >= F0:
                cnt += 1
    return {"F_obs": round(F0, 3), "p_wild": round((cnt + 1) / (valid + 1), 4),
            "n_boot": valid}


def alpha_profile(alphas: pd.DataFrame) -> dict:
    a = alphas.mean(axis=0)
    abs_a = a.abs()
    return {"mean_abs_alpha": round(float(abs_a.mean()), 6),
            "median_abs_alpha": round(float(abs_a.median()), 6),
            "share_within_1bp": round(float((abs_a < 1e-5).mean()), 3),
            "max_abs_alpha": round(float(abs_a.max()), 6)}


# ---------------------------------------------------------------------------
# 4.x 稳健性
# ---------------------------------------------------------------------------
def oos_split_test(perf: pd.Series, split: str | pd.Timestamp,
                   train_frac_note: str = "") -> dict:
    """perf: date-index 的每期表现(IC/超额收益). 返回 IS/OOS 均值与衰减比."""
    s = perf.dropna()
    sp = pd.Timestamp(split)
    isv, oos = s[s.index < sp], s[s.index >= sp]
    if len(isv) < 6 or len(oos) < 6:
        return {"is": np.nan, "oos": np.nan, "decay": np.nan}
    m_is, m_oos = float(isv.mean()), float(oos.mean())
    decay = (m_is - m_oos) / abs(m_is) if abs(m_is) > 1e-12 else np.nan
    return {"is": round(m_is, 5), "oos": round(m_oos, 5),
            "decay_pct": round(decay * 100, 1) if np.isfinite(decay) else np.nan,
            "n_is": len(isv), "n_oos": len(oos)}


def subsample_test(perf: pd.Series, windows: dict[str, tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for name, (a, b) in windows.items():
        seg = perf.loc[a:b].dropna()
        if len(seg) < 4:
            rows.append({"子样本": name, "均值": np.nan, "t值": np.nan, "期数": len(seg)})
            continue
        t = float(seg.mean() / (seg.std(ddof=1) / np.sqrt(len(seg)))) if seg.std() > 0 else 0.0
        rows.append({"子样本": name, "均值": round(float(seg.mean()), 5),
                     "t值": round(t, 2), "期数": len(seg)})
    return pd.DataFrame(rows).set_index("子样本")


def param_sensitivity(base: float, variants: dict[str, float]) -> pd.DataFrame:
    rows = [{"变体": k, "值": v, "相对基准漂移%": round((v - base) / abs(base) * 100, 1)
             if abs(base) > 1e-12 else np.nan} for k, v in variants.items()]
    return pd.DataFrame(rows).set_index("变体")


def lasso_select(X: pd.DataFrame, y: pd.Series, l1_ratio: float = 0.5,
                 alpha: float = 1e-3, n_iter: int = 500, tol: float = 1e-8) -> pd.Series:
    """弹性网坐标下降 (纯 numpy). X 已标准化, y 中心化. 返回系数 Series."""
    Xv = X.fillna(0.0).values.astype(float)
    yv = (y - y.mean()).values.astype(float)
    n, p = Xv.shape
    l1, l2 = alpha * l1_ratio, alpha * (1 - l1_ratio)
    beta = np.zeros(p)
    rho = Xv.T @ yv / n
    col_sq = (Xv ** 2).sum(axis=0) / n + 2 * l2
    for _ in range(n_iter):
        delta = 0.0
        for j in range(p):
            r = rho[j] - Xv[:, j] @ (Xv @ beta) / n + beta[j] * col_sq[j]
            new = np.sign(r) * max(abs(r) - l1, 0.0) / col_sq[j] if col_sq[j] > 0 else 0.0
            delta = max(delta, abs(new - beta[j]))
            beta[j] = new
        if delta < tol:
            break
    return pd.Series(beta, index=X.columns)
