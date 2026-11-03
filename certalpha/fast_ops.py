# -*- coding: utf-8 -*-
"""向量化快速算子 — 与 orchestrator 滑窗版语义一致, 快 10-50 倍.

供批量挖掘(1000+候选)使用。语义对齐:
  ts_rank: 当前值在过去w日窗口内分位(0-1], NaN感知, 当日NaN→NaN
  idx_max/idx_min: 距窗口极值天数(1=当日极值)
  wma: 线性加权(最新权重最大), 窗口含NaN→NaN
  resi/rsquare: 窗口OLS末端残差/R², 含NaN→NaN
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def _win(x: np.ndarray, w: int) -> np.ndarray:
    """(n,m) → (n-w+1, m, w) 窗口视图, 前 w-1 行缺失。"""
    return sliding_window_view(x, w, axis=0)


def ts_rank_fast(x: pd.DataFrame, w: int) -> pd.DataFrame:
    a = x.to_numpy(dtype=float)
    n = len(a)
    out = np.full((n, a.shape[1]), np.nan)
    if n >= w:
        win = _win(a, w)                       # (n-w+1, m, w)
        cur = win[:, :, -1]
        valid = ~np.isnan(win)
        le = (win <= cur[:, :, None]) & valid
        cnt = le.sum(axis=2)
        nv = valid.sum(axis=2)
        frac = np.where(nv > 0, cnt / np.maximum(nv, 1), np.nan)
        out[w - 1:] = np.where(valid[:, :, -1], frac, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def idx_extreme_fast(x: pd.DataFrame, w: int, kind: str) -> pd.DataFrame:
    a = x.to_numpy(dtype=float)
    n = len(a)
    out = np.full((n, a.shape[1]), np.nan)
    if n >= w:
        win = _win(a, w)
        valid = ~np.isnan(win)
        filled = np.where(valid, win, -np.inf if kind == "max" else np.inf)
        pos = filled.argmax(axis=2) if kind == "max" else filled.argmin(axis=2)
        days = w - pos
        out[w - 1:] = np.where(valid.any(axis=2), days, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def idx_max_fast(x, w):
    return idx_extreme_fast(x, w, "max")


def idx_min_fast(x, w):
    return idx_extreme_fast(x, w, "min")


def wma_fast(x: pd.DataFrame, w: int) -> pd.DataFrame:
    a = x.to_numpy(dtype=float)
    n = len(a)
    out = np.full((n, a.shape[1]), np.nan)
    if n >= w:
        win = _win(a, w)
        wts = np.arange(1, w + 1, dtype=float)
        wts /= wts.sum()
        val = np.einsum("nmw,w->nm", win, wts)
        has_nan = np.isnan(win).any(axis=2)
        out[w - 1:] = np.where(has_nan, np.nan, val)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _trend_stats_fast(x: pd.DataFrame, w: int, kind: str) -> pd.DataFrame:
    a = x.to_numpy(dtype=float)
    n = len(a)
    out = np.full((n, a.shape[1]), np.nan)
    if n >= w:
        win = _win(a, w)
        t = np.arange(1, w + 1, dtype=float)
        tc = t - t.mean()
        t_ss = float((tc ** 2).sum())
        has_nan = np.isnan(win).any(axis=2)
        ym = win.mean(axis=2)
        yc = win - ym[:, :, None]
        s_xy = (yc * tc).sum(axis=2)
        slope = s_xy / t_ss
        if kind == "resi":
            val = win[:, :, -1] - (ym + slope * (t[-1] - t.mean()))
        else:
            s_yy = (yc ** 2).sum(axis=2)
            val = np.where(s_yy > 1e-12, (s_xy ** 2) / (t_ss * s_yy), 0.0)
        out[w - 1:] = np.where(has_nan, np.nan, val)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def resi_fast(x, w):
    return _trend_stats_fast(x, w, "resi")


def rsquare_fast(x, w):
    return _trend_stats_fast(x, w, "rsquare")


def rank_z_stack(mats, dtype=np.float32):
    """批量因子矩阵 → 横截面 rank z-score 栈 (float32, R23 优化六).

    mats: 可迭代的 DataFrame(同形状 date×code)。返回 (F, N, S) float32 数组,
    每因子逐日截面 rank → 去均值除std。float32 使 45 因子×2838日×430股
    从 440MB 降到 220MB, 且下游全部为 numpy 线性代数, 精度足够。
    """
    out = []
    for m in mats:
        R = m.rank(axis=1).to_numpy(dtype=np.float64)
        mu = np.nanmean(R, axis=1, keepdims=True)
        sd = np.nanstd(R, axis=1, keepdims=True) + 1e-12
        out.append(np.nan_to_num((R - mu) / sd).astype(dtype))
    return np.stack(out)
