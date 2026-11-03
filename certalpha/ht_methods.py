# -*- coding: utf-8 -*-
"""华泰多因子方法论增量: sV^-1b 合成器 + 收益/风险类因子二分.

来源: 华泰《多因子模型体系初探》(2016) 精读笔记 note_01 §6.2.3/§4.3.
1) historical_ic_weight (历史信息比例加权法, 研报主推):
   A = N因子 x K期 历史IC矩阵, b = 行均值, V = 行向量协方差阵,
   权重 s = V^-1 b (归一)。同时考虑收益与波动, 比纯 ic_weighted 稳健。
2) classify_return_vs_risk (收益类/风险类二分):
   因子收益 t 序列三看: |t|均值、|t|>2 占比、序列整体 t 值。
   整体 t 显著非0 → 收益类(alpha 来源); t 在0附近但 |t|均值显著 → 风险类(风控对象)。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def historical_ic_weight(ic_matrix: pd.DataFrame, ridge: float = 1e-4) -> pd.Series:
    """ic_matrix: index=factor, columns=period, values=IC. 返回归一化权重(和为1, 允许负).

    V 奇异时用对角正则 (V + ridge*tr(V)/N*I)^-1, 不静默降级为等权。
    """
    A = ic_matrix.dropna(axis=1, how="any")
    if A.shape[1] < 6:
        return pd.Series(1.0 / len(A.index), index=A.index)  # 历史太短→等权(显式)
    b = A.mean(axis=1).values
    V = np.cov(A.values, rowvar=True)
    V = np.atleast_2d(V)
    n = len(b)
    reg = V + ridge * (np.trace(V) / max(n, 1)) * np.eye(n)
    try:
        s = np.linalg.solve(reg, b)
    except np.linalg.LinAlgError:
        s = np.linalg.lstsq(reg, b, rcond=None)[0]
    tot = np.abs(s).sum()
    if tot < 1e-12:
        return pd.Series(1.0 / n, index=A.index)
    return pd.Series(s / tot, index=A.index)


def classify_return_vs_risk(t_series: pd.DataFrame, min_abs_t_mean: float = 0.5,
                            min_gt2_share: float = 0.2) -> pd.DataFrame:
    """t_series: date x factor 的回归 t 值序列 (barra.factor_return_series 第二输出).

    返回 DataFrame(index=factor): abs_t_mean / gt2_share / overall_t / class
    class ∈ {return(收益类), risk(风险类), noise(噪声)}
    """
    out = []
    for col in t_series.columns:
        t = t_series[col].dropna().values
        if len(t) < 12:
            out.append({"factor": col, "abs_t_mean": np.nan, "gt2_share": np.nan,
                        "overall_t": np.nan, "class": "insufficient"})
            continue
        at = np.abs(t)
        mean_abs = float(at.mean())
        share = float((at > 2.0).mean())
        overall = float(t.mean() / (t.std(ddof=1) / np.sqrt(len(t)))) if t.std(ddof=1) > 0 else 0.0
        if abs(overall) > 2.0 and share >= min_gt2_share:
            cls = "return"
        elif mean_abs > min_abs_t_mean:
            cls = "risk"
        else:
            cls = "noise"
        out.append({"factor": col, "abs_t_mean": round(mean_abs, 3),
                    "gt2_share": round(share, 3), "overall_t": round(overall, 2),
                    "class": cls})
    return pd.DataFrame(out).set_index("factor")
