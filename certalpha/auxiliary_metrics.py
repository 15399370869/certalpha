# -*- coding: utf-8 -*-
"""auxiliary_metrics — 辅助指标四项冻结定义 (10-02 审计第三步, diagnostic)。

1. pooled_icir        = mean(全部有效日 IC) / std(全部有效日 IC, ddof=1)
                        ← **不乘 √252** (比赛辅助指标口径 = IC均值/IC标准差)
2. pooled_ic_positive_ratio = count(IC_t > 0) / count(有效 IC_t)
3. pooled_top1_annual       = mean(top1_ret_t) × 252   (Top1 = 截面前 10% 组, 非单票)
4. pooled_top_bottom_annual = mean(top1_ret_t − bottom1_ret_t) × 252

Top1/Bottom1 在**同一个**当日可交易且标签有效的截面上各取 10%, 沿用官方:
  flag_limit_up == 0 (NaN 剔) ∧ y_ret_1d.notna ∧ 当日 n ≥ 100,
  k = floor(n/10), 最低 1 只; rank 平局与官方同法 (pandas rank 平均秩)。

跨折聚合冻结规则 (禁止临近报告时另择):
  pooled = 三折**日序列拼接**后按上面定义重算 (不是三折单值的算术平均);
  每折同四项 + 每项有效日数一并披露。
全部 diagnostic — 不进入 official_metric 官方总分。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANNUAL = 252
MIN_N = 100                     # 官方组合段最低截面宽度


def pooled_icir(ic: pd.Series | np.ndarray) -> float | None:
    """mean(IC)/std(IC, ddof=1)。有效日 ≥2 才可算; std=0 → None。"""
    a = np.asarray([v for v in np.asarray(ic, dtype=float)
                    if np.isfinite(v)], dtype=float)
    if a.size < 2:
        return None
    sd = float(a.std(ddof=1))
    return float(a.mean() / sd) if sd > 0 else None


def ic_positive_ratio(ic: pd.Series | np.ndarray) -> float | None:
    """count(IC>0)/count(有效)。有效日 ≥1。"""
    a = np.asarray([v for v in np.asarray(ic, dtype=float)
                    if np.isfinite(v)], dtype=float)
    if a.size < 1:
        return None
    return float((a > 0).mean())


def top_bottom_daily(pred: pd.DataFrame, y: pd.DataFrame,
                     flag_limit_up: pd.DataFrame,
                     min_n: int = MIN_N) -> pd.DataFrame:
    """日度 Top1 / Bottom1 收益 (官方截面口径), 返回 DataFrame{top1, bottom1}。

    截面 = flag_limit_up==0 且 y 非空; n≥min_n 才有效日; k=floor(n/10) 最低 1。
    Top1 = rank(降序) 前 k 只的 y 均值; Bottom1 = rank(升序) 前 k 只的 y 均值。
    """
    if not (pred.index.equals(y.index) and pred.columns.equals(y.columns)):
        pred = pred.reindex(index=y.index, columns=y.columns)
    lim_ok = flag_limit_up.reindex(index=y.index, columns=y.columns) == 0
    tradable = lim_ok & y.notna()
    n = tradable.sum(axis=1)
    k = (n // 10).clip(lower=1)
    seg = pred.where(tradable)
    rk_desc = seg.rank(axis=1, ascending=False)
    top = rk_desc.le(k, axis=0) & seg.notna()          # axis=0 行对齐 (pandas3)
    rk_asc = seg.rank(axis=1, ascending=True)
    bot = rk_asc.le(k, axis=0) & seg.notna()
    yy = y.where(tradable)
    top1 = yy.where(top).mean(axis=1)
    bot1 = yy.where(bot).mean(axis=1)
    valid = n >= min_n
    return pd.DataFrame({"top1": top1[valid], "bottom1": bot1[valid]})


def auxiliary_report(ic_by_fold: dict,
                     top_by_fold: dict | None = None) -> dict:
    """四项跨折聚合 (冻结规则见模块 docstring)。

    ic_by_fold  : {fold: 日度 IC 序列 (pd.Series/ndarray)}
    top_by_fold : {fold: DataFrame{top1, bottom1}} — 可 None (缺预测面时
                  由调用方披露 unavailable, 不得用单值替代日序列伪造)
    返回 {"pooled": {...四项+n_days}, "per_fold": {...}, "rule": ...}
    """
    ic_all = []
    per_fold: dict = {}
    for fk, ic in sorted(ic_by_fold.items(), key=lambda x: str(x[0])):
        a = np.asarray([v for v in np.asarray(ic, dtype=float) if np.isfinite(v)])
        ic_all.append(a)
        per_fold[str(fk)] = {"pooled_icir": pooled_icir(a),
                             "pooled_ic_positive_ratio": ic_positive_ratio(a),
                             "n_ic_days": int(a.size)}
    ic_cat = np.concatenate(ic_all) if ic_all else np.empty(0)
    pooled = {"icir": pooled_icir(ic_cat),
              "ic_positive_ratio": ic_positive_ratio(ic_cat),
              "n_ic_days": int(ic_cat.size)}
    if top_by_fold:
        t1_all, tb_all = [], []
        for fk, tb in sorted(top_by_fold.items(), key=lambda x: str(x[0])):
            t1, b1 = tb["top1"].dropna(), tb["bottom1"].dropna()
            spread = (t1 - b1).dropna()
            per_fold[str(fk)].update({
                "top1_annual": float(t1.mean() * ANNUAL) if len(t1) else None,
                "top_bottom_annual": float(spread.mean() * ANNUAL) if len(spread) else None,
                "n_top_days": int(len(t1)), "n_tb_days": int(len(spread))})
            t1_all.append(t1.to_numpy())
            tb_all.append(spread.to_numpy())
        t1_cat = np.concatenate(t1_all) if t1_all else np.empty(0)
        tb_cat = np.concatenate(tb_all) if tb_all else np.empty(0)
        pooled["top1_annual"] = float(t1_cat.mean() * ANNUAL) if t1_cat.size else None
        pooled["top_bottom_annual"] = float(tb_cat.mean() * ANNUAL) if tb_cat.size else None
        pooled["n_top_days"] = int(t1_cat.size)
        pooled["n_tb_days"] = int(tb_cat.size)
    else:
        pooled["top1_annual"] = None
        pooled["top_bottom_annual"] = None
        pooled["top_status"] = "unavailable (需 outer 融合预测面, 见 recompute_auxiliary.py)"
    return {"pooled": pooled, "per_fold": per_fold,
            "rule": "pooled=三折日序列拼接后按定义重算 (非三折单值平均); "
                    "ICIR=mean/std(ddof=1) 不乘√252; Top1=截面前10%组; "
                    "official_metric 唯一总分源, 本表 diagnostic"}
