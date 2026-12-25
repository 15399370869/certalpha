"""涨跌停可成交性过滤 (P1-b) — 信号日涨停股不可买入的诚实处理.

问题: 因子在 T 日收盘给出信号, 若某股当日**封死涨停**(买不进),
它的未来收益就不该计入因子-收益关联(IC)——否则会把"买不到的收益"
当成因子 alpha。

判定(无涨跌停价数据, 用形态代理):
  * 封板特征 = 当日收益 ≥ 板块阈值 - 容差 **且** 收盘 ≈ 当日最高(封板/触及板)
  * 板块阈值: 创业板(30x)/科创板(68x) = 20%; 其余(主板) = 10%
处理: 信号日涨停 → 该股当日标签置 NaN(成对剔除, 与停牌同一套语义)。

诚实边界(写入证书):
  1. ST 股 5% 涨停不可判(无 ST 标记数据)→ 未过滤
  2. 首日上市无涨跌幅限制, 但样本起点无前收, 自然被 ret=NaN 排除
  3. 只处理多头侧(涨停买不进); 空头侧(跌停卖不出)在 A 股融券受限下意义有限
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LIMIT_TOL = 0.005                 # 阈值容差(接近板价即算)
CLOSE_AT_HIGH_TOL = 1e-9          # 收盘=最高(浮点容差)


def limit_threshold(code: str) -> float:
    """板块涨跌停幅度: 创业板(300/301)/科创板(688/689)=20%, 其余 10%。"""
    if str(code).startswith(("30", "68")):
        return 0.20
    return 0.10


def limit_up_mask(close: pd.DataFrame, high: pd.DataFrame,
                  tol: float = LIMIT_TOL) -> pd.DataFrame:
    """信号日 T 封板涨停掩码(date×code, True=当日涨停不可买入)。"""
    ret = close.pct_change()
    out = pd.DataFrame(False, index=close.index, columns=close.columns,
                       dtype=bool)
    for c in close.columns:
        lim = limit_threshold(c)
        sealed = ((ret[c] >= lim - tol)
                  & (close[c] >= high[c] - CLOSE_AT_HIGH_TOL)
                  & close[c].notna() & high[c].notna())
        out[c] = sealed.fillna(False)
    return out


def limit_down_mask(close: pd.DataFrame, low: pd.DataFrame,
                    tol: float = LIMIT_TOL) -> pd.DataFrame:
    """信号日 T 封板跌停掩码(date×code, True=当日跌停封死卖不出)。

    多头持有某股、计划 T 日卖出时, 若该股当日**封死跌停**(卖不出),
    则 T 日的出场无法按收盘价实现(实际只能等开板或更早成交)。
    """
    ret = close.pct_change()
    out = pd.DataFrame(False, index=close.index, columns=close.columns,
                       dtype=bool)
    for c in close.columns:
        lim = limit_threshold(c)
        sealed = ((ret[c] <= -lim + tol)
                  & (close[c] <= low[c] + CLOSE_AT_HIGH_TOL)
                  & close[c].notna() & low[c].notna())
        out[c] = sealed.fillna(False)
    return out


def mask_forward_returns(forward_returns: pd.DataFrame,
                         up_mask: pd.DataFrame) -> pd.DataFrame:
    """信号日涨停 → 标签置 NaN(不可成交的预测无意义)。"""
    return forward_returns.where(~up_mask)


def exit_untradable_mask(close: pd.DataFrame, high: pd.DataFrame = None,
                         low: pd.DataFrame = None,
                         horizon: int = 1) -> pd.DataFrame:
    """P0 任务1: 出场日(t+h)不可成交 mask(已 shift -h, 直接喂 mask_forward_returns)。

    多头出场侧应为**跌停卖不出**(而非涨停买不进 —— 那是入场侧语义)。
    出场日 d+h 若封死跌停(卖不出)或停牌(close NaN)→ 信号日 d 的 forward return
    不可实现。返回的 mask 与 forward_returns 同日期轴, True=该信号日应剔除。
    尾部最后 horizon 日无对应 exit day, fillna=True(保守, 不可成交)。

    兼容旧调用: 若未传 low 但传了 high, 退回旧语义(涨停封板)并告警;
    新语义必须传 low(最低价面板)以判定跌停封板。
    """
    if low is None:
        import warnings
        warnings.warn(
            "exit_untradable_mask 缺失 low 列, 退回旧语义(涨停封板)。"
            "正确多头出场应使用跌停封板判定, 请传入 low 面板。",
            RuntimeWarning, stacklevel=2)
        susp = close.isna()
        if high is None:
            return susp
        up = limit_up_mask(close, high)
        return (up | susp).shift(-int(horizon)).fillna(True)
    dn = limit_down_mask(close, low)
    susp = close.isna()
    exit_untradable = (dn | susp).shift(-int(horizon))
    return exit_untradable.fillna(True)


def mask_stats(up_mask: pd.DataFrame, forward_returns: pd.DataFrame) -> dict:
    """诊断: 被掩码的股-日数与占比(相对原始有效标签)。"""
    masked = int(up_mask.sum().sum())
    total_label = int(forward_returns.notna().sum().sum())
    return {
        "limit_up_masked_cells": masked,
        "share_of_valid_labels": round(masked / max(total_label + masked, 1), 4),
        "note": "信号日封板涨停股剔除(买不进); ST/行业边界见模块docstring",
    }
