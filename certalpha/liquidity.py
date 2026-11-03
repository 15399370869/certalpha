"""最小流动性过滤 (P0 任务 1) — 信号日成交额低于阈值不可买入.

现实: 成交额过低的股票即使未停牌也"进不去、卖不出"或冲击成本无法承受。
阈值两种用法:
  * 绝对阈值: min_amount (元/日). 例: 1e6 = 日均 100 万.
  * 相对阈值: min_amount_quantile = 0.10 (剔除每日成交额最低 10% 的股票).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def min_amount_mask(amount: pd.DataFrame, min_amount: float) -> pd.DataFrame:
    """信号日 amount < min_amount → True (不可买入).  NaN amount 视为不可买入."""
    out = (amount < float(min_amount))
    return out.fillna(True)


def min_amount_quantile_mask(amount: pd.DataFrame, q: float = 0.10) -> pd.DataFrame:
    """每日截面: 剔除成交额最低 q 分位的股票(防不同市场环境下固定阈值失真)."""
    if not 0.0 < q < 1.0:
        raise ValueError("q 须在 (0, 1)")
    # 每日 amount 的 q 分位阈值
    thresh = amount.quantile(q, axis=1)
    out = amount.lt(thresh, axis=0)
    return out.fillna(True)


def liquidity_stats(mask: pd.DataFrame) -> dict:
    total = int(mask.notna().sum().sum())
    masked = int(mask.sum().sum())
    return {
        "liquidity_masked_cells": masked,
        "share_of_total": round(masked / max(total, 1), 4),
        "note": "信号日 amount 低于流动性阈值/分位的股-日(不可买入)",
    }
