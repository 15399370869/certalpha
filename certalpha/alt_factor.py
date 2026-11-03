"""另类数据因子 — 龙虎榜「聪明钱」事件因子 (评审标准: 数据源丰富度 + 严防未来信息).

设计要点
--------
龙虎榜是**盘后公布的事件数据**: T 日收盘后, 交易所/东财才公布 T 日龙虎榜。
因此对 T 日收盘信号而言, T 日的龙虎榜是**未来信息**——因子在 t 日只能用
「上榜日 < t」的记录。这是 PIT(Point-in-Time) 对齐在事件数据上的体现,
与财务数据"按公告日对齐"同构。

因子定义
--------
smart_money(t, code) = Σ_{上榜日 ∈ (t-L, t)} 龙虎榜净买额(code) / 近L日累计成交额
  * 只累加上榜日严格 < t 的记录(盘后公布 → 次日才可用)
  * 无上榜记录的股票 = 0(中性, 表示"无聪明钱异常流入")
  * 用成交额归一: 大票的净买额天然大, 归一后才是"净买强度"

可检验性
--------
截断重算前视检测器(detect_lookahead)会重算 factor_fn(panel.loc[:t]),
本模块的因子只用「<t 上榜」记录 → 天然通过检测。测试里显式验证。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 龙虎榜记录必需字段(与 longhubang 固化 schema 对齐)
LHB_CODE = "代码"
LHB_NET = "龙虎榜净买额"
LHB_DATE = "上榜日"

DEFAULT_LOOKBACK = 20            # 累积窗口(交易日)


def _as_date(d):
    return pd.Timestamp(d).date()


def smart_money_panel(lhb_records: pd.DataFrame,
                      close_index: pd.DatetimeIndex,
                      codes: list[str],
                      lookback: int = DEFAULT_LOOKBACK) -> pd.DataFrame:
    """龙虎榜事件 → 截面因子面板(date × code)。

    PIT 铁律: 对交易日 t, 只累加「上榜日 < t」的记录——龙虎榜 T 日盘后公布,
    T 日当天不可用。若输入 records 缺「上榜日」或日期非法, 抛错不静默。
    """
    need = {LHB_CODE, LHB_NET, LHB_DATE}
    missing = [c for c in need if c not in lhb_records.columns]
    if missing:
        raise ValueError(f"龙虎榜记录缺列 {missing}; 期望东财口径(见 longhubang.LHB_COLUMNS)")

    rec = lhb_records[[LHB_CODE, LHB_NET, LHB_DATE]].copy()
    rec[LHB_NET] = pd.to_numeric(rec[LHB_NET], errors="coerce").fillna(0.0)
    rec["_d"] = pd.to_datetime(rec[LHB_DATE], errors="coerce")
    if rec["_d"].isna().any():
        bad = int(rec["_d"].isna().sum())
        raise ValueError(f"龙虎榜记录含 {bad} 条非法日期({LHB_DATE})")
    rec = rec[rec[LHB_CODE].astype(str).isin(set(codes))]
    rec = rec.set_index("_d").sort_index()

    idx = pd.DatetimeIndex(close_index).sort_values()
    out = pd.DataFrame(0.0, index=idx, columns=codes)
    # 预聚合: 每日每代码净买额合计
    daily_net = rec.groupby([rec.index, LHB_CODE])[LHB_NET].sum()

    for t in idx:
        lo = t - pd.Timedelta(days=int(lookback * 1.6) + 7)   # 交易日→自然日近似窗口(含节假日冗余)
        window = daily_net[(daily_net.index.get_level_values(0) >= lo)
                           & (daily_net.index.get_level_values(0) < t)]  # 严格 < t
        if window.empty:
            continue
        agg = window.groupby(level=LHB_CODE).sum()
        for c in agg.index:
            if c in out.columns:
                out.loc[t, c] = float(agg.loc[c])
    return out


def smart_money_factor(lhb_records: pd.DataFrame,
                       close: pd.DataFrame,
                       amount: pd.DataFrame,
                       lookback: int = DEFAULT_LOOKBACK) -> pd.DataFrame:
    """聪明钱因子(归一版): 净买额累积 / 近 L 日累计成交额。"""
    codes = list(close.columns)
    net = smart_money_panel(lhb_records, close.index, codes, lookback=lookback)
    amt_sum = amount.rolling(lookback).sum().clip(lower=1e-9)
    factor = net / amt_sum
    return factor
