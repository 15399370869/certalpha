# -*- coding: utf-8 -*-
"""通用 PIT 面板装载器 (P1/P2 数据接入).

泛化 value_loader 的 asof 内核: 任何"票级 CSV + effective_date 列 + _meta.json"
缓存目录都能装成 (dates × codes) 宽表。

- estimate: 发布日期即生效, 派生面板 eps_now/eps_chg/rpt_cnt_3m/rating_num
- finance:  effective_date 已由抓取脚本的保守滞后规则写入

铁律: asof 向后合并 (t 日只用 effective_date <= t 的最近值);
首条前 NaN; 90 日过期(财务季频天然长间隔, 放宽到 90 天);
数据缺失全 NaN, 不伪造。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# estimate CSV 的派生面板字段
ESTIMATE_FIELDS = ("eps_now", "eps_chg", "rpt_cnt_3m", "rating_num")
# finance 长表指标列(CSV 中为 "选项|指标" 名) → 面板字段
# (列名与 stock_financial_abstract 实测输出严格一致, 2026-09-04 核对)
FINANCE_FIELDS = {
    "常用指标|净资产收益率(ROE)": "roe",
    "常用指标|归母净利润": "net_profit",
    "常用指标|扣非净利润": "adj_net_profit",
    "常用指标|营业总收入": "revenue",
    "常用指标|营业成本": "op_cost",
    "常用指标|资产负债率": "debt_ratio",
    "常用指标|毛利率": "gross_margin",
    "常用指标|销售净利率": "net_margin",
    "常用指标|每股净资产": "bps",
    "常用指标|经营现金流量净额": "ocf",
    "常用指标|每股现金流": "cfps",
    # ---- 华泰表3 扩充 (2026-09-07): ROA/权益乘数/产权比率/周转率/增长率/现金净利比 ----
    "盈利能力|总资产净利率_平均": "roa",
    "盈利能力|净资产收益率_平均_扣除非经常损益": "roe_adj",
    "财务风险|权益乘数": "equity_multiplier",
    "财务风险|产权比率": "debt_equity",
    "营运能力|总资产周转率": "asset_turnover",
    "成长能力|营业总收入增长率": "rev_growth",
    "成长能力|归属母公司净利润增长率": "np_growth",
    "收益质量|经营活动净现金/归属母公司的净利润": "ocf_to_np",
}
STALE_DAYS = 90


def _stale_mask(vdates, dates):
    return (dates.values - vdates) > np.timedelta64(STALE_DAYS, "D")


def _asof_column(vdates, values, dates):
    """单票 asof: 返回 (len(dates),) 数组; 首条前 NaN, 过期 NaN。"""
    idx = np.searchsorted(vdates, dates.values, side="right") - 1
    before_first = idx < 0
    idx = np.clip(idx, 0, len(values) - 1)
    vals = values[idx]
    vals = np.where(~before_first, vals, np.nan)
    eff = vdates[idx]
    vals = np.where(_stale_mask(eff, dates), np.nan, vals)
    return vals


def _read_estimate_long(path: Path) -> pd.DataFrame:
    """读研报 CSV → 按发布日聚合的长表 (同日多篇: EPS取最新, 计数累加)。

    容错: rating_num/eps_y1 列缺失时不抛异常, 对应字段全 NaN
    (东财接口历史行普遍缺 EPS 预测, 只有 rating/rpt_cnt 全历史覆盖)。
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    if "eps_y1" not in df.columns:
        df["eps_y1"] = np.nan
    if "rating_num" not in df.columns:
        df["rating_num"] = np.nan
    if "rpt_cnt_1m" not in df.columns:
        df["rpt_cnt_1m"] = np.nan
    g = df.groupby("date", as_index=False).agg(
        eps_now=("eps_y1", "last"),
        rating_num=("rating_num", "last"),
        rpt_cnt=("rpt_cnt_1m", "max"))
    # eps 修正: 相邻两研报(按日去重后)的 EPS 差
    g["eps_chg"] = g["eps_now"].diff()
    # 近3月研报数: 滚动窗口计数(以发布日轴)
    g = g.set_index("date")
    roll = df.set_index("date")["rpt_cnt_1m"].resample("90D").sum()
    g["rpt_cnt_3m"] = roll.reindex(g.index, method="ffill").values
    return g.reset_index()


def load_estimate_panels(value_dir: str | Path,
                         dates: pd.DatetimeIndex | list,
                         codes: list[str] | pd.Index,
                         fields: tuple[str, ...] = ESTIMATE_FIELDS,
                         ) -> dict[str, pd.DataFrame]:
    """研报预期面板: (dates × codes), 全部因果派生。目录缺失 → {}。"""
    value_dir = Path(value_dir)
    if not value_dir.exists():
        return {}
    dates = pd.DatetimeIndex(dates)
    grids: dict[str, list[np.ndarray]] = {f: [] for f in fields}
    loaded = 0
    for code in codes:
        path = value_dir / f"{code}.csv"
        if not path.exists():
            for f in fields:
                grids[f].append(np.full(len(dates), np.nan))
            continue
        try:
            g = _read_estimate_long(path)
        except Exception:  # noqa: BLE001
            for f in fields:
                grids[f].append(np.full(len(dates), np.nan))
            continue
        loaded += 1
        vdates = g["date"].values
        for f in fields:
            if f not in g.columns:
                grids[f].append(np.full(len(dates), np.nan))
                continue
            col = pd.to_numeric(g[f], errors="coerce").values
            grids[f].append(_asof_column(vdates, col, dates).astype(np.float32))
    out: dict[str, pd.DataFrame] = {}
    for f, cols in grids.items():
        if loaded == 0:
            continue
        out[f] = pd.DataFrame(np.vstack(cols).T, index=dates,
                              columns=list(codes), dtype="float32")
    return out


def load_finance_panels(value_dir: str | Path,
                        dates: pd.DatetimeIndex | list,
                        codes: list[str] | pd.Index,
                        fields: tuple[str, ...] | None = None,
                        ) -> dict[str, pd.DataFrame]:
    """财务面板: effective_date 已按保守滞后写入 CSV。目录缺失 → {}。"""
    value_dir = Path(value_dir)
    if not value_dir.exists():
        return {}
    dates = pd.DatetimeIndex(dates)
    fmap = dict(FINANCE_FIELDS)
    if fields:
        fmap = {k: v for k, v in fmap.items() if v in fields}
    targets = sorted(set(fmap.values()))
    grids: dict[str, list[np.ndarray]] = {f: [] for f in targets}
    loaded = 0
    for code in codes:
        path = value_dir / f"{code}.csv"
        if not path.exists():
            for f in targets:
                grids[f].append(np.full(len(dates), np.nan))
            continue
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
            df["effective_date"] = pd.to_datetime(df["effective_date"],
                                                  errors="coerce")
            df = df.dropna(subset=["effective_date"]).sort_values("effective_date")
            # 同一生效日多条(多报告期同日到期) → 数值列取最后
            df = df.drop_duplicates(subset="effective_date", keep="last")
        except Exception:  # noqa: BLE001
            for f in targets:
                grids[f].append(np.full(len(dates), np.nan))
            continue
        loaded += 1
        vdates = df["effective_date"].values
        for f in targets:
            src = [k for k, v in fmap.items() if v == f and k in df.columns]
            if not src:
                grids[f].append(np.full(len(dates), np.nan))
                continue
            col = pd.to_numeric(df[src[0]], errors="coerce").values
            grids[f].append(_asof_column(vdates, col, dates).astype(np.float32))
    out: dict[str, pd.DataFrame] = {}
    for f, cols in grids.items():
        if loaded == 0:
            continue
        out[f] = pd.DataFrame(np.vstack(cols).T, index=dates,
                              columns=list(codes), dtype="float32")
    return out
