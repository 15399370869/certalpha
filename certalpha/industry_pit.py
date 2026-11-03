"""PIT 行业分类 — as-of ImplementDate 的行业面板 (字段语义 v1 用例9).

数据源: data_csmar/STK_INDUSTRYCLASS (CSMAR 行业分类, 每行 =
    Symbol / IndustryClassificationID(体系) / ImplementDate(生效日) /
    IndustryCode / IndustryName)。多体系并存, 由 classification_id 冻结其一。

PIT 规则 (冻结稿 §3 同源, 用例9 判据):
    任意交易日 t 的行业 = 该股 ImplementationDate ≤ t 的**最近一条**行业记录;
    切换日之前用旧行业、之后用新行业 — 绝不读未来切换 (ImplementDate > t)。

设计决策
--------
1. as-of 逻辑为**纯函数** industry_pit_asof (records DataFrame 入, date×code 出),
   合成数据可测 (用例9 不依赖真 csmar 数据); IO 只在 load_industry_class。
2. 未覆盖 (停牌后无记录/新股早于首条) → NaN + 显式诊断, 不回填默认行业。
3. 切换日含当日 (ImplementDate <= t 生效) — 边界日不漂移。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

INDUSTRY_PIT_VERSION = "industry-pit-v1"

# 冻结体系 (可配): P0203 = 申银万国行业分类2011修订版
DEFAULT_CLASSIFICATION = "P0203"


def industry_pit_asof(
    records: pd.DataFrame,
    dates: pd.DatetimeIndex,
    codes: list[str],
    classification_id: str = DEFAULT_CLASSIFICATION,
) -> tuple[pd.DataFrame, dict]:
    """records: [Symbol, IndustryClassificationID, ImplementDate, IndustryCode]。

    Returns (industry_panel[date×code] str/dtype object with NaN,
             diag {n_switches, n_uncovered, classification_id})。
    """
    need = {"Symbol", "IndustryClassificationID", "ImplementDate", "IndustryCode"}
    missing = need - set(records.columns)
    if missing:
        raise ValueError(f"行业记录缺列: {sorted(missing)}")
    rec = records[records["IndustryClassificationID"] == classification_id].copy()
    if rec.empty:
        raise ValueError(
            f"体系 {classification_id} 无记录 — 行业 PIT 拒绝空集 (不回填默认行业)")
    rec["ImplementDate"] = pd.to_datetime(rec["ImplementDate"], errors="coerce")
    rec = rec.dropna(subset=["ImplementDate"])
    rec["Symbol"] = rec["Symbol"].astype(str).str.slice(0, 6)
    rec = rec.sort_values(["Symbol", "ImplementDate"])

    dates = pd.DatetimeIndex(dates)
    cols = [str(c).zfill(6) for c in codes]
    panel = pd.DataFrame(np.nan, index=dates, columns=cols, dtype=object)
    n_switches = 0
    n_uncovered = 0
    for code in cols:
        sub = rec[rec["Symbol"] == code]
        if sub.empty:
            n_uncovered += 1
            continue
        impl = sub["ImplementDate"].to_numpy()
        ind = sub["IndustryCode"].to_numpy(dtype=object)
        n_switches += max(0, len(impl) - 1)
        # as-of: 每日取 ImplementDate <= t 的最后一条 (np.searchsorted 右侧)
        pos = np.searchsorted(impl, dates.to_numpy(), side="right") - 1
        ok = pos >= 0
        vals = np.full(len(dates), np.nan, dtype=object)
        vals[ok] = ind[pos[ok]]
        panel[code] = vals
    diag = {
        "n_switches": int(n_switches),
        "n_uncovered": int(n_uncovered),     # 无任何记录的股票数 (显式, 不回填)
        "classification_id": classification_id,
        "version": INDUSTRY_PIT_VERSION,
    }
    return panel, diag


def load_industry_class(
    dates,
    codes,
    classification_id: str = DEFAULT_CLASSIFICATION,
) -> tuple[pd.DataFrame, dict]:
    """IO: 读 data_csmar/STK_INDUSTRYCLASS → PIT 行业面板 (合成测试走 asof 纯函数)。"""
    from pathlib import Path
    import glob as _glob
    import os

    root = Path(os.environ.get("CERTALPHA_CSMAR_DIR", "")) if \
        os.environ.get("CERTALPHA_CSMAR_DIR") else None
    if root is None:
        # 与 csmar_loader 同源的目录解析 (避免 import 环: loader 依赖面更宽)
        cand = [Path("data_csmar"), Path(__file__).resolve().parent.parent / "data_csmar"]
        root = next((c for c in cand if c.is_dir()), None)
    if root is None:
        raise FileNotFoundError(
            "data_csmar/ 不存在 — 行业 PIT 无数据源, fail-closed (不回填默认行业)")
    files = sorted(_glob.glob(str(root / "STK_INDUSTRYCLASS" / "*.parquet")))
    if not files:
        raise FileNotFoundError(
            f"{root}/STK_INDUSTRYCLASS 无 parquet — 行业 PIT fail-closed")
    rec = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return industry_pit_asof(rec, pd.DatetimeIndex(dates), codes,
                             classification_id=classification_id)
