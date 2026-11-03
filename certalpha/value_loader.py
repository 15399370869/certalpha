# -*- coding: utf-8 -*-
"""估值面板装载器 (P0 数据接入, 对齐 DATA_INTEGRATION_PLAN.md 铁律).

数据源: data/fund_cache/value/*.csv (scripts/fetch_valuation.py 抓取,
stock_value_em, 数据日期即生效日期 — PE(TTM) 用当时已披露盈利, 无公告滞后)。

铁律1 实现: asof 向后合并 — t 日只用 effective_date <= t 的最近值,
绝不按日期直接 join (防止数据日期非交易日时前视/错位)。

用法:
  from certalpha.value_loader import load_value_panels
  vp = load_value_panels(value_dir, dates, codes)   # dict[field -> DataFrame]
  # vp["pe_ttm"], vp["pb"], vp["total_mv"] ... 行=dates, 列=codes, NaN=缺失
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# 估值 CSV 列 → 面板字段名
_VALUE_COLS = ["total_mv", "float_mv", "pe_ttm", "pe_static",
               "pb", "pcf", "ps", "peg"]

_META_FILE = "_meta.json"


def _meta_pit_version(value_dir: Path) -> str:
    """读 _meta.json 的 PIT 规则版本 (缺失则未知 → 调用方决定是否拒绝)。"""
    try:
        m = json.loads((value_dir / _META_FILE).read_text(encoding="utf-8"))
        return str(m.get("pit_rule_version", "unknown"))
    except Exception:  # noqa: BLE001
        return "unknown"


def load_value_panels(value_dir: str | Path,
                      dates: pd.DatetimeIndex | list,
                      codes: list[str] | pd.Index,
                      fields: tuple[str, ...] = ("pe_ttm", "pb", "ps", "total_mv"),
                      ) -> dict[str, pd.DataFrame]:
    """装载估值面板: asof 向后合并到 (dates × codes) 网格。

    参数:
      value_dir: fund_cache/value 目录 (含票级 CSV + _meta.json)
      dates: 目标日期轴 (通常 = 行情面板的交易日轴)
      codes: 目标股票轴
      fields: 要装载的字段子集

    返回: {field: DataFrame(dates×codes)}; 某字段整体缺失 → 不出现在 dict。
    无任何数据 → 返回 {} (调用方必须处理空 dict, 不允许伪造零填充)。
    """
    value_dir = Path(value_dir)
    if not value_dir.exists():
        return {}
    dates = pd.DatetimeIndex(dates)
    # asof 合并用 searchsorted: 每票估值日期序列升序, 对每个目标日期找
    # "最后一个 effective_date <= t" 的位置 — 向量化逐票执行。
    grids: dict[str, list[np.ndarray]] = {f: [] for f in fields}
    loaded = 0
    for code in codes:
        path = value_dir / f"{code}.csv"
        if not path.exists():
            for f in fields:
                grids[f].append(np.full(len(dates), np.nan))
            continue
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
        except Exception:  # noqa: BLE001 — 坏文件该票全 NaN, 计数不伪造
            for f in fields:
                grids[f].append(np.full(len(dates), np.nan))
            continue
        loaded += 1
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date")
        # 去重同日多条(保留最后一条 = 最新快照)
        df = df.drop_duplicates(subset="date", keep="last")
        vdates = df["date"].values
        idx = np.searchsorted(vdates, dates.values, side="right") - 1
        before_first = idx < 0          # 目标日早于该票首条 → 必须NaN, 不回填未来
        idx = np.clip(idx, 0, len(df) - 1)
        for f in fields:
            if f not in df.columns:
                grids[f].append(np.full(len(dates), np.nan))
                continue
            col = pd.to_numeric(df[f], errors="coerce").values
            vals = col[idx]
            # 生效日必须 <= 目标日 (before_first 即目标日早于首条 → NaN, 不回填未来)
            vals = np.where(~before_first, vals, np.nan)
            # 生效日距目标日超过 30 个自然日 → 视为过期(停牌/退市边界), NaN
            eff = vdates[idx]
            stale = (dates.values - eff) > np.timedelta64(30, "D")
            vals = np.where(stale, np.nan, vals)
            grids[f].append(vals.astype(np.float32))
    out: dict[str, pd.DataFrame] = {}
    for f, cols in grids.items():
        if loaded == 0:
            continue
        mat = np.vstack(cols).T
        out[f] = pd.DataFrame(mat, index=dates,
                              columns=list(codes), dtype="float32")
    return out


# 编译器白名单的价值字段 (orchestrator._OPERATOR_VARS 扩展用)
VALUE_FIELDS = ("pe_ttm", "pb", "ps", "pcf", "peg", "total_mv", "float_mv", "pe_static")


def attach_value_panels(bundle, value_dir: str | Path,
                        fields: tuple[str, ...] = ("pe_ttm", "pb", "ps", "pcf",
                                                   "peg", "total_mv", "float_mv",
                                                   "pe_static"),
                        ) -> int:
    """把估值面板以列块形式挂载进 PanelBundle.panel (MultiIndex field 列)。

    行情 panel 缺失的日期行先 reindex 对齐; 估值日期经 asof 合并(铁律1)。
    返回挂载的字段数; 数据目录不存在返回 0 (调用方降级为无估值变量)。
    """
    import pandas as pd
    value_dir = Path(value_dir)
    panels = load_value_panels(value_dir, bundle.panel.index, bundle.panel.columns.levels[1]
                               if isinstance(bundle.panel.columns, pd.MultiIndex) else bundle.panel.columns,
                               fields=fields)
    if not panels:
        return 0
    return attach_panels(bundle, panels,
                         pit_version=_meta_pit_version(value_dir))


def attach_panels(bundle, panels: dict, pit_version: str = "v1") -> int:
    """通用挂载: {field: DataFrame(dates×codes)} → bundle.panel 列块。

    语义(测试钉死): 按行情票轴裁剪 — 行情没有的票不挂载;
    行情有但数据缺 → NaN, 不伪造。
    """
    import pandas as pd
    if not panels:
        return 0
    # 字典非空不代表存在可挂载列。例如股票池裁剪成 0 只时，调用方可能传入
    # {"total_mv": DataFrame(shape=(n, 0))}。过滤零列空壳，避免
    # MultiIndex.from_tuples([]) 抛出无法理解的 pandas 底层异常。
    panels = {
        f: frame for f, frame in panels.items()
        if frame is not None and getattr(frame, "shape", (0, 0))[1] > 0
    }
    if not panels:
        return 0
    extra = pd.concat(list(panels.values()), axis=1, keys=list(panels.keys()))
    extra.columns = pd.MultiIndex.from_tuples(
        [(f, c) for f in panels.keys() for c in panels[f].columns])
    panel = bundle.panel
    # 列并集对齐: 行情票∪估值票, 缺口 NaN
    new_codes = extra.columns.levels[1].difference(panel.columns.levels[1])
    if len(new_codes):
        pad = pd.DataFrame(np.nan, index=panel.index,
                           columns=pd.MultiIndex.from_tuples(
                               [(f, c) for f in panel.columns.levels[0] for c in new_codes]))
        panel = pd.concat([panel, pad], axis=1).sort_index(axis=1)
    for f in panels:
        if f not in panel.columns.levels[0]:
            val_df = extra[f].reindex(panel.index)
            val_df.columns = pd.MultiIndex.from_product([[f], val_df.columns])
            panel = pd.concat([panel, val_df], axis=1).sort_index(axis=1)
    bundle.panel = panel
    if getattr(bundle, "meta", None) is not None:
        prev = bundle.meta.get("value_fields_attached") or []
        bundle.meta["value_fields_attached"] = list(prev) + list(panels.keys())
        bundle.meta["value_pit_version"] = pit_version
    return len(panels)
