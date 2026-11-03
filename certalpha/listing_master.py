"""上市/退市主表 (F1 幸存者偏差修复第一层) — 全量历史上市状态, 含已退市.

问题 (2026-09-07 用户审计实锤): 日线池 = 当前成分快照, 池内 0/1000 只退市股
—— 回测永远不会踩到"退市股", 收益系统性高估。

2026-09-13 用户裁定(禁 akshare): 数据源改为 CSMAR SPT_LTDSTACHG
(data_csmar/, '终止上市'事件, 只收已生效 Execudt), 替代旧交易所爬虫名录。
真 PIT 宇宙本身已由 IDX_Samples 事件回放解决; 本表是第二道按日存活 mask。

本模块做两件数据层的事:
  1. build_listing_master(): CSMAR 终止上市事件 → 主表
     (code, delist_date, source)。缓存 listing_master.csv。
  2. delisting_alive_mask(): 对面板逐日逐票 mask 掉 T >= delist_date 的
     (code,date) —— 若池内混入退市股则自动剔除; 换含退市股的数据源即生效。

偏差量级由 scripts/stress_delisting.py 压力测试给出 (上界估计), 写入证书。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ._paths import DATA_DIR

MASTER_FP = Path(DATA_DIR) / "listing_master.csv"
_TTL_DAYS = 30


def fetch_listing_master(force: bool = False) -> pd.DataFrame:
    """CSMAR SPT_LTDSTACHG 终止上市名单 (data_csmar/), 带 30 天本地缓存."""
    if MASTER_FP.exists() and not force:
        try:
            mtime = pd.Timestamp(MASTER_FP.stat().st_mtime, unit="s")
            if (pd.Timestamp.now() - mtime).days < _TTL_DAYS:
                return pd.read_csv(MASTER_FP, dtype={"code": str})
        except Exception:  # noqa: BLE001
            pass
    from . import csmar_loader as wl
    if not wl.csmar_available():
        raise RuntimeError(
            "data_csmar/ 未就位 —— 退市主表需要 CSMAR SPT_LTDSTACHG 表; "
            "请从学校平台导出并运行 scripts/ingest_csmar.py")
    ev = wl._load_table("SPT_LTDSTACHG")
    ev["code"] = ev["Stkcd"].astype(str).str.slice(0, 6)
    de = ev[ev["Stkstatac"].astype(str).str.contains("终止上市", na=False)].copy()
    de["delist_date"] = pd.to_datetime(de["Execudt"], errors="coerce")
    de = de.dropna(subset=["delist_date"]).sort_values("delist_date")
    de = de.drop_duplicates("code")
    df = pd.DataFrame({"code": de["code"],
                       "delist_date": de["delist_date"].dt.strftime("%Y-%m-%d"),
                       "source": "CSMAR SPT_LTDSTACHG终止上市"})
    df = df[df["code"].str.match(r"^\d{6}$", na=False)]
    try:
        MASTER_FP.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(MASTER_FP, index=False, encoding="utf-8-sig")
    except Exception:  # noqa: BLE001
        pass
    return df


def delisting_overlap_report(codes: list[str]) -> dict:
    """池 ∩ 退市名单 —— 幸存者偏差的直接读数 (0 = 池为纯幸存快照)."""
    m = fetch_listing_master()
    pool = {str(c).zfill(6) for c in codes}
    hit = m[m["code"].isin(pool)]
    return {
        "n_pool": len(pool),
        "n_delist_master": int(len(m)),
        "n_pool_delisted": int(len(hit)),
        "survivor_only": bool(len(hit) == 0),
        "note": ("n_pool_delisted=0 且池来自当前成分快照 → 池为 100% 幸存快照, "
                 "回测不含退市股, 收益上界须以压力测试(stress_delisting)修正解读"),
    }


def delisting_alive_mask(dates: pd.DatetimeIndex, codes: list[str]) -> pd.DataFrame:
    """date×code bool: True = 该票当日仍上市 (T < delist_date)。

    退市主表里没有的票视为存活 (幸存池 no-op)。退市生效日之后全 False。
    """
    m = fetch_listing_master()
    mask = pd.DataFrame(True, index=dates, columns=[str(c).zfill(6) for c in codes])
    if m.empty:
        return mask
    sub = m[m["code"].isin(mask.columns)]
    for _, r in sub.iterrows():
        try:
            dl = pd.Timestamp(str(r["delist_date"])[:10])
        except Exception:  # noqa: BLE001
            continue
        mask.loc[mask.index >= dl, r["code"]] = False
    return mask
