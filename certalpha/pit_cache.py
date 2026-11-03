"""PIT 数据缓存 (P0 任务 2 / 方案2: 本地缓存 + 接口预留).

公开数据源限制:
  * 中证指数公司 https://oss-ch.csindex.com.cn/.../{symbol}closeweight.xls
    仅提供【单期快照】文件 (无多年历史), 适合本地缓存当前调仓日权重。
  * (历史) 旧免费接口在当前网络环境下不稳定 (proxy + 服务器拒连),
    2026-09-13 用户裁定数据源统一 CSMAR (certalpha.csmar_loader), 已退役。
  * CSMAR / JQData / Choice 提供多年调仓日历史, 需付费订阅, 接口位置已
    预留 (from_csmar_index_constituents / from_jqdata_index_members), TODO 标记。

本模块提供的接口:
  * load_csindex_snapshot(cache_dir, symbol='HS300') -> pd.DataFrame
      读 data/pit_cache/csindex/{symbol}_YYYYMMDD.xls 多份, 拼成
      membership: date × code × weight, 列: [date, code, weight].
      若目录为空返空 DataFrame (无 PIT 数据时降级运行)。
  * build_universe_mask(panel, membership=None, min_listing_age=60)
      -> pd.DataFrame (date×code bool)
      True = 该日该股可入选 universe. 规则:
        1) panel 列含该 code (基本)
        2) listing_date 距 t 至少 min_listing_age 日 (剔除新股)
        3) 若 membership 不为空: 逐日选"不晚于 t 的最新生效快照"
           (E-02 修正: 不再用末期快照倒灌全历史); 首份快照生效前
           的日期默认 False(无 PIT 依据, 保守剔除)。
      membership 为空 → 仅按(1)(2)过滤 (无真 PIT 数据时降级)。

      universe_type 诚实标注:
        * membership 覆盖全回测期(首快照 <= 面板起点)且为多年多期切换
          → 可称近似 point_in_time (仍依赖公开快照频率)
        * 仅单期/近期快照 → snapshot_padded (幸存者偏差残余, 降级)
  * append_membership(cache_dir, symbol, xls_path, date) -> None
      解析新一期 xls, 追加/覆盖到 membership.parquet (upsert)。

诚实边界:
  * 当前 membership 仅含 2026-07-31 最新一期, 历史回测时每日 universe 实质上是
    "snapshot + 上市满 N 日 + 当日有行情" 的降级版本, 非真 PIT ——
    2018-2023 期间已调出 HS300 的成分股不会自动剔除, 这是 survivorship bias
    残余, 在数据合同层用 universe_type 字段诚实标注。
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from datetime import date as _date
from pathlib import Path

import pandas as pd

from ._paths import DATA_DIR

PIT_CACHE_DIR = Path(DATA_DIR) / "pit_cache"
CSINDEX_DIR = PIT_CACHE_DIR / "csindex"
PARQUET_FILE = PIT_CACHE_DIR / "membership.parquet"

CSINDEX_URL = (
    "https://oss-ch.csindex.com.cn/static/html/csindex/"
    "public/uploads/file/autofile/closeweight/{symbol}closeweight.xls"
)

COL_MAP = {
    "日期Date": "date",
    "指数代码 Index Code": "index_code",
    "指数名称 Index Name": "index_name",
    "指数英文名称Index Name(Eng)": "index_name_en",
    "成份券代码Constituent Code": "code",
    "成份券名称Constituent Name": "name",
    "成份券英文名称Constituent Name(Eng)": "name_en",
    "交易所Exchange": "exchange",
    "交易所英文名称Exchange(Eng)": "exchange_en",
    "权重(%)weight": "weight",
    # 新浪 index_stock_cons 列名别名(测试夹具与新浪源快照复用同解析)
    "品种代码": "code",
    "品种名称": "name",
    "纳入日期": "date",
    "权重": "weight",
}


def _parse_xls(xls_path: Path) -> pd.DataFrame:
    """解析单期 csindex xls → 统一列名 DataFrame (date, code, weight, ...)。"""
    df = pd.read_excel(xls_path)
    df = df.rename(columns=COL_MAP)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    if "date" not in df.columns or df["date"].isna().all():
        # 单期权重快照文件名 {SYMBOL}_YYYYMMDD.xls 自带快照日 → 兜底
        import re as _re
        m = _re.search(r"_(\d{8})\.xls$", xls_path.name)
        if m:
            df["date"] = pd.Timestamp(m.group(1))
    if "code" in df.columns:
        df["code"] = df["code"].astype(str).str.zfill(6)
    if "weight" in df.columns:
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
    return df


def append_membership(cache_dir: Path | None = None,
                      symbol: str = "HS300",
                      xls_path: Path | None = None,
                      snapshot_date: _date | None = None) -> pd.DataFrame:
    """解析新一期 xls → upsert 到 membership.parquet; 返回合并后的 DataFrame。

    调用: 拉快照后手动调用; 或由 fetch_pit_cache.py 批量调用。
    """
    cache_dir = Path(cache_dir or CSINDEX_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet = PIT_CACHE_DIR / "membership.parquet"
    if xls_path is not None and Path(xls_path).exists():
        df_new = _parse_xls(Path(xls_path))
        if snapshot_date is not None:
            df_new["date"] = pd.to_datetime(snapshot_date)
    else:
        df_new = pd.DataFrame(columns=["date", "code", "weight"])

    if parquet.exists():
        old = pd.read_parquet(parquet)
        combined = pd.concat([old, df_new], ignore_index=True)
        combined = combined.drop_duplicates(subset=["date", "code"], keep="last")
    else:
        combined = df_new
    PIT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        combined.to_parquet(parquet, index=False)
    except ImportError:
        # pyarrow 不可用 → 退 CSV
        csv_fallback = PIT_CACHE_DIR / "membership.csv"
        combined.to_csv(csv_fallback, index=False, encoding="utf-8")
        print(f"[pit_cache] pyarrow 不可用, 落 CSV: {csv_fallback}")
    return combined


def membership_universe_from_dir(cache_dir: str | Path) -> str:
    """从面板缓存目录名推断成分快照应匹配的股票池标签.

    zz1000 / zz1000_plus_delisted_2018 -> 'zz1000'(合并压力面板的名单基准
    仍是中证1000); hs300 -> 'hs300'; 未知 -> 原名。
    """
    import re as _re
    name = Path(cache_dir).name.lower()
    name = _re.sub(r"_plus_delisted.*$", "", name)
    name = _re.sub(r"_pit$", "", name)
    name = _re.sub(r"_(20\d{2})$", "", name)
    return name


def load_csindex_membership(cache_dir: Path | None = None,
                            universe: str = "") -> pd.DataFrame:
    """读已缓存成分快照, 拼成 [date, code, weight]。

    两类来源(2026-09-08 扩展):
      * {SYMBOL}_YYYYMMDD.xls —— csindex 官方单期权重快照(逐期追加缓存)
      * {universe}_membership.csv —— 事件流构建的多期累计快照
        (scripts/build_zz1000_pit_membership.py: 新浪纳入日期→逐期成分集)

    universe 非空时只装载该池的快照(xls 按 SYMBOL→universe 映射过滤,
    csv 按文件名前缀过滤), 避免 HS300 快照污染中证1000 面板的按日 mask。
    """
    cache_dir = Path(cache_dir or CSINDEX_DIR)
    if not cache_dir.exists():
        return pd.DataFrame(columns=["date", "code", "weight"])
    _XLS_TO_UNIV = {"HS300": "hs300", "CSI500": "zz500",
                    "CSI100": "csi100", "ZZ1000": "zz1000"}
    frames = []
    for xls in sorted(cache_dir.glob("*_????????.xls")):
        if universe:
            sym = xls.name.split("_")[0].upper()
            if _XLS_TO_UNIV.get(sym, sym.lower()) != universe:
                continue
        df = _parse_xls(xls)
        if not df.empty and "date" in df.columns:
            frames.append(df[["date", "code", "weight"]])
    for csv_fp in sorted(cache_dir.glob("*_membership.csv")):
        u = csv_fp.name[: -len("_membership.csv")].lower()
        if universe and u != universe:
            continue
        try:
            df = pd.read_csv(csv_fp, encoding="utf-8-sig")
        except Exception:  # noqa: BLE001 — 单文件损坏不阻塞其余来源
            continue
        if {"date", "code"} <= set(df.columns):
            w = df["weight"] if "weight" in df.columns else pd.Series(
                [None] * len(df), dtype=object)
            frames.append(pd.DataFrame({"date": df["date"],
                                        "code": df["code"], "weight": w}))
    if not frames:
        return pd.DataFrame(columns=["date", "code", "weight"])
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["code"] = out["code"].astype(str).str.zfill(6)
    out = out.dropna(subset=["date", "code"]).drop_duplicates(["date", "code"])
    return out.sort_values(["date", "code"]).reset_index(drop=True)


def _listing_date_per_code(panel: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """从 panel 推断每只 code 的上市首日(面板中首个非全 NaN 行的最早日期)。"""
    close = panel["close"] if isinstance(panel.columns, pd.MultiIndex) else panel
    out: dict[str, pd.Timestamp] = {}
    for c in close.columns:
        s = close[c]
        first_valid = s.first_valid_index()
        if first_valid is not None:
            out[c] = first_valid
    return out


def build_universe_mask(
    panel: pd.DataFrame,
    membership: pd.DataFrame | None = None,
    min_listing_age: int = 60,
    unknown_treatment: str = "exclude",
) -> pd.DataFrame:
    """构造 date×code 布尔掩码 (True = 可入选 universe)。

    规则:
      1) panel 列含该 code (基本)
      2) listing_date 距 t 至少 min_listing_age 日 (剔除新股)
      3) 若 membership 不空: t 日 ∈ 某调仓日 ≤ t < 下一次调仓日
         (snapshot forward-fill 到下次调仓)
      membership=None → 仅按(1)(2)过滤(降级模式, 无 PIT 数据)。

    unknown_treatment(2026-09-08 时间轴切割新增): 面板中"从未出现在任何
    成分快照"的 code(典型: 退市股并入池, 交易所无其指数成分记录)的处理:
      * "exclude"(默认, 旧行为): 一律 False —— 适合纯幸存池;
      * "pass": 不受规则(3)约束, 按(1)(2)放行 —— 适合"幸存+退市"合并的
        存续偏误调整池: 对已知成分严格 PIT(未来纳入者被剔除), 对退市
        前成员(无记录)放行, 用覆盖声明标注不确定性。
    """
    close = panel["close"] if isinstance(panel.columns, pd.MultiIndex) else panel
    dates = close.index
    codes = list(close.columns)
    mask = pd.DataFrame(True, index=dates, columns=codes)

    # (1) panel 中存在 + 有任何有效行
    has_any = close.notna().any()
    for c in codes:
        if not bool(has_any.get(c, False)):
            mask[c] = False

    # (2) 上市满 N 日
    listing = _listing_date_per_code(panel)
    if listing:
        listing_s = pd.Series(listing)
        eligible_date = listing_s + pd.Timedelta(days=min_listing_age)
        for c in codes:
            if c in eligible_date.index:
                ed = eligible_date[c]
                mask.loc[mask.index < ed, c] = False

    # (3) PIT membership —— 逐步时点切换 (E-02 修正)
    #     不再用"末期快照倒灌全历史"; 改为逐日选不晚于 t 的最新生效快照。
    #     首份快照生效前的日期 → 无 PIT 依据 → 默认 False(保守, 该日不入选)。
    if membership is not None and not membership.empty:
        mb = membership.copy()
        mb["date"] = pd.to_datetime(mb["date"], errors="coerce")
        mb["code"] = mb["code"].astype(str).str.zfill(6)
        mb = mb.dropna(subset=["date", "code"]).drop_duplicates(["date", "code"])
        snap_dates = sorted(mb["date"].unique())
        if snap_dates:
            # 预计算每期快照的成分集合, 按日期索引
            snap_sets: dict[pd.Timestamp, set[str]] = {}
            for d in snap_dates:
                snap_sets[d] = set(mb.loc[mb["date"] == d, "code"])
            known_any = set().union(*snap_sets.values())
            # unknown: 从未出现在任何一期快照的 code —— 指数归属无证据。
            # 'pass' 模式下这些 code 豁免规则(3)(仅按(1)(2)过滤),
            # 配合退市存活 mask 实现"存续偏误调整池"。
            unknown = {c for c in codes if c not in known_any}
            if unknown_treatment == "pass":
                exempt = unknown
            else:
                exempt = set()
            first_snap = snap_dates[0]
            for t in dates:
                # 选 <= t 的最新生效快照
                active = [d for d in snap_dates if d <= t]
                if not active:
                    # 首份快照前: 没有 PIT 依据 → 已知成分全部 False,
                    # 豁免 code(退市股等)放行(由存活/上市年龄规则兜底)
                    mask.loc[t, :] = False
                    if exempt:
                        mask.loc[t, list(exempt)] = True
                    continue
                cur = snap_sets[max(active)]
                for c in codes:
                    if c not in cur and c not in exempt:
                        mask.loc[t, c] = False
    else:
        # membership=None → 降级: 仅按(1)(2), 不施加指数成分约束
        pass

    return mask.fillna(False).astype(bool)


# ---------------------------------------------------------------------------
# 真 PIT 接入点已落地 (2026-09-13 数据源改 CSMAR):
#   certalpha.csmar_loader.universe_mask_from_events — 由 IDX_Idxtrd(指数行情)
#   与 SPT_LTDSTACHG(上市状态变更) 推每日真实成分/可交易域, 不再依赖本模块
#   的 snapshot 降级路径。以下 stub 保留接口位供历史脚本引用。
# ---------------------------------------------------------------------------

def from_csmar_index_constituents(symbol: str, start: _date, end: _date) -> pd.DataFrame:
    """已由 certalpha.csmar_loader.universe_mask_from_events 实现真 PIT。"""
    raise NotImplementedError(
        "改调 certalpha.csmar_loader.universe_mask_from_events (CSMAR data_csmar)")


def from_jqdata_index_members(symbol: str, date: _date) -> list[str]:
    """JQData 路线未启用 (用户裁定 2026-09-13: 数据源统一 CSMAR)。"""
    raise NotImplementedError(
        "数据源统一 CSMAR; 见 certalpha.csmar_loader")


# ---------------------------------------------------------------------------
# 自检入口
# ---------------------------------------------------------------------------

def main():
    """独立运行: 读取本地已缓存 membership (在线拉取已随 akshare 退役)。"""
    print(f"[pit_cache] PIT 缓存根: {PIT_CACHE_DIR}")
    df = load_csindex_membership()
    print(f"[pit_cache] 已缓存: {len(df)} 行")


if __name__ == "__main__":
    main()