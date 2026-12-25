# -*- coding: utf-8 -*-
"""CSMAR 数据装载器 — 唯一行情事实源 (用户裁定 2026-09-13: 以 CSMAR 为准, 全面禁用 akshare)。

数据来源: 学校平台导出的 49 个 CSMAR zip (国泰安/CSMAR 表结构), 经
scripts/ingest_csmar.py 摄取为 parquet 分片目录 `data_csmar/`。
本模块只读 data_csmar/, 零写生产台账, 零网络调用。

与旧 akshare 世界的三大口径升级 (双源审计探针实证, 见 data_csmar/audit_*.json):
  * 行情同源: 价格轴由 CSMAR 官方复权收益率 Dretwd 链 cumprod 推导,
    日收益率与 CSMAR 逐日精确一致; OHLC 用当日相对位置 (Px/Clsprc) 挂回链条。
  * 历史股票池: 有来源的起始快照 + IDX_Samples 事件正向回放；覆盖率与
    历史公告证据分别审计，缺种子不得声称完整，不使用未来调出倒推初始成分。
  * 财务 as-of: 生效日 = min(实际披露日 Actudt, DeclareDate),
    不再用「报告期末+法定截止」近似 (旧近似实测泄漏最多 123 天)。

诚实缺失 (不提供即 NaN, 禁止代理伪造):
  * 龙虎榜 (无 CSMAR 表) / 评级数值 / PE·PB·PS 比率 / 2018-09 前分析师预期。

数据目录解析优先级:
  $CERTALPHA_CSMAR_DIR > PKG_DIR/data_csmar/ > PROJECT_ROOT/data_csmar/ (随包回退)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .pit_sources import CURRENT, LEGACY, check_version, daily_mask
from ._paths import PKG_DIR, PROJECT_ROOT
from .field_semantics import classify_field, roe_ttm, ttm_from_ytd
from .panel_loader import (PanelBundle, StockQuality, _quality_report_payload,
                           MIN_TRADING_DAYS, MAX_GAP_RATE,
                           MAX_LIMIT_JUMP_COUNT, JUMP_THRESHOLD)


def _resolve_csmar_dir() -> Path:
    env = os.environ.get("CERTALPHA_CSMAR_DIR")
    if env:
        return Path(env)
    p = Path(PKG_DIR) / "data_csmar"
    if p.is_dir():
        return p
    return Path(PROJECT_ROOT) / "data_csmar"


CSMAR_DIR = _resolve_csmar_dir()

# 财务面板字段 ← (表, 列码) —— CSMAR 原生口径; 旧世界有而 CSMAR 给不出的字段
# (如扣非净利润 adj_net_profit) 不映射, 装载器返回 NaN 列 (诚实缺失)。
FIN_CSMAR_FIELDS: dict[str, tuple[str, str]] = {
    "net_profit":  ("FS_Comins", "B002000101"),   # 归母净利润
    "revenue":     ("FS_Comins", "B001100000"),   # 营业总收入
    "op_cost":     ("FS_Comins", "B001201000"),   # 营业成本
    "income_tax":  ("FS_Comins", "B002100000"),   # 所得税费用
    "ocf":         ("FS_Comscfd", "C001000000"),  # 经营现金流净额
    "capex":       ("FS_Comscfd", "C002006000"),  # 购建固定资产等支付现金
    "total_assets": ("FS_Combas", "A001000000"),
    "total_liab":  ("FS_Combas", "A002000000"),
    "equity":      ("FS_Combas", "A003000000"),
    "equity_parent": ("FS_Combas", "A003100000"),
    "minority_eq": ("FS_Combas", "A003200000"),
    "goodwill":    ("FS_Combas", "A001220000"),
    "rd_exp":      ("FS_Comins", "B001216000"),
    "cash":        ("FS_Combas", "A001101000"),
    "inventory":   ("FS_Combas", "A001123000"),
    "receiv":      ("FS_Combas", "A001111000"),
    "intangible":  ("FS_Combas", "A001218000"),
    "defer_tax_ast": ("FS_Combas", "A001222000"),
    "short_loan":  ("FS_Combas", "A002101000"),
    "long_loan":   ("FS_Combas", "A002201000"),
    "contract_liab": ("FS_Combas", "A002128000"),
    "lease_liab":  ("FS_Combas", "A002211000"),
    "right_assets": ("FS_Combas", "A001230000"),
    "shares":      ("FS_Combas", "A003101000"),   # 实收资本(股本)
}

# 已注册表 (00_数据世界B_清单.md §1) — 完整性检查用
CSMAR_TABLES = ("TRD_Dalyr", "FIN_PreDisclosure", "FS_Combas", "FS_Comins",
               "FS_Comscfd", "FN_FN046", "AF_Forecast", "FIN_F_ForecFin",
               "CHN_Stkmt_ddetails", "IDX_Samples", "IDX_Idxtrd",
               "TSR_Stkstat", "SPT_LTDSTACHG", "AF_Co")


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _load_table(name: str, year_lo: int | None = None,
                year_hi: int | None = None, *, columns=None, start=None, end=None,
                codes=None) -> pd.DataFrame:
    """按分片读 parquet; 分片名 YYYY_pNNN.parquet → 支持年份级裁剪(内存/IO 优化)。

    非年份命名分片(如 ALL_p000)保守起见始终读入。
    """
    d = Path(CSMAR_DIR) / name
    files = sorted(d.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"data_csmar/{name} 未摄取 — 请先运行 scripts/ingest_csmar.py --tables {name}")
    if year_lo is not None or year_hi is not None:
        kept = []
        for p in files:
            stem = p.name.split("_")[0]
            if stem.isdigit() and len(stem) == 4:
                y = int(stem)
                if (year_lo is not None and y < year_lo) or \
                   (year_hi is not None and y > year_hi):
                    continue
            kept.append(p)
        if not kept and (start is not None or end is not None):
            raise ValueError(f"{name}: no partitions for the requested dates")
        files = kept or files
    if columns is None and start is None and end is None and codes is None:
        return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    parts = []
    for path in files:
        schema = pq.read_schema(path)
        wanted = [k for k in schema.names if columns is None or k in columns]
        # Keep the legacy six-character identity for vendor suffixes.
        predicate = None
        if codes is not None and (pa.types.is_string(schema.field("Stkcd").type) or
                                  pa.types.is_large_string(schema.field("Stkcd").type)):
            predicate = pc.utf8_slice_codeunits(pc.field("Stkcd"), 0, 6).isin(list(codes))
        if name == "TRD_Dalyr" and (start is not None or end is not None):
            column = pc.field("Trddt")
            typ = schema.field("Trddt").type
            is_text = pa.types.is_string(typ) or pa.types.is_large_string(typ)
            if is_text:
                column = pc.utf8_slice_codeunits(column, 0, 10)
            for bound, lower in ((start, True), (end, False)):
                if bound is None:
                    continue
                date = pd.Timestamp(bound)
                if is_text:
                    value = date.strftime("%Y-%m-%d")
                elif pa.types.is_timestamp(typ) or pa.types.is_date(typ):
                    value = pa.scalar(date.to_pydatetime(), type=typ)
                else:
                    continue
                compare = column >= value if lower else column <= value
                predicate = compare if predicate is None else predicate & compare
        parts.append(pd.read_parquet(path, engine="pyarrow", columns=wanted, filters=predicate))
    return pd.concat(parts, ignore_index=True)


PRICE_COLUMNS = {"Stkcd", "Trddt", "Opnprc", "Hiprc", "Loprc", "Clsprc", "PreClosePrice",
                 "Dretwd", "Dnshrtrd", "Dnvaltrd", "LimitStatus", "LimitUp", "LimitDown", "Trdsta", "Markettype"}


def read_market(start, end, extra=(), codes=None):
    return _load_table("TRD_Dalyr", year_lo=max(2012, pd.Timestamp(start).year),
                       year_hi=pd.Timestamp(end).year if end else None,
                       columns=PRICE_COLUMNS.union(extra), start=start, end=end, codes=codes)


def csmar_available() -> bool:
    """data_csmar 是否存在且含行情主表 (消费方探测用, 不抛异常)。"""
    try:
        return bool(list((Path(CSMAR_DIR) / "TRD_Dalyr").glob("*.parquet")))
    except OSError:
        return False


def csmar_data_anchor() -> str:
    """data_csmar 内容锚: manifest.json 的 manifest_content_hash; 缺 → ''。"""
    mfp = Path(CSMAR_DIR) / "manifest.json"
    try:
        return str(json.loads(mfp.read_text(encoding="utf-8")).get(
            "manifest_content_hash", ""))
    except Exception:  # noqa: BLE001
        return ""


# ---------------------------------------------------------------------------
# 价格面板 (复权链推导) + 执行约束 + 真 PIT 宇宙
# ---------------------------------------------------------------------------

def load_price_bundle(start: str = "2012-01-01", end: str | None = None,
                      codes: list[str] | None = None, attach_universe: bool = True,
                      *, market=None) -> PanelBundle:
    """TRD_Dalyr → PanelBundle(close/open/high/low/volume/amount, row_exists)。

    close_t = C0 · Π(1+Dretwd) (每票链起点归一为昨收比例基准);
    open/high/low = close_t × (Px/Clsprc)_t。停牌=无行=NaN, 禁填充。

    性能(2026-09-16): 分片按年份裁剪装载(2015 起请求不再读 2012-2014 分片),
    链起点语义与旧版逐位一致(链 = 窗口起点起 cumprod, 首行 close = 真实收盘)。
    """
    if market is None:
        market = read_market(start, end, codes=codes or None)
    w = market.loc[:, [c for c in market if c in PRICE_COLUMNS]].copy()
    w["code"] = w["Stkcd"].astype(str).str.slice(0, 6)
    w["dt"] = pd.to_datetime(w["Trddt"])
    if end:
        w = w[w["dt"] <= end]
    w = w[w["dt"] >= start]
    if codes:
        w = w[w["code"].isin(codes)]
    for c in ("Opnprc", "Hiprc", "Loprc", "Clsprc", "PreClosePrice",
              "Dretwd", "Dnshrtrd", "Dnvaltrd"):
        w[c] = _num(w[c])
    w = w.sort_values(["code", "dt"])
    from .limit_status_rulings import apply_limit_status_rulings
    w = apply_limit_status_rulings(w)
    from .csmar_limit_guard import require_consistent_limits
    require_consistent_limits(w)
    g = w.groupby("code", sort=False)
    w["chain"] = g["Dretwd"].transform(lambda s: s.add(1).cumprod())
    w["close"] = g["PreClosePrice"].transform(lambda s: s.iloc[0]) * w["chain"]
    # All four prices must share the same day's adjustment factor.  Dividing
    # by yesterday's close scales OHLC a second time by the daily return and
    # can put the adjusted close outside the adjusted high/low range.
    rel = lambda col: w[col] / w["Clsprc"].where(w["Clsprc"] > 0)
    w["open"] = w["close"] * rel("Opnprc")
    w["high"] = w["close"] * rel("Hiprc")
    w["low"] = w["close"] * rel("Loprc")
    w["volume"] = w["Dnshrtrd"]
    w["amount"] = w["Dnvaltrd"]

    def piv(col):
        return w.pivot_table(index="dt", columns="code", values=col,
                             aggfunc="last").sort_index()

    fields = ["close", "open", "high", "low", "volume", "amount"]
    wide = {f: piv(f) for f in fields}
    all_dates = sorted(set().union(*[set(v.index) for v in wide.values()]))
    aligned = {f: v.reindex(all_dates) for f, v in wide.items()}
    for v in aligned.values():
        v.index = pd.DatetimeIndex(v.index)
    row_exists = w[["dt", "code"]].assign(_e=1).pivot_table(
        index="dt", columns="code", values="_e", aggfunc="max"
    ).notna().reindex(all_dates).fillna(False)
    # P0-1 修复(2026-10-16 独立复验): concat 的 keys 已给出正确 (字段,代码) 标签。
    # 旧实现先 .sort_index(axis=1) 把块序排成字母序(amount<close<high<low<open<volume),
    # 再按 fields 顺序按位置重贴标签 → 字段身份错位(close 位实际装 amount 等),
    # 消费方会把成交金额当收盘价。现改为: 不做破坏块序的排序;逐字段与独立源表
    # 逐格值校验, 不一致即拒载(fail-loud); 校验通过后才整体排序(标签随值同动)。
    panel = pd.concat(aligned.values(), axis=1, keys=fields)
    for f in fields:
        src = aligned[f]
        blk = panel[f]
        if not blk.reindex(index=src.index, columns=src.columns).equals(src):
            raise RuntimeError(
                f"panel字段身份校验失败: 字段 {f} 的宽表块与独立源表逐格不一致, 拒绝装载")
    panel = panel.sort_index(axis=1)

    qrows, excluded = _quality_screen(aligned["close"])
    meta = {"source": "csmar/TRD_Dalyr", "rows": int(len(w)),
            "limit_status_rulings_applied": w.attrs.get("limit_status_rulings_applied", []),
            "codes": int(aligned["close"].shape[1]),
            "start": str(all_dates[0].date()), "end": str(all_dates[-1].date()),
            "price_semantics": "Dretwd-chain derived; ret==CSMAR Dretwd exact"}
    bundle = PanelBundle(
        panel=panel, close=aligned["close"], open_=aligned["open"],
        high=aligned["high"], low=aligned["low"], volume=aligned["volume"],
        amount=aligned["amount"],
        codes=[q.code for q in qrows if not q.excluded], excluded=excluded,
        quality=_quality_report_payload(qrows, aligned, meta), meta=meta)
    bundle.row_exists = row_exists
    # 执行约束附加进 meta (拒单用): ST / 一字涨停 / 一字跌停
    ls = pd.to_numeric(w["LimitStatus"], errors="coerce")
    ts = _num(w["Trdsta"])
    w["_st"] = ts.isin([2, 3, 5, 6, 8, 9, 11, 12]).astype(float)
    w["_lu_stuck"] = ((ls == 1) & (w["Hiprc"] == w["Loprc"])).astype(float)
    w["_ld_stuck"] = ((ls == -1) & (w["Hiprc"] == w["Loprc"])).astype(float)
    bundle.meta["exec_flags_panels"] = {k: piv(k) for k in ("_st", "_lu_stuck", "_ld_stuck")}
    if attach_universe:
        # A standalone price query can predate index inception. Never assign
        # membership to those sessions or contaminate another pool's request.
        dates = bundle.close.index
        live = dates[dates >= pd.Timestamp("2014-10-17")]
        if len(live):
            mask = universe_mask_from_events(live, bundle.close.columns)
            bundle.universe_mask = mask.reindex(dates, fill_value=False)
            if len(live) < len(dates):
                bundle.universe_mask.attrs["universe_coverage"].update(
                    status="PARTIAL_PRELAUNCH",membership_complete=False)
        else:
            bundle.universe_mask = pd.DataFrame(False,index=dates,columns=bundle.close.columns)
            bundle.universe_mask.attrs["universe_coverage"] = dict(status="PRELAUNCH",membership_complete=False)
        bundle.universe_type = "point_in_time"
    return bundle


def _quality_screen(close: pd.DataFrame):
    """与 panel_loader 同阈值的最小质检 (缺口率/日收益越界)。"""
    idx = close.index
    n_cal = len(idx)
    rows = []
    ret = close.pct_change()
    for code in close.columns:
        s = close[code]
        q = StockQuality(code=code)
        q.n_days = int(s.notna().sum())
        nz = s.dropna()
        if len(nz) >= 2:
            span = idx.get_loc(nz.index[-1]) - idx.get_loc(nz.index[0]) + 1
            q.gap_rate = 1.0 - len(nz) / max(1, span)
        r = ret[code].dropna()
        q.max_abs_ret = float(r.abs().max()) if len(r) else 0.0
        q.n_jumps = int((r.abs() > JUMP_THRESHOLD).sum())
        if q.n_days < MIN_TRADING_DAYS and n_cal > 250:
            q.excluded, q.reason = True, f"trading_days<{MIN_TRADING_DAYS}"
        elif q.gap_rate > MAX_GAP_RATE:
            q.excluded, q.reason = True, f"gap_rate>{MAX_GAP_RATE}"
        elif q.n_jumps > MAX_LIMIT_JUMP_COUNT:
            q.excluded, q.reason = True, f"jumps>{MAX_LIMIT_JUMP_COUNT}(疑似脏复权)"
        rows.append(q)
    return rows, [q for q in rows if q.excluded]


def universe_mask_from_events(dates: pd.DatetimeIndex, codes,
                              index_code: str = "000852", *, snapshot=None, pit_version=None) -> pd.DataFrame:
    """快照与双向取样事件 → 逐日成员 mask；完整性见 attrs.universe_coverage。

    index_code: 000852 中证1000(主池) | 000300 沪深300 | 000510 中证A500。
    """
    if pit_version is None:
        pit_version = LEGACY if snapshot is not None else CURRENT
    check_version(pit_version)
    if pit_version == CURRENT:
        if snapshot is not None:
            raise ValueError("legacy seed cannot override pinned membership")
        return daily_mask(dates, codes, index_code)
    raw = _load_table("IDX_Samples")
    normalized_code = str(index_code).zfill(6)
    index_codes = raw["Indexcd"].astype(str).str.zfill(6)
    ev = raw[index_codes == normalized_code].copy()
    if ev.empty:
        available = sorted(index_codes.dropna().unique().tolist())
        raise ValueError(
            "IDX_Samples 不含请求的指数成分事件: "
            f"index_code={normalized_code}; available={available}"
        )
    from .historical_acceptance_policy import apply_index_policy
    ev, _ = apply_index_policy(ev, _load_table("AF_Co"))
    source_policy = ev.attrs["historical_acceptance_policy"]
    ev["Chgsmp04"] = pd.to_numeric(ev["Chgsmp04"], errors="coerce").astype("Int64")
    ev["dt"] = pd.to_datetime(ev["Chgsmp01"])
    ev["code"] = ev["Chgsmp02"].astype(str).str.extract(r"(\d{6})")[0]
    ev = ev.dropna(subset=["code"]).sort_values(["code", "dt"])
    from .universe_coverage import load_snapshot, replay_membership
    if snapshot is None:
        snapshot = load_snapshot(CSMAR_DIR / "universe_snapshots", normalized_code,
                                 pd.DatetimeIndex(dates)[0])
    if codes is None:
        codes = sorted(set(ev["code"]) | set(snapshot["members"] if snapshot else []))
    if normalized_code == "000852" and snapshot is not None and pd.Timestamp(snapshot["effective_date"]) < pd.Timestamp("2014-10-17"):
        raise ValueError("中证1000 发布前快照不允许作为正式成分种子")
    result = replay_membership(dates, codes, ev, normalized_code, snapshot)
    result.attrs["universe_coverage"]["source_policy"] = source_policy
    if source_policy["exclusions"]["unknown_listing_rows_retained"] or source_policy["exclusions"]["unknown_dates_rows_retained"]:
        result.attrs["universe_coverage"]["historical_publication_verified"] = False
        if result.attrs["universe_coverage"]["status"] == "COMPLETE_SOURCE_BOUND":
            result.attrs["universe_coverage"]["status"] = "COMPLETE_RECONSTRUCTED"
    return result


# ---------------------------------------------------------------------------
# 财务面板: 生效日 = min(实际披露日, DeclareDate)
# ---------------------------------------------------------------------------

def _asof_ffill(long: pd.DataFrame, dates: pd.DatetimeIndex,
                code_list: list[str]) -> pd.DataFrame:
    """[code, eff, value] 长表 → (dates × code) asof 向后合并宽表 (全向量化)。

    铁律: t 日只用 eff<=t 最近值; 首条前 NaN; 不伪造。
    """
    idx = pd.MultiIndex.from_frame(long[["code", "eff"]])
    vals = pd.Series(long["value"].values, index=idx).sort_index()
    dup = vals.index.duplicated()
    vals = vals[~dup]
    out = {}
    dv = dates.values
    for code, g in vals.groupby(level=0):
        vdates = g.index.get_level_values(1).values.astype("datetime64[ns]")
        v = g.values.astype("float64")
        pos = np.searchsorted(vdates, dv, side="right") - 1
        col = np.where(pos < 0, np.nan, v[np.clip(pos, 0, len(v) - 1)])
        out[code] = col
    mat = np.full((len(dates), len(code_list)), np.nan)
    for j, c in enumerate(code_list):
        if c in out:
            mat[:, j] = out[c]
    return pd.DataFrame(mat, index=dates, columns=code_list, dtype="float32")


def _prev_quarter(rp: pd.Timestamp) -> pd.Timestamp:
    """报告期上一季 (A 股季末固定): 12-31→09-30→06-30→03-31→上年 12-31。"""
    m = rp.month
    if m == 12:
        return rp.replace(month=9, day=30)
    if m == 9:
        return rp.replace(month=6, day=30)
    if m == 6:
        return rp.replace(month=3, day=31)
    return rp.replace(year=rp.year - 1, month=12, day=31)


_WIN_CACHE: dict = {}


def _window_keys(latest64):
    """latest → (4季窗口 ns 键, 各季前一季 ns 键)。全局缓存 (rp 全集很小)。"""
    k = _WIN_CACHE.get(latest64)
    if k is None:
        p = pd.Period(latest64, freq="Q")
        keys, prevs, is_q1 = [], [], []
        for i in range(4):
            q = p - i
            # to_timestamp 默认 how="start" → 须 end + normalize 到季末 00:00
            keys.append(np.datetime64(q.to_timestamp(how="end").normalize(), "ns"))
            prevs.append(np.datetime64((q - 1).to_timestamp(how="end").normalize(),
                                       "ns"))
            is_q1.append(q.quarter == 1)   # month 是季末月 (3/6/9/12), 勿比 1
        k = (tuple(keys), tuple(prevs), tuple(is_q1))
        _WIN_CACHE[latest64] = k
    return k


def _window_ttm(state: dict, latest64) -> float:
    """TTM(latest) 手算 = Σ单季(latest..往前4季)。

    单季规则与 field_semantics.single_quarter_from_ytd 逐位等价 (有对拍测试):
      Q1 (03-31) → YTD 直接值; 否则 → YTD(rp) - YTD(prev_q), prev_q 缺 → 断季 NaN;
      任一季 NaN → TTM NaN (不满 4 季不冒充, min_periods=4 语义)。
    state 键 = np.datetime64[ns]。
    """
    keys, prevs, is_q1 = _window_keys(latest64)
    total = 0.0
    for key, pkey, q1 in zip(keys, prevs, is_q1):
        if q1:                                              # Q1 (03-31) 直接
            if key not in state:
                return float("nan")
            v = state[key]
        else:
            if key not in state or pkey not in state:
                return float("nan")                         # 断季/缺前季
            v = state[key] - state[pkey]
        if not np.isfinite(v):
            return float("nan")                             # 不满 4 季不冒充
        total += v
    return float(total)


def _asof_flow_ttm(long: pd.DataFrame, dates: pd.DatetimeIndex,
                   code_list: list[str]) -> pd.DataFrame:
    """flow 长表 (版本链后) → TTM 事件链 as-of 面板 (字段语义 v1 用例4/5)。

    事件语义: 按 eff 推进该 code 的 rp→YTD state (更正覆盖旧值); 每事件后
    若被更新 rp 落在 TTM(latest) 的依赖窗 (最新报告期往前 4 季 + 1 季差分腿,
    保守 458 天) 内 → 手算重算 TTM(最新报告期) 挂该 eff; 窗口外事件复用上一
    读数 (不影响 TTM)。不满 4 季 → NaN (显式)。更正公告日触发重算 → 修订前后
    读数变化可复现 (用例6, 挂公告日无前视)。
    """
    rows = []
    for code, g in long.groupby("code", sort=False):
        g = g.sort_values("eff", kind="mergesort")
        state: dict = {}
        latest = None
        ttm_latest = np.nan
        for eff, rp, val in zip(g["eff"].to_numpy(), g["rp"].to_numpy(),
                                g["value"].to_numpy()):
            state[rp] = float(val)
            if latest is None or rp > latest:
                latest = rp
            if rp >= latest - np.timedelta64(458, "D"):   # 依赖窗内才重算
                ttm_latest = _window_ttm(state, latest)
            rows.append((code, eff, ttm_latest))
    return _asof_ffill(pd.DataFrame(rows, columns=["code", "eff", "value"])
                       .drop_duplicates(["code","eff"], keep="last"), dates, code_list)


def _asof_annual_lag(long: pd.DataFrame, dates: pd.DatetimeIndex,
                     code_list: list[str]) -> pd.DataFrame:
    """equity 长表 → Equity_{t-4Q} 面板 (roe_ttm 分母下腿, 报告期回看 4Q)。

    PIT: lag 值取截至当前事件 eff 的**可见版本** (state 同步推进, 不读未来版本)。
    lag_rp = 最新报告期 - 1 年 (A 股季末固定, 与"同季上年同期"等价)。
    """
    rows = []
    for code, g in long.groupby("code", sort=False):
        g = g.sort_values("eff", kind="mergesort")
        state: dict = {}
        for eff, rp, val in zip(g["eff"].to_numpy(), g["rp"].to_numpy(),
                                g["value"].to_numpy()):
            rp = pd.Timestamp(rp)
            state[rp] = float(val)
            latest = max(state)
            lag_val = state.get(latest - pd.DateOffset(years=1), np.nan)
            rows.append((code, eff, lag_val))
    return _asof_ffill(pd.DataFrame(rows, columns=["code", "eff", "value"])
                       .drop_duplicates(["code","eff"], keep="last"), dates, code_list)


def _normalize_rp(rp: pd.Series) -> pd.Series:
    """CSMAR Accper 年报错位编码规范化 (P1 用例6-7 前置, 2026-10-07).

    实测 (FS_Comins/Combas/Comscfd 同构): rp 季报 03-31/06-30/09-30 + 年报双编码
    12-31 与 01-01。01-01 行值 = 上年年报 (corr=0.9998, 94.4% 精确相等), 其
    DeclareDate 全缺 -> 旧口径 eff=NaT 整行丢弃, 无 12-31 首披的股票 (21.6%)
    年报全缺。规范化: YYYY-01-01 -> (YYYY-1)-12-31, 与期末编码合流。
    三财务表统一; FIN_PreDisclosure 天然期末编码不动。
    """
    md = rp.dt.strftime("%m-%d")
    out = rp.copy()
    j = md == "01-01"
    if j.any():
        out.loc[j] = pd.to_datetime({
            "year": rp[j].dt.year - 1, "month": 12, "day": 31})
    return out


# ROA 分子用合并净利润（含少数股东损益），区别于公开的归母净利润 net_profit。
_ROA_NET_INCOME = "_roa_net_income"
_ROA_NET_INCOME_SOURCE = ("FS_Comins", "B002000000")
ROA_RAW_FIELDS = "FS_Comins.B002000000 + FS_Combas.A001000000"
ROA_RULE = (
    "Typrep=A；合并净利润四个单季合计 / 最近利润报告期及上年同季期末总资产的平均值；"
    "分子分母按报告期匹配；首披及更正分别按各自可见日期生效；输入不足或资产非正时缺失"
)


def _asof_roa(profit_events, asset_events, dates, code_list):
    """Advance both statement version chains before calculating each day's ROA."""
    events = pd.concat(
        [profit_events.assign(is_profit=True), asset_events.assign(is_profit=False)],
        ignore_index=True,
    ).sort_values("eff", kind="stable")
    rows = []
    for code, group in events.groupby("code", sort=False):
        profits, assets = {}, {}
        latest = None
        for day, daily in group.groupby("eff", sort=False):
            for period, value, is_profit in zip(
                daily["rp"].to_numpy(dtype="datetime64[ns]"),
                daily["value"].to_numpy(),
                daily["is_profit"].to_numpy(),
            ):
                if is_profit:
                    profits[period] = value
                    latest = period if latest is None else max(latest, period)
                else:
                    assets[period] = value
            if latest is None:
                continue
            _, previous_quarters, _ = _window_keys(latest)
            current = assets.get(latest, np.nan)
            prior = assets.get(previous_quarters[-1], np.nan)
            roa = np.nan
            if np.isfinite(current) and current > 0 and np.isfinite(prior) and prior > 0:
                roa = _window_ttm(profits, latest) / (0.5 * current + 0.5 * prior)
            # Preserve NaN as an event when a new profit period lacks matched assets.
            rows.append((code, day, roa))
    return _asof_ffill(pd.DataFrame(rows, columns=["code", "eff", "value"]),
                       dates, code_list)


FIN_DEPENDENCIES = {
    "roa": {"total_assets", _ROA_NET_INCOME}, "roe": {"net_profit", "equity_parent"},
    "debt_ratio": {"total_liab", "total_assets"}, "gross_margin": {"revenue", "op_cost"},
    "bps": {"shares", "equity_parent"},
}


def _verified_balance_rows(frame, disclosures, rules):
    """Read the wide numeric signature only for the exact migration evidence."""
    from .financial_date_supplements import apply_date_supplements
    pairs = {(r["code"], r["source_Accper"]) for r in rules["rows"]}
    # Keep the normal validation path for empty rules or missing supplement rows.
    if not pairs:
        return apply_date_supplements("FS_Combas", frame, disclosures)
    years = [int(date[:4]) for _, date in pairs]
    def scope(data):
        return (pd.MultiIndex.from_frame(data[["Stkcd", "Accper"]]).isin(pairs)
                & data.Typrep.eq("A") & pd.to_numeric(data.IfCorrect, errors="coerce").eq(0))
    mask = scope(frame)
    if not mask.any():
        return apply_date_supplements("FS_Combas", frame, disclosures)
    evidence = _load_table("FS_Combas", min(years), max(years),
                           columns=set(frame.columns) | set(rules["numeric_fields"]),
                           codes={code for code, _ in pairs})
    evidence = evidence.loc[scope(evidence)].reset_index(drop=True)
    expected = frame.loc[mask].reset_index(drop=True)
    if not evidence.reindex(columns=expected.columns).equals(expected):
        raise ValueError("financial supplement source rows changed")
    verified = apply_date_supplements("FS_Combas", evidence, disclosures)
    out = frame.copy()
    out["_first_disclosure_supplement"] = pd.NaT
    out.loc[mask, "_first_disclosure_supplement"] = verified["_first_disclosure_supplement"].to_numpy()
    return out


def load_finance_panels_b(dates, codes, *, quarantine_invalid=False, pit_version=CURRENT, fields=None):
    """CSMAR 原生三表 → as-of 财务宽面板 + meta (PIT 版本链, 2026-10-07)。

    版本链 (字段语义 v1 用例1/2/3/6/7): rp 规范化 _normalize_rp; 保留 IfCorrect>0
    更正行 (旧口径筛除=版本链缺失): 首披 eff=min(Actudt,Declare), 更正行 eff=自身
    DeclareDate (更正公告日起读修订值, 首披日对更正行不可见否则前视); Declare 缺
    的更正行丢弃 (显式缺失)。规范化行 vs 期末原生行同键 -> 原生优先。同 eff 多
    版本 -> 取 IfCorrect 大者 (asof 读最新)。
    """
    check_version(pit_version)
    dates = pd.DatetimeIndex(dates)
    code_list = [str(c).zfill(6) for c in codes]
    if dates.empty or dates.hasnans:
        raise ValueError('financial PIT requires nonempty valid dates')
    from .financial_temporal_guard import (validate_events, FinancialTemporalError,
        VERSION as temporal_version, policy_hash as temporal_hash)
    incidents = []
    # 预披露表须读全历史: as-of 前向填充依赖窗口起点之前已披露的报告,
    # 按年份裁剪会改变面板读数 (与行情按日精确裁剪不同, 禁止在此裁剪)。
    requested = set(fields) if fields is not None else set(FIN_CSMAR_FIELDS) | set(FIN_DEPENDENCIES)
    if requested - FIN_CSMAR_FIELDS.keys() - FIN_DEPENDENCIES.keys():
        raise KeyError("unregistered finance field")
    required = set().union(*(FIN_DEPENDENCIES.get(f, {f}) for f in requested))
    projected = fields is not None and pit_version == CURRENT
    read_args = {}
    if projected:
        from .financial_date_supplements import REGISTRY
        supplements = json.loads(REGISTRY.read_bytes())
        aliases = {r["old_code"] for r in supplements["rows"]}
        read_args = dict(columns={"Accper", "Stkcd", "Actudt"}, codes=set(code_list) | aliases)
    p = _load_table("FIN_PreDisclosure", **read_args)
    p["rp"] = pd.to_datetime(p["Accper"], errors="coerce")
    p["eff"] = pd.to_datetime(p["Actudt"], errors="coerce")
    p["code"] = p["Stkcd"].astype(str).str.slice(0, 6)

    cache: dict[str, pd.DataFrame] = {}
    from .financial_date_supplements import apply_date_supplements, registry_hash as financial_supplement_hash
    for tbl in set(t for (t, _c) in FIN_CSMAR_FIELDS.values()):
        # All registered source values participate in cross-field conflict quarantine.
        # Only materialize requested/dependency matrices after that guard.
        if projected:
            cols = {"Stkcd", "Typrep", "IfCorrect", "Accper", "DeclareDate"}
            cols.update(col for table, col in [*FIN_CSMAR_FIELDS.values(), _ROA_NET_INCOME_SOURCE]
                        if table == tbl)
            selected_codes = set(code_list)
            if tbl == "FS_Combas":
                selected_codes.update(r["code"] for r in supplements["rows"])
            read_args = dict(columns=cols, codes=selected_codes)
        t = _load_table(tbl, **read_args)
        if projected and tbl == "FS_Combas":
            t = _verified_balance_rows(t, p, supplements)
        else:
            t = apply_date_supplements(tbl, t, p)
        t["code"] = t["Stkcd"].astype(str).str.slice(0, 6)
        t["rp"] = pd.to_datetime(t["Accper"], errors="coerce")
        t["DeclareDate"] = pd.to_datetime(t["DeclareDate"], errors="coerce")
        t["Typrep"] = t["Typrep"].astype(str)
        t["IfCorrect"] = pd.to_numeric(t["IfCorrect"], errors="coerce")
        # rp 规范化 (01-01 年报错位) + origin: 0=规范化行 1=期末原生行
        _jan1 = t["rp"].dt.strftime("%m-%d") == "01-01"
        t["rp"] = _normalize_rp(t["rp"])
        t["origin"] = (_jan1 == False).astype(np.int8)
        cache[tbl] = t
    # 版本链后: IfCorrect>0 更正行已纳入 (旧口径=被筛掉的泄漏行, 语义反转)
    leak_cnt = {tbl: int((t["IfCorrect"] > 0).sum()) for tbl, t in cache.items()}

    # 披露日查询: (code, 报告期) → eff, 转 int64 日期键的合并查询。
    # 旧实现 disc.reindex(MultiIndex) 每字段重建 29 万行索引(24字段×2遍),
    # 实测占本函数 90%+ 耗时(156s); 键合并一次遍历 ~2s, 结果逐位等价。
    # 语义: 同 (code,rp) 多行取最早 Actudt (= groupby.min, 与旧实现一致)。
    EMPTY_I64 = np.iinfo(np.int64).max
    _EMPTY: dict = {}
    _pd_ = p.dropna(subset=["rp", "eff"])
    _rp_i = _pd_["rp"].values.astype("datetime64[ns]").astype("int64")
    _eff_i = _pd_["eff"].values.astype("datetime64[ns]").astype("int64")
    disc_map: dict[str, dict] = {}
    for c, rp_k, eff_k in zip(_pd_["code"].tolist(), _rp_i.tolist(), _eff_i.tolist()):
        m = disc_map.get(c)
        if m is None:
            m = disc_map[c] = {}
        old = m.get(rp_k)
        if old is None or eff_k < old:
            m[rp_k] = eff_k
    nat = np.iinfo(np.int64).min          # == datetime64('NaT') 的底层值
    out: dict[str, pd.DataFrame] = {}
    _equity_long: pd.DataFrame | None = None
    roa_events = {}
    source_fields = {**FIN_CSMAR_FIELDS, _ROA_NET_INCOME: _ROA_NET_INCOME_SOURCE}
    simultaneous = {}
    for fld, (tbl, col) in source_fields.items():
        t = cache[tbl]
        if col not in t.columns:
            if fld == _ROA_NET_INCOME or fld not in required:
                continue
            out[fld] = pd.DataFrame(np.nan, index=dates, columns=code_list,
                                    dtype="float32")
            continue
        if pit_version == CURRENT:
            t = t.loc[t.code.isin(code_list), ["code","rp","Typrep","IfCorrect","DeclareDate",
                                                "_first_disclosure_supplement","origin",col]]
        base = t[t["Typrep"] == "A"].copy()   # 版本链: 保留 IfCorrect>0 更正行
        # 同 (code,rp): 期末原生行优先, 规范化行 (01-01->上年12-31) 仅在原生缺失时用
        _has_nat = base.groupby(["code", "rp"])["origin"].transform("max")
        base = base[(base["origin"] == 1) | (_has_nat == 0)]
        base["value"] = pd.to_numeric(base[col], errors="coerce")
        if pit_version == CURRENT:
            base = base.loc[base.rp.dt.is_quarter_end].copy()
        else:
            base = base.dropna(subset=["value", "rp"])
        rp_i = base["rp"].values.astype("datetime64[ns]").astype("int64")
        de = base["DeclareDate"].values.astype("datetime64[ns]").astype("int64")
        dd = np.fromiter((disc_map.get(c, _EMPTY).get(k, EMPTY_I64)
                          for c, k in zip(base["code"].tolist(), rp_i.tolist())),
                         dtype=np.int64, count=len(base))
        # 首披: 缺一侧取另一侧, 两侧都缺 → NaT; 更正行: 仅自身 DeclareDate
        # (Actudt=首披日, 对更正行可见即前视 → 禁用; Declare 缺 → NaT 丢该版本)
        eff_first = np.minimum(np.where(dd == EMPTY_I64, EMPTY_I64, dd),
                               np.where(de == nat, EMPTY_I64, de))
        eff_corr = np.where(de == nat, EMPTY_I64, de)
        is_corr = base["IfCorrect"].fillna(0).to_numpy() > 0
        eff = np.where(is_corr, eff_corr, eff_first)
        supp = base['_first_disclosure_supplement'].values.astype('datetime64[ns]').astype('int64')
        base['_supplement_applied'] = (~is_corr) & (eff == EMPTY_I64) & (supp != nat)
        eff = np.where(base['_supplement_applied'], supp, eff)
        base["eff"] = pd.to_datetime(np.where(eff == EMPTY_I64, nat, eff),
                                     errors="coerce")
        base['_first_publication'] = pd.to_datetime(np.where(dd == EMPTY_I64, nat, dd))
        try:
            validate_events(base, table=tbl, field=fld, codes=code_list, end=dates.max())
        except FinancialTemporalError as exc:
            if not quarantine_invalid:
                raise
            incidents.extend(exc.violations)
            # The offline snapshot retains unaffected prefixes only. Drop all
            # later versions for impacted codes and blank their outputs below.
            cutoff = {}
            for item in exc.violations:
                key = item["code"]
                cutoff[key] = min(pd.Timestamp(item["effective_date"]),
                                  cutoff.get(key, pd.Timestamp.max))
            base = base[~base.eff.ge(base.code.map(cutoff))]
            validate_events(base, table=tbl, field=fld, codes=code_list, end=dates.max())
        if fld not in required:
            continue
        base = base.dropna(subset=["eff"])
        if pit_version == CURRENT:
            base = base.loc[base.eff.le(dates.max())].copy()
        base["_v"] = base["IfCorrect"].fillna(0).to_numpy()   # 同 eff tie-break
        # 同 (code,eff) 多版本 → 取 _v 大者 (keep last; mergesort 保持传入序)
        # Only a collision containing an applied code-migration supplement
        # needs latest-period precedence. Preserve established ordering for
        # all unrelated reports, including the profit/TTM version chain.
        migrated = base.groupby(["code", "eff"])["_supplement_applied"].transform("any")
        base['_migration_rp'] = base['rp'].where(migrated, pd.Timestamp('1900-01-01'))
        base = base.sort_values(["eff", "_migration_rp", "_v"], kind="mergesort")
        if "roa" in requested and fld in ("total_assets", _ROA_NET_INCOME):
            scope = base["code"].isin(code_list) & base["eff"].le(dates.max())
            scope &= base["rp"].dt.is_quarter_end
            # Different periods can be disclosed on the same day. ROA needs both.
            roa_events[fld] = base.loc[scope, ["code", "eff", "rp", "value"]].drop_duplicates(
                ["code", "eff", "rp"], keep="last")
            if fld == _ROA_NET_INCOME:
                continue
        if pit_version == LEGACY:
            base = base.drop_duplicates(["code", "eff"], keep="last")
        else:
            # Reduce versions within a period first. All periods on the
            # publication day must update the state before taking a reading.
            base = base.sort_values(["code","eff","rp","_v","value"], kind="stable", na_position="first")
            base = base.drop_duplicates(["code","eff","rp"], keep="last")
            simultaneous[fld] = int(base.duplicated(["code","eff"]).sum())
        # 流量字段 → TTM 事件链 (冻结公式 ttm_from_ytd); 时点字段 → as-of 直读。
        # (方案D 年化 hack 已删: TTM 取代线性年化, 2026-10-07 P1 用例4/5)
        if classify_field(fld) == "flow":
            out[fld] = _asof_flow_ttm(base, dates, code_list)
        else:
            # base 已在上游按 (eff,_v) 排序并按 (code,eff) 取最新版本
            point = base
            if pit_version == CURRENT:
                # A later correction to an older period updates the lag leg,
                # never the latest reported balance.
                point = base[base.rp.eq(base.groupby("code").rp.cummax())]
                point = point.drop_duplicates(["code","eff"],keep="last")
            out[fld] = _asof_ffill(point[["code", "eff", "value"]], dates, code_list)
        if fld == "equity_parent":
            _equity_long = base[["code", "eff", "rp", "value"]].copy()
    out_meta = {"restate_rows_by_table": leak_cnt,
                "financial_temporal_guard": temporal_version,
                "financial_temporal_guard_sha256": temporal_hash(),
                "financial_date_supplement_sha256": financial_supplement_hash(),
                "pit_rule": ("PIT版本链(2026-10-07): 首披 eff=min(Actudt,DeclareDate); "
                             "更正行 eff=自身DeclareDate(公告日起读修订值); "
                             "rp 01-01→上年12-31 规范化; 同键原生优先; Typrep=A"),
                "fields": sorted(FIN_CSMAR_FIELDS)}
    # ---- 派生比率字段 (方案 D, 用户裁定 2026-10-06) ----
    # 只对已 as-of 的原生面板做算术派生, 不引入任何外部数据;
    # 分母缺失或为 0 → NaN (数据缺失不伪造)。roe 走冻结公式 (TTM, 见下)。
    def _ratio(num: pd.DataFrame, den: pd.DataFrame) -> pd.DataFrame:
        return num.astype("float64").div(den.astype("float64").where(den != 0)) \
            .astype("float32")

    derived: dict[str, pd.DataFrame] = {}
    if {_ROA_NET_INCOME, "total_assets"} <= roa_events.keys():
        derived["roa"] = _asof_roa(
            roa_events[_ROA_NET_INCOME], roa_events["total_assets"], dates, code_list)
    elif "roa" in requested:
        derived["roa"] = pd.DataFrame(np.nan, index=dates, columns=code_list, dtype="float32")
    if "roe" in requested and out.get("net_profit") is not None and "equity_parent" in out \
            and _equity_long is not None:
        # 冻结公式 (field_semantics.roe_ttm): NetProfit_TTM / ((Eq_t + Eq_{t-4Q})/2)
        # Eq_{t-4Q} 报告期回看、按事件 eff 的 PIT 可见版本 (_asof_annual_lag)。
        derived["roe"] = roe_ttm(out["net_profit"], out["equity_parent"],
                                 _asof_annual_lag(_equity_long, dates, code_list))
    if "debt_ratio" in requested and "total_liab" in out and "total_assets" in out:
        derived["debt_ratio"] = _ratio(out["total_liab"], out["total_assets"])
    if "gross_margin" in requested and "revenue" in out and "op_cost" in out:
        derived["gross_margin"] = _ratio(out["revenue"].sub(out["op_cost"]),
                                         out["revenue"])
    if "bps" in requested and "equity_parent" in out and "shares" in out:
        derived["bps"] = _ratio(out["equity_parent"], out["shares"])
    out.update(derived)
    out = {k: v for k, v in out.items() if k in requested}
    if quarantine_invalid:
        out_meta["blocked_financial_versions"] = incidents
        for item in incidents:
            for frame in out.values():
                frame.loc[dates >= pd.Timestamp(item["effective_date"]), item["code"]] = np.nan
    out_meta["fields"] = sorted(out)
    out_meta["derived_fields"] = {
        "roa": f"{ROA_RAW_FIELDS}；{ROA_RULE}",
        "roe": "归母净利润TTM(单季差分+4季滚动) ÷ ((Equity_t + Equity_{t-4Q})/2) 冻结公式",
        "debt_ratio": "总负债 ÷ 总资产",
        "gross_margin": "(营业总收入 − 营业成本) ÷ 营业总收入",
        "bps": "归母权益 ÷ 实收资本(股本)",
    }
    if pit_version == CURRENT:
        out_meta.update(source_version=CURRENT, simultaneous_periods=simultaneous,
                        invalid_policy="quarantine" if quarantine_invalid else "strict",
                        pit_rule="按报告期推进版本链，首披取实际披露与报表公告较早日，更正行按自身公告日生效，同日多期全部入账")
    if projected:
        out_meta["restate_scope"] = "selected securities and supplement identities"
        out_meta["derived_fields"] = {k:v for k,v in out_meta["derived_fields"].items() if k in out}
    return out, out_meta


# ---------------------------------------------------------------------------
# 估值/规模面板 (TRD_Dalyr 原生; pe/pb 等 CSMAR 无表 → 不提供)
# ---------------------------------------------------------------------------

def load_value_panels_b(dates, codes, *, market=None, fields=("total_mv","float_mv")) -> dict[str, pd.DataFrame]:
    """总/流通市值 — 语义实证 (2026-09-14 判决性锚, 勿凭记忆改回):

    · Dsmvtll = **总市值**, Dsmvosd = **流通市值** (2022-06-30 全市场 4,892 只:
      Dsmvtll/Dsmvosd 中位数 1.110, 72.5% 严格 >1; 600519 收价×总股本 = Dsmvtll 实锚)。
    · 单位 = **千元**。截面 rank 类因子尺度不变, 但语义不可错。
    """
    dates = pd.DatetimeIndex(dates)
    year_lo = int(dates[0].year) if len(dates) else None
    year_hi = int(dates[-1].year) if len(dates) else None
    mapping = {"total_mv":"Dsmvtll", "float_mv":"Dsmvosd"}
    columns = ["Stkcd", "Trddt", *(mapping[k] for k in fields)]
    if market is None:
        market = _load_table("TRD_Dalyr", year_lo=year_lo, year_hi=year_hi, columns=columns,
                             codes=[str(c).zfill(6) for c in codes],
                             start=dates.min() if len(dates) else None, end=dates.max() if len(dates) else None)
    w = market[columns].copy()
    w["code"] = w["Stkcd"].astype(str).str.slice(0, 6)
    w["dt"] = pd.to_datetime(w["Trddt"])
    out = {}
    for fld in fields:
        col = mapping[fld]
        w[col] = _num(w[col])
        wide = w.pivot_table(index="dt", columns="code", values=col, aggfunc="last")
        out[fld] = wide.reindex(index=dates,
                                columns=[str(c).zfill(6) for c in codes]).astype("float32")
    return out


# ---------------------------------------------------------------------------
# 预期面板 (AF_Forecast, 2018-09 起)
# ---------------------------------------------------------------------------

def load_estimate_panels_b(dates, codes) -> dict[str, pd.DataFrame]:
    from .forecast_dates import read, panels
    frame, fingerprint = read(Path(CSMAR_DIR) / "AF_Forecast")
    result = panels(frame, dates, codes)
    for values in result.values():
        values.attrs["forecast_sha256"] = fingerprint
    return result


# ---------------------------------------------------------------------------
# 退市事件 / 指数行情
# ---------------------------------------------------------------------------

def delist_events_b(codes) -> dict:
    """SPT_LTDSTACHG '终止上市' → {code: 最早生效终止日}。只收已生效事件。"""
    ev = _load_table("SPT_LTDSTACHG", columns={"Stkcd", "Stkstatac", "Execudt"})
    ev["code"] = ev["Stkcd"].astype(str).str.slice(0, 6)
    de = ev[ev["Stkstatac"].astype(str).str.contains("终止上市", na=False)].copy()
    de["dt"] = pd.to_datetime(de["Execudt"], errors="coerce")
    de = de.dropna(subset=["dt"]).sort_values("dt")
    want = {str(c).zfill(6) for c in codes}
    out: dict = {}
    for _, row in de.iterrows():
        c = row["code"]
        if c in want and c not in out:
            out[c] = str(row["dt"].date())
    return out


def load_index_close_b(indexcd: str = "000852", dates=None) -> pd.Series:
    """指数收盘序列 ← IDX_Idxtrd (Idxtrd01=日期, 05=收盘)。"""
    t = _load_table("IDX_Idxtrd")
    t = t[t["Indexcd"].astype(str).str.slice(0, 6) == indexcd].copy()
    t["dt"] = pd.to_datetime(t["Idxtrd01"], errors="coerce")
    s = pd.Series(pd.to_numeric(t["Idxtrd05"], errors="coerce").values,
                  index=t["dt"].values).sort_index()
    s = s[~s.index.duplicated(keep="last")].dropna()
    if dates is not None:
        s = s.reindex(pd.DatetimeIndex(dates)).ffill()
    s.name = indexcd
    return s


# ---------------------------------------------------------------------------
# 消费方契约入口: load_csmar_bundle (与已删 load_akshare_bundle 同构)
# ---------------------------------------------------------------------------

_UNIVERSE_INDEX = {"zz1000": "000852", "hs300": "000300",
                   "a500": "000510", "all": "ALL"}
_UNIVERSE_LABEL = {"zz1000": "中证1000", "hs300": "沪深300",
                   "a500": "中证A500", "all": "全市场"}
# 中证A500 于 2024-09-23、中证1000 于 2014-10-17 正式发布。发布前回溯样本
# 但这些记录不能冒充当时可获得的 PIT 成分，因此生产回测从发布日期起算。
_UNIVERSE_LIVE_START = {"a500": pd.Timestamp("2024-09-23"), "zz1000": pd.Timestamp("2014-10-17")}


def load_csmar_bundle(start_date: str = "20150101", end_date: str = "",
                     universe: str = "zz1000", *, pit_version=CURRENT) -> tuple:
    """CSMAR 面板装载 (工作台/对话 CLI 统一入口)。

    返回与旧 build_panel 链一致的三元组:
      bundle: PanelBundle (universe_type=point_in_time, 估值/预期/财务已挂载)
      panel:  MultiIndex(field, code) 宽表 (仅通过质检的股票)
      info:   {stocks, days, start, end, source, universe, excluded, ...}

    universe: zz1000(默认, 中证1000 真PIT) | hs300 | a500 | all。
    a500 在 2024-09-23、zz1000 在 2014-10-17 前的回溯成分不进入生产回测。
    start_date/end_date: yyyymmdd 或 ISO; 面板硬截断见 orchestrator 时间轴。
    """
    from .value_loader import attach_panels

    check_version(pit_version)
    if universe not in _UNIVERSE_INDEX:
        raise ValueError(
            f"不支持的 CSMAR 股票池: {universe!r}; "
            f"可选={list(_UNIVERSE_INDEX)}"
        )
    requested_sd = pd.to_datetime(start_date or "2015-01-01")
    live_start = _UNIVERSE_LIVE_START.get(universe)
    sd = max(requested_sd, live_start) if live_start is not None else requested_sd
    ed = pd.to_datetime(end_date) if end_date else None
    if ed is not None and ed < sd:
        raise ValueError(
            f"{_UNIVERSE_LABEL[universe]} 有效回测起点为 {sd.date()}, "
            f"但 end_date={ed.date()} 早于该日期"
        )
    market = read_market(sd, ed, {"Dsmvtll", "Dsmvosd"})
    bundle = load_price_bundle(
        market=market, start=sd.strftime("%Y-%m-%d"),
        end=ed.strftime("%Y-%m-%d") if ed is not None else None, attach_universe=False)

    # 宇宙裁剪: 曾在池内的票 (全市场 pivot → ~1.4k 票截面, 与旧 zz1000_pit 同量级)
    if universe != "all":
        indexcd = _UNIVERSE_INDEX.get(universe, universe)
        bundle.universe_mask = universe_mask_from_events(
            bundle.close.index, bundle.close.columns, index_code=indexcd, pit_version=pit_version)
        if pit_version == CURRENT and not bundle.universe_mask.attrs["universe_coverage"]["membership_complete"]:
            raise ValueError("market columns do not cover historical index")
        bundle.universe_type = "point_in_time"
        in_pool = [c for c in bundle.close.columns
                   if bool(bundle.universe_mask[c].any())]
        if not in_pool:
            raise ValueError(
                f"{_UNIVERSE_LABEL[universe]}({indexcd}) 在 "
                f"{sd.date()} 至 {(ed.date() if ed is not None else '数据末日')} "
                "没有可用成分；请检查 IDX_Samples 覆盖与日期范围"
            )
        bundle.close = bundle.close[in_pool]
        for f in ("open_", "high", "low", "volume", "amount"):
            setattr(bundle, f, getattr(bundle, f)[in_pool])
        if bundle.row_exists is not None:
            bundle.row_exists = bundle.row_exists[in_pool]
        bundle.universe_mask = bundle.universe_mask[in_pool]
        bundle.codes = [c for c in bundle.codes if c in in_pool]
        if not bundle.codes:
            raise ValueError(
                f"{_UNIVERSE_LABEL[universe]}({indexcd}) 成分经行情质检后为 0 只，"
                "无法进行因子回测"
            )
        keep = bundle.panel.columns.get_level_values(1).isin(in_pool)
        bundle.panel = bundle.panel.loc[:, keep]
        bundle.panel.columns = bundle.panel.columns.remove_unused_levels()
        # 消费方据此决定是否启用逐日 PIT mask。首日状态算一个快照，后续只在
        # 至少一只成分状态变化的日期递增；不能让真 PIT 面板因缺元数据被降级。
        mask_changes = bundle.universe_mask.ne(
            bundle.universe_mask.shift(1)).any(axis=1)
        bundle.meta["universe_pit_n_snapshots"] = int(mask_changes.sum())

    else:
        bundle.universe_mask = pd.DataFrame(True,index=bundle.close.index,columns=bundle.close.columns)
        bundle.universe_type = "all_market_daily"
    dates = bundle.panel.index
    code_list = list(bundle.codes)
    n = attach_panels(bundle, load_value_panels_b(dates, code_list, market=market))
    del market
    est = load_estimate_panels_b(dates, code_list)
    n += attach_panels(bundle, {k: v for k, v in est.items()
                                if k in ("eps_fwd", "rpt_cnt_3m")})
    fin, fin_meta = load_finance_panels_b(dates, code_list, pit_version=pit_version,
                                         fields=set(FIN_CSMAR_FIELDS) | set(FIN_DEPENDENCIES))
    n += attach_panels(bundle, fin)
    panel = bundle.panel.loc[:, (slice(None), bundle.codes)]

    idx = bundle.close.index
    info = {
        "source_version": pit_version,
        "roster_sha256": bundle.universe_mask.attrs.get("universe_coverage",{}).get("roster_sha256"),
        "stocks": len(bundle.codes),
        "days": len(idx),
        "start": str(pd.Timestamp(idx[0]).date()) if len(idx) else "",
        "end": str(pd.Timestamp(idx[-1]).date()) if len(idx) else "",
        "source": (f"CSMAR data_csmar/TRD_Dalyr({_UNIVERSE_LABEL[universe]}, "
                   "真PIT成分)"),
        "universe": universe,
        "universe_name": _UNIVERSE_LABEL[universe],
        "universe_index_code": _UNIVERSE_INDEX[universe],
        "requested_start": str(requested_sd.date()),
        "effective_start": str(sd.date()),
        "universe_official_launch": (str(live_start.date())
                                     if live_start is not None else ""),
        "prelaunch_backfill_excluded": bool(live_start is not None
                                             and requested_sd < live_start),
        "excluded": len(bundle.excluded),
        "failed_fetch": 0,
        "universe_type": getattr(bundle, "universe_type", ""),
        "universe_pit_n_snapshots": int(
            (bundle.meta or {}).get("universe_pit_n_snapshots") or 0),
        "csmar_anchor": csmar_data_anchor(),
    }
    bundle.meta.update({
        "data_source": "csmar/data_csmar (27 个 CSMAR zip; 用户裁定 2026-09-13)",
        "panels_attached": n,
        "universe_name": _UNIVERSE_LABEL[universe],
        "universe_index_code": _UNIVERSE_INDEX[universe],
        "requested_start": str(requested_sd.date()),
        "effective_start": str(sd.date()),
        "universe_official_launch": (str(live_start.date())
                                     if live_start is not None else ""),
        "prelaunch_backfill_excluded": bool(live_start is not None
                                             and requested_sd < live_start),
        "finance_pit_rule": fin_meta.get("pit_rule", ""),
        "restate_rows_by_table": fin_meta.get("restate_rows_by_table", {}),
        "csmar_gaps": {
            "longhubang": "无 CSMAR 龙虎榜表 → 该因子族禁挖",
            "rating_num": "AF_Forecast 无评级字段 → 不提供(禁伪造代理)",
            "estimate_pre_2018_09": "分析师预测首行 2018-09-12",
            "margin_pre_2012": "融资融券最早 2012-01-04",
            "pe_pb_ps": "CSMAR 导出无估值比表 → 不提供",
            "listdt": "AF_Co.Listdt 全空 → 上市年龄用 TRD_Dalyr 首交易日代理",
        },
    })
    return bundle, panel, info
