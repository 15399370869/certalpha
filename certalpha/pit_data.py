# -*- coding: utf-8 -*-
"""统一 Point-in-Time 数据层。

业务代码只应调用 :func:`get_panel`，不应自行拼接 ``data_csmar`` 或
``panel_train/*.parquet``。本模块把历史股票池、交易状态、财务公告/更正版本、
行业版本、复权口径、交易日历和字段血缘绑定到同一个查询结果。

缺证据时保留缺失或直接拒绝，不用当前状态倒填历史。``before_open`` 会把
收盘后才完整可得的字段滞后一交易日；``after_close`` / ``next_open`` 允许在
t 日收盘后形成供下一交易环节使用的信号。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from . import csmar_loader as _csmar
from .exclusions import parse_exclusions, filter_events, mask_panel
from .pit_sources import CURRENT, LEGACY, check_version
from .factor_contract import CSMAR_DERIVED_FIELDS
from .industry_pit import (DEFAULT_CLASSIFICATION, INDUSTRY_PIT_VERSION,
                           load_industry_class)

LEGACY_DATA_VERSION = "pit-data-v1.13-dated-security-identity"
PIT_DATA_VERSION = "pit-data-v2.0-periods-roster"
PIT_CONTRACT_VERSION = "pit-field-contract-v5"
CORPORATE_ACTION_POLICY_REGISTRY = (
    Path(__file__).resolve().parents[1]
    / "docs" / "evidence" / "corporate_action_rounding_v1" / "policy_registry.json"
)


@dataclass(frozen=True)
class FieldContract:
    field: str
    available_at: str
    frequency: str
    adjustment: str
    missing_means: str
    source: str
    same_day_use: str
    revision_policy: str
    raw_lineage: str
    cleaning_lineage: str
    dtype: str = "float32"


@dataclass
class PITPanel:
    """统一查询产物；data 列为 MultiIndex(field, code)。"""
    data: pd.DataFrame
    contracts: dict[str, FieldContract]
    metadata: dict
    lineage: dict[str, dict]
    bundle: object | None = None

    def field(self, name: str) -> pd.DataFrame:
        if name not in self.contracts:
            raise KeyError(f"字段 {name!r} 不在本次 PIT 查询中")
        return self.data[name].copy()

    @property
    def fields(self) -> tuple[str, ...]:
        return tuple(self.contracts)


def _c(field, available_at, frequency, adjustment, missing, source, same_day,
       revision, raw, clean, dtype="float32") -> FieldContract:
    return FieldContract(field, available_at, frequency, adjustment, missing,
                         source, same_day, revision, raw, clean, dtype)


def _contracts() -> dict[str, FieldContract]:
    out: dict[str, FieldContract] = {}
    raw_price = {"open": "Opnprc", "high": "Hiprc", "low": "Loprc",
                 "close": "Clsprc"}
    for f, raw in raw_price.items():
        out[f] = _c(f, "market_close", "trading_day", "query.adjustment",
                    "无当日行情或源字段缺失；禁止跨停牌日填充", "CSMAR/TRD_Dalyr",
                    "仅收盘后可用于当日索引；盘前自动滞后一交易日",
                    "daily_snapshot", f"TRD_Dalyr.{raw}",
                    "数值化；按明确复权口径变换；不跨日填充")
    for f, raw in (("volume", "Dnshrtrd"), ("amount", "Dnvaltrd")):
        out[f] = _c(f, "market_close", "trading_day", "none",
                    "无当日交易记录或源字段缺失", "CSMAR/TRD_Dalyr",
                    "仅收盘后可用于当日索引；盘前自动滞后一交易日",
                    "daily_snapshot", f"TRD_Dalyr.{raw}", "数值化；不填充")
    out["market_type"] = _c(
        "market_type", "market_close", "trading_day", "none",
        "无当日行情或市场类型缺失；不得猜测", "CSMAR/TRD_Dalyr",
        "收盘后使用当日值；盘前滞后一交易日", "daily_snapshot",
        "TRD_Dalyr.Markettype", "按 CSMAR 市场类型代码数值化；不跨日填充")
    out["adjustment_factor"] = _c(
        "adjustment_factor", "market_close", "trading_day", "self",
        "无行情或 CSMAR 未给复权价", "CSMAR/TRD_Dalyr", "仅收盘后可用于当日索引",
        "vendor_versioned_daily", "Adjprcwd/Clsprc 或 Adjprcnd/Clsprc",
        "原始口径恒为1；复权口径按供应商复权价/原收盘价", "float64")
    out["universe_member"] = _c(
        "universe_member", "effective_open", "event", "none",
        "无指数事件证据时为False（全市场除外）", "CSMAR/IDX_Samples",
        "生效日开盘可用", "event_replay",
        "IDX_Samples.(Chgsmp01,Chgsmp02,Chgsmp04)",
        "按纳入/调出事件逐日回放；发布日前不倒填", "bool")
    out["is_listed"] = _c(
        "is_listed", "effective_open", "event", "none",
        "缺上市主档时为<NA>，不推断为已上市", "CSMAR/AF_Co+SPT_LTDSTACHG",
        "生效日开盘可用", "first_listing_to_first_terminal_event",
        "AF_Co.Listdt + SPT_LTDSTACHG.Execudt",
        "上市日含当日；最早终止上市日及以后为False", "boolean")
    out["is_delisted"] = _c(
        "is_delisted", "effective_open", "event", "none",
        "缺终止上市事件时为False；不代表永不退市", "CSMAR/SPT_LTDSTACHG",
        "生效日开盘可用", "first_terminal_event",
        "SPT_LTDSTACHG.(Stkstatac,Execudt)", "终止上市事件日起True", "bool")
    out["listing_date"] = _c(
        "listing_date", "effective_open", "event", "none",
        "缺上市主档时为NaT；禁止用查询窗口首日替代真实上市日", "CSMAR/AF_Co",
        "上市前已知的主档事实", "first_listing_date", "AF_Co.Listdt",
        "逐证券最早上市日，按日横向展开", "datetime64[ns]")
    for f, note in (("is_suspended", "全日停牌"),
                    ("is_partial_suspension", "非全日停牌")):
        out[f] = _c(f, "effective_open", "trading_day/event", "none",
                    "无停牌记录解释为False", "CSMAR/LIQ_SUSPENSION",
                    "公告/生效后当日可用", "daily_event",
                    "LIQ_SUSPENSION.(Suspdate,AllDay)", note, "bool")
    out["is_st"] = _c(
        "is_st", "effective_open", "trading_day", "none",
        "无证据为<NA>；退市整理的ST子类型未知；登记冲突按公告裁定，其他冲突拒绝", "CSMAR/STK_MKT_DALYR+LIQ_SUSPENSION+state_rulings",
        "当日开盘前简称可用", "daily_snapshot",
        "STK_MKT_DALYR.(TradingDate,ShortName); LIQ_SUSPENSION.(Suspdate,ST)",
        "历史每日简称包含ASCII标记ST（含*ST/SST）", "boolean")
    out["is_star_st"] = _c(
        "is_star_st", "effective_open", "trading_day", "none",
        "无简称且停牌ST=N时False；ST=Y不能判定*ST，保留<NA>", "CSMAR/STK_MKT_DALYR+LIQ_SUSPENSION",
        "当日开盘前简称可用", "daily_snapshot",
        "STK_MKT_DALYR.(TradingDate,ShortName); LIQ_SUSPENSION.(Suspdate,ST)", "历史每日简称包含*ST；同日非ST证据排除*ST", "boolean")
    for field, desc in (("is_delisting_period", "每日简称的退市整理标记，与ST分离"),
                        ("is_risk_warning", "ST或退市整理风险标记；未知不补正常")):
        out[field] = _c(field, "effective_open", "trading_day", "none",
            "无同日证据为<NA>；退市整理不推断ST子类型", "CSMAR/STK_MKT_DALYR+LIQ_SUSPENSION+source_bound_rulings",
            "同日简称与事前公告；不向前回填", "exact_day_state_rulings",
            "ShortName/ST; state_conflict_rulings_20261103_v1", desc, "boolean")
    for f, desc in (
        ("is_limit_up", "LimitStatus==1"),
        ("is_limit_down", "LimitStatus==-1"),
        ("is_one_price_limit_up", "涨停且最高价==最低价"),
        ("is_one_price_limit_down", "跌停且最高价==最低价"),
    ):
        out[f] = _c(f, "market_close", "trading_day", "none",
                    "无行情记录时为False", "CSMAR/TRD_Dalyr",
                    "完整日状态仅收盘后可确认；盘前自动滞后一交易日",
                    "daily_snapshot", "TRD_Dalyr.(LimitStatus,Hiprc,Loprc)",
                    desc, "bool")
    out["limit_status_known"] = _c(
        "limit_status_known", "market_close", "trading_day", "none",
        "无行情行或 LimitStatus 非 -1/0/1 为False", "CSMAR/TRD_Dalyr",
        "仅收盘后确认，不能当作开盘前信息", "daily_snapshot",
        "TRD_Dalyr.LimitStatus", "涨跌停状态是否有可识别的原始值", "bool")
    out["has_market_row"] = _c(
        "has_market_row", "market_close", "trading_day", "none",
        "False表示当日无日行情记录（可能停牌或缺数）", "CSMAR/TRD_Dalyr",
        "完整日状态收盘后确认", "daily_snapshot", "TRD_Dalyr row existence",
        "是否存在股票-交易日原始行", "bool")
    out["is_tradable"] = _c(
        "is_tradable", "market_close", "trading_day", "none",
        "任何必要状态未知时为False", "CertAlpha derived",
        "收盘后诊断；真实成交还须按交易时点选择入/出场约束", "derived_strict",
        "universe_member+is_listed+has_market_row+suspension+one-price-limit",
        "池内且上市、有行情、非全日停牌、非一字涨跌停", "bool")
    out["industry"] = _c(
        "industry", "effective_open", "event", "none",
        "首条分类生效前或无记录时缺失", "CSMAR/STK_INDUSTRYCLASS",
        "ImplementDate生效日可用", "latest_implement_date_le_asof",
        "STK_INDUSTRYCLASS.(ImplementDate,IndustryCode)",
        "固定分类体系；取ImplementDate<=t最近记录", "string")
    finance = set(_csmar.FIN_CSMAR_FIELDS) | CSMAR_DERIVED_FIELDS
    for f in sorted(finance):
        src = _csmar.FIN_CSMAR_FIELDS.get(f)
        raw = f"{src[0]}.{src[1]}" if src else f"derived:{f}"
        cleaning = "Typrep=A；首披按实际披露日；修订从自身公告日起；流量字段转TTM"
        if f == "roa":
            raw = _csmar.ROA_RAW_FIELDS
            cleaning = _csmar.ROA_RULE
        out[f] = _c(f, "announcement_date_end", "quarterly/event", "none",
                    "披露前、版本公告日缺失或计算输入不足时缺失",
                    "CSMAR/financial version chain",
                    "公告只有日期无时刻；盘前自动滞后一交易日",
                    "first_release_then_restated_from_own_announcement", raw, cleaning)
    for f, raw in (("total_mv", "Dsmvtll"), ("float_mv", "Dsmvosd")):
        out[f] = _c(f, "market_close", "trading_day", "none", "无当日行情时缺失",
                    "CSMAR/TRD_Dalyr", "仅收盘后可用于当日索引；盘前自动滞后",
                    "daily_snapshot", f"TRD_Dalyr.{raw}", "数值化；单位千元；不填充")
    for f, raw in (("eps_fwd", "AF_Forecast.Feps"),
                   ("rpt_cnt_3m", "AF_Forecast.ReportID"),
                   ("report_active_days_90d", "AF_Forecast.DeclareDate")):
        out[f] = _c(f, "announcement_date_end", "event", "none",
                    "公告前或无覆盖时缺失", "CSMAR/AF_Forecast",
                    "盘前自动滞后一交易日", "event_asof", raw,
                    {"eps_fwd":"当年12月末预测，90自然日内每机构最新有效EPS的中位数，同日冲突剔除，缺期限不填",
                     "rpt_cnt_3m":"(t-90日,t] 按ReportID首次发布日期去重",
                     "report_active_days_90d":"(t-90日,t] 有新报告发布的日期数"}[f])
    return out


FIELD_CONTRACTS = _contracts()


def field_contracts() -> dict[str, dict]:
    return {k: asdict(v) for k, v in sorted(FIELD_CONTRACTS.items())}


def contract_hash() -> str:
    raw = json.dumps(field_contracts(), ensure_ascii=False, sort_keys=True,
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _wide(raw, value, dates, codes, *, fill=np.nan):
    if raw.empty:
        return pd.DataFrame(fill, index=dates, columns=codes)
    w = raw.pivot_table(index="dt", columns="code", values=value, aggfunc="last")
    return w.reindex(index=dates, columns=codes)


def _market_rows(dates, codes, market=None):
    if len(dates) == 0:
        return pd.DataFrame()
    w = market if market is not None else _csmar._load_table(
        "TRD_Dalyr", year_lo=int(dates[0].year), year_hi=int(dates[-1].year))
    w["dt"] = pd.to_datetime(w["Trddt"], errors="coerce")
    w["code"] = w["Stkcd"].astype(str).str.slice(0, 6).str.zfill(6)
    return w[w["dt"].between(dates[0], dates[-1]) & w["code"].isin(codes)].copy()


def _market_panels(raw, dates, codes, adjustment, fields=None):
    from .adjustment_quarantine import prepare_adjustment
    raw = prepare_adjustment(raw, dates, codes, adjustment)
    numeric = ("Opnprc", "Hiprc", "Loprc", "Clsprc", "Dnshrtrd", "Dnvaltrd",
               "Adjprcwd", "Adjprcnd", "LimitStatus", "Markettype")
    for c in set(numeric).intersection(raw.columns):
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    close_raw = raw["Clsprc"]
    if adjustment == "raw":
        close_adj, factor = close_raw, pd.Series(1.0, index=raw.index)
    elif adjustment == "csmar_total_return":
        close_adj = raw["Adjprcwd"]
        factor = close_adj.div(close_raw.where(close_raw != 0))
    elif adjustment == "csmar_price_return":
        close_adj = raw["Adjprcnd"]
        factor = close_adj.div(close_raw.where(close_raw != 0))
    else:
        raise ValueError("adjustment 仅支持 raw|csmar_total_return|csmar_price_return；禁止隐式猜测")
    raw["_close"] = close_adj
    for out, src in (("_open", "Opnprc"), ("_high", "Hiprc"), ("_low", "Loprc")):
        raw[out] = raw[src] * factor
    raw["_factor"] = factor
    raw["_row"] = True
    raw["_limit_known"] = raw["LimitStatus"].isin([-1, 0, 1])
    raw["_lu"] = raw["LimitStatus"].eq(1)
    raw["_ld"] = raw["LimitStatus"].eq(-1)
    raw["_one"] = raw["Hiprc"].eq(raw["Loprc"])
    direct = {"open":"_open", "high":"_high", "low":"_low", "close":"_close",
              "volume":"Dnshrtrd", "amount":"Dnvaltrd", "market_type":"Markettype",
              "adjustment_factor":"_factor"}
    flags = {"has_market_row":"_row", "limit_status_known":"_limit_known",
             "is_limit_up":"_lu", "is_limit_down":"_ld"}
    needed = set(fields) if fields is not None else set(direct) | set(flags) | {"is_tradable"}
    if "is_tradable" in needed:
        needed.update(("has_market_row", "is_one_price_limit_up", "is_one_price_limit_down"))
    out = {k:_wide(raw, col, dates, codes) for k,col in direct.items() if k in needed}
    def flag(col):
        return _wide(raw, col, dates, codes, fill=False).fillna(False).astype(bool)
    one = None
    for key, col in flags.items():
        one_key = key.replace("is_limit_", "is_one_price_limit_")
        if key in needed or one_key in needed:
            out[key] = flag(col)
            if one_key != key and one_key in needed:
                if one is None:
                    one = flag("_one")
                out[one_key] = out[key] & one
    return out


def _listing_panels(dates, codes):
    master = _csmar._load_table("AF_Co", columns={"Stkcd","Listdt"})
    master["code"] = master["Stkcd"].astype(str).str.slice(0, 6).str.zfill(6)
    master["list_date"] = pd.to_datetime(master["Listdt"], errors="coerce")
    listed_at = master.dropna(subset=["list_date"]).groupby("code")["list_date"].min()
    terminal = {str(k).zfill(6): pd.Timestamp(v)
                for k, v in _csmar.delist_events_b(codes).items()}
    listed = pd.DataFrame(pd.NA, index=dates, columns=codes, dtype="boolean")
    delisted = pd.DataFrame(False, index=dates, columns=codes, dtype=bool)
    listing_date = pd.DataFrame(pd.NaT, index=dates, columns=codes,
                                dtype="datetime64[ns]")
    missing = []
    for c in codes:
        ld = listed_at.get(c, pd.NaT)
        dd = terminal.get(c)
        if pd.isna(ld):
            missing.append(c)
            continue
        listing_date[c] = pd.Timestamp(ld)
        col = dates >= pd.Timestamp(ld)
        if dd is not None:
            col &= dates < dd
            delisted[c] = dates >= dd
        listed[c] = col
    return {"is_listed": listed, "is_delisted": delisted,
            "listing_date": listing_date}, {
        "listing_master_missing_codes": missing,
        "listing_interval_rule": "AF_Co first Listdt <= t < first terminal Execudt",
        "known_limit": "复杂二次上市/恢复上市区间未由当前源完整证明",
    }


def _suspension_panels(dates, codes):
    s = _csmar._load_table("LIQ_SUSPENSION", year_lo=int(dates[0].year),
                          year_hi=int(dates[-1].year))
    s["dt"] = pd.to_datetime(s["Suspdate"], errors="coerce")
    s["code"] = s["Stkcd"].astype(str).str.slice(0, 6).str.zfill(6)
    s = s[s["dt"].between(dates[0], dates[-1]) & s["code"].isin(codes)].copy()
    s["_all"] = s["AllDay"].astype(str).str.upper().eq("Y")
    s["_partial"] = ~s["_all"]
    return {
        "is_suspended": _wide(s, "_all", dates, codes, fill=False).fillna(False).astype(bool),
        "is_partial_suspension": _wide(s, "_partial", dates, codes,
                                        fill=False).fillna(False).astype(bool),
    }


def _st_panels(dates, codes):
    from .st_evidence import reconcile_st
    s = _csmar._load_table("STK_MKT_DALYR", year_lo=int(dates[0].year),
                          year_hi=int(dates[-1].year))
    suspension = _csmar._load_table("LIQ_SUSPENSION", year_lo=int(dates[0].year),
                                   year_hi=int(dates[-1].year))
    return reconcile_st(s, suspension, dates, codes)


def _lag_for(field, contract, asof_rule, availability_lag):
    if asof_rule not in {"before_open", "after_close", "next_open"}:
        raise ValueError("asof_rule 仅支持 before_open|after_close|next_open")
    lag = int(availability_lag.get(field, 0) if isinstance(availability_lag, Mapping)
              else availability_lag)
    if lag < 0:
        raise ValueError("availability_lag 不得为负数（负滞后等同前视）")
    if asof_rule == "before_open" and contract.available_at in {
            "market_close", "announcement_date_end"}:
        lag += 1
    return lag


def _frame_hash(index, codes):
    payload = "|".join(map(str, index.astype("datetime64[ns]").asi8)) + "||" + \
        "|".join(map(str, codes))
    return hashlib.sha256(payload.encode()).hexdigest()


def _load_base_bundle(start_ts: pd.Timestamp, end_ts: pd.Timestamp, universe: str, pit_version=CURRENT, extra=None):
    """只装行情与历史股票池；其余字段按请求懒加载。"""
    live_start = _csmar._UNIVERSE_LIVE_START.get(universe)
    effective_start = max(start_ts, live_start) if live_start is not None else start_ts
    if end_ts < effective_start:
        raise ValueError(f"{universe} 有效起点 {effective_start.date()} 晚于查询终点")
    options = {}
    if extra is not None:
        options["market"] = _csmar.read_market(effective_start, end_ts, extra)
    bundle = _csmar.load_price_bundle(effective_start.strftime("%Y-%m-%d"),
                                     end_ts.strftime("%Y-%m-%d"), None, False, **options)
    if extra is not None:
        bundle._query_market = options["market"]
    if universe == "all":
        bundle.universe_mask = pd.DataFrame(
            True, index=bundle.close.index, columns=bundle.close.columns)
    else:
        index_code = _csmar._UNIVERSE_INDEX[universe]
        mask = _csmar.universe_mask_from_events(
            bundle.close.index, None, index_code=index_code, pit_version=pit_version)
        # Membership is independent of observed prices. An entire-window
        # suspension must remain in the pool with missing features/labels.
        in_pool = [c for c in mask.columns if bool(mask[c].any())]
        if not in_pool:
            raise ValueError(f"{universe} 在请求区间没有可用历史成分")
        mask.attrs['universe_coverage']['market_columns_missing_for_entire_query'] = sorted(
            set(in_pool) - set(bundle.close.columns))
        bundle.universe_mask = mask[in_pool]
        bundle.close = bundle.close.reindex(columns=in_pool)
        for attr in ("open_", "high", "low", "volume", "amount"):
            setattr(bundle, attr, getattr(bundle, attr).reindex(columns=in_pool))
        if getattr(bundle, "row_exists", None) is not None:
            bundle.row_exists = bundle.row_exists.reindex(columns=in_pool, fill_value=False)
        bundle.codes = [c for c in bundle.codes if c in in_pool]
        bundle.panel = bundle.panel.reindex(columns=pd.MultiIndex.from_product(
            [bundle.panel.columns.get_level_values(0).unique(), in_pool], names=bundle.panel.columns.names))
        bundle.panel.columns = bundle.panel.columns.remove_unused_levels()
    bundle.universe_type = "point_in_time" if universe != "all" else "all_market_daily"
    return bundle, effective_start


def _apply_panel_exclusions(panel, exclusions):
    if not exclusions:
        return panel
    masked = mask_panel(panel, exclusions)
    panel.metadata["exclusions"] = {
        "specs": [e.as_dict() for e in exclusions],
        "raw": [e.raw for e in exclusions],
        "masked_cells": int(masked),
        "policy": "匹配的(日期,证券)标为非成分且不可交易；原始数据不改写",
    }
    return panel


def get_panel(
    fields: Iterable[str],
    universe: str,
    start: str,
    end: str,
    asof_rule: str = "before_open",
    adjustment: str = "csmar_total_return",
    availability_lag: int | Mapping[str, int] = 0,
    *,
    classification_id: str = DEFAULT_CLASSIFICATION,
    pit_version: str = CURRENT,
    quarantine_invalid: bool = False,
    exclude=None,
) -> PITPanel:
    """统一 PIT 查询入口；日期边界包含，额外滞后单位为交易日。

    exclude 支持按证券、日期区间或两者组合排除；匹配的 (日期, 证券) 会在
    universe_member / is_tradable 上标为 False，原始数据不改写。
    """
    exclusions = parse_exclusions(exclude)
    requested = tuple(dict.fromkeys(str(f) for f in fields))
    if not requested:
        raise ValueError("fields 不能为空")
    check_version(pit_version)
    data_version = PIT_DATA_VERSION if pit_version == CURRENT else LEGACY_DATA_VERSION
    from .index_pit_v1 import POOLS, PREFIX, PREFIX12, get_versioned
    if universe.startswith((PREFIX, PREFIX12)) or (universe in POOLS and universe not in _csmar._UNIVERSE_INDEX):
        if pit_version != CURRENT or quarantine_invalid:
            raise ValueError("pinned ten-index inputs have their own immutable version policy")
        panel = get_versioned(requested, universe, start, end, asof_rule,
                             adjustment, availability_lag)
        return _apply_panel_exclusions(panel, exclusions)
    unknown = sorted(set(requested) - set(FIELD_CONTRACTS))
    if unknown:
        raise KeyError(f"未登记 PIT 字段: {unknown}; 先补数据契约再使用")
    if universe not in {"zz1000", "hs300", "a500", "all"}:
        raise ValueError("universe 仅支持 zz1000|hs300|a500|all")
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    if end_ts < start_ts:
        raise ValueError("end 必须不早于 start")

    extras = {"total_mv":"Dsmvtll", "float_mv":"Dsmvosd", "market_type":"Markettype",
              "csmar_total_return":"Adjprcwd", "csmar_price_return":"Adjprcnd"}
    extra = {extras[k] for k in (*requested, adjustment) if k in extras}
    bundle, effective_start = _load_base_bundle(start_ts, end_ts, universe, pit_version, extra)
    dates = pd.DatetimeIndex(bundle.close.index)
    # bundle.codes is a full-window quality-screened list.  Using it here would
    # let observations after date t decide whether a stock exists at t. Keep
    # every observed market column; apply daily membership/listing masks instead.
    codes = [str(c).zfill(6) for c in bundle.close.columns]
    market = getattr(bundle, "_query_market", None)
    if market is not None:
        del bundle._query_market
        market_rows = _market_rows(dates, codes, market)
    else:
        market_rows = _market_rows(dates, codes)
    del market
    from .limit_status_rulings import apply_limit_status_rulings
    market_rows = apply_limit_status_rulings(market_rows)
    if set(requested) & {'is_tradable', 'limit_status_known', 'is_limit_up', 'is_limit_down',
                         'is_one_price_limit_up', 'is_one_price_limit_down'}:
        from .csmar_limit_guard import require_consistent_limits
        require_consistent_limits(market_rows)
    if market_rows.empty:
        panels = _market_panels(market_rows, dates, codes, adjustment)
    else:
        panels = _market_panels(market_rows, dates, codes, adjustment, requested)
    need_tradable = "is_tradable" in requested
    listing_meta = {"status": "not_requested"}
    industry_meta = {"status": "not_requested", "classification_id": classification_id}
    if need_tradable or {"is_listed", "is_delisted", "listing_date"} & set(requested):
        listing, listing_meta = _listing_panels(dates, codes)
        panels.update(listing)
    if need_tradable or {"is_suspended", "is_partial_suspension"} & set(requested):
        panels.update(_suspension_panels(dates, codes))
    if {"is_st", "is_star_st", "is_delisting_period", "is_risk_warning"} & set(requested):
        panels.update(_st_panels(dates, codes))
    if need_tradable or "universe_member" in requested:
        if universe == "all":
            panels["universe_member"] = pd.DataFrame(True, index=dates, columns=codes)
        else:
            panels["universe_member"] = bundle.universe_mask.reindex(
                index=dates, columns=codes).fillna(False).astype(bool)
    if "industry" in requested:
        panels["industry"], industry_meta = load_industry_class(
            dates, codes, classification_id=classification_id)

    # 财务、估值、预期按请求族懒加载。纯价量/状态查询不应扫描整套财务表。
    finance_fields = set(_csmar.FIN_CSMAR_FIELDS) | CSMAR_DERIVED_FIELDS
    if finance_fields & set(requested):
        finance, finance_meta = _csmar.load_finance_panels_b(
            dates, codes, pit_version=pit_version, quarantine_invalid=quarantine_invalid,
            fields=finance_fields.intersection(requested))
        panels.update({k: v for k, v in finance.items() if k in requested})
    else:
        finance_meta = {"status": "not_requested"}
    if {"total_mv", "float_mv"} & set(requested):
        value = _csmar.load_value_panels_b(dates, codes, market=market_rows,
                                           fields=sorted({"total_mv", "float_mv"}.intersection(requested)))
        panels.update({k: v for k, v in value.items() if k in requested})
    from .forecast_dates import FIELDS as forecast_fields
    if set(forecast_fields).intersection(requested):
        estimate = _csmar.load_estimate_panels_b(dates, codes)
        panels.update({k: v for k, v in estimate.items() if k in requested})
    if need_tradable:
        panels["is_tradable"] = (
            panels["universe_member"].fillna(False)
            & panels["is_listed"].fillna(False).astype(bool)
            & panels["has_market_row"].fillna(False)
            & ~panels["is_suspended"].fillna(False)
            & ~panels["is_one_price_limit_up"].fillna(False)
            & ~panels["is_one_price_limit_down"].fillna(False)
        )
    missing_impl = [f for f in requested if f not in panels]
    if missing_impl:
        raise RuntimeError(
            f"字段已登记但当前 CSMAR 数据层未实现/未挂载: {missing_impl}; 拒绝返回假数据")

    selected, lag_used, lineage = {}, {}, {}
    anchor = _csmar.csmar_data_anchor()
    contracts = {f: FIELD_CONTRACTS[f] for f in requested}
    if pit_version == CURRENT and universe != "all" and "universe_member" in contracts:
        from dataclasses import replace
        contracts["universe_member"] = replace(contracts["universe_member"],
            available_at="market_close", same_day_use="日终名单，盘前滞后一交易日",
            source="index_pit/v1", raw_lineage="verified historical EOD roster",
            cleaning_lineage="按交易日逐日核验成员、唯一性和数量，缺日拒绝", revision_policy=CURRENT)
    for f in requested:
        contract = contracts[f]
        lag = _lag_for(f, contract, asof_rule, availability_lag)
        lag_used[f] = lag
        selected[f] = panels[f].shift(lag) if lag else panels[f].copy()
        lineage[f] = {
            "raw": contract.raw_lineage, "clean": contract.cleaning_lineage,
            "availability": contract.available_at,
            "applied_trading_session_lag": lag,
            "source_manifest_anchor": anchor,
            "contract_version": PIT_CONTRACT_VERSION,
        }
    data = pd.concat([selected[f] for f in requested], axis=1, keys=requested)
    data.columns.names = ["field", "code"]
    coverage = getattr(getattr(bundle,"universe_mask",None),"attrs",{}).get(
        "universe_coverage", {"status":"UNVERIFIED","reason":"no source-bound index coverage audit"})
    if pit_version == CURRENT and universe != "all" and lag_used.get("universe_member",0):
        coverage = dict(coverage,status="LAGGED_SIGNAL_ONLY",membership_complete=False,
                        lag=lag_used["universe_member"])
    calendar_hash = hashlib.sha256(
        "|".join(dates.strftime("%Y-%m-%d")).encode()).hexdigest()
    from .adjustment_quarantine import adjustment_policy_metadata
    manual_adjustment_policy = adjustment_policy_metadata()
    from .state_rulings import registry_hash
    from .financial_date_supplements import registry_hash as financial_registry_hash
    from .financial_temporal_guard import policy_hash as financial_temporal_hash
    from .production_anomalies import policy_hash as anomaly_policy_hash
    from .limit_status_rulings import registry_hash as limit_status_registry_hash
    from .historical_acceptance_policy import policy_hash as historical_acceptance_hash
    query_payload = {
        "pit_data_version": data_version,
        "historical_acceptance_policy_sha256": historical_acceptance_hash(),
        "historical_acceptance_code_sha256": hashlib.sha256(
            Path(__file__).with_name('historical_acceptance_policy.py').read_bytes()).hexdigest(),
        "universe_replay_code_sha256": hashlib.sha256(
            Path(__file__).with_name('universe_coverage.py').read_bytes()).hexdigest(),
        "limit_status_rulings_sha256": limit_status_registry_hash(),
        "limit_status_rulings_code_sha256": hashlib.sha256(
            Path(__file__).with_name('limit_status_rulings.py').read_bytes()).hexdigest(),
        "financial_temporal_guard_sha256": financial_temporal_hash(),
        "market_anomaly_policy_sha256": anomaly_policy_hash(),
        "csmar_limit_guard_sha256": hashlib.sha256(
            Path(__file__).with_name('csmar_limit_guard.py').read_bytes()).hexdigest(),
        "financial_date_supplement_sha256": financial_registry_hash(),
        "state_rulings_sha256": registry_hash(),
        "manual_adjustment_policy_sha256": manual_adjustment_policy['sha256'],
        "fields": list(requested), "universe": universe,
        "start": str(start_ts.date()), "end": str(end_ts.date()),
        "asof_rule": asof_rule, "adjustment": adjustment,
        "availability_lag": lag_used, "classification_id": classification_id,
        "data_anchor": anchor, "contract_hash": contract_hash(),
        "calendar_hash": calendar_hash,
        "universe_coverage_hash": hashlib.sha256(json.dumps(
            getattr(getattr(bundle, "universe_mask", None), "attrs", {}).get("universe_coverage", {}),
            sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
    }
    if set(forecast_fields).intersection(requested):
        query_payload["forecast_sha256"] = estimate["eps_fwd"].attrs["forecast_sha256"]
        query_payload["forecast_code"] = hashlib.sha256(Path(__file__).with_name("forecast_dates.py").read_bytes()).hexdigest()
    if pit_version == CURRENT:
        query_payload.update(source_version=CURRENT, quarantine_invalid=quarantine_invalid,
            roster_sha256=coverage.get("roster_sha256"),
            pit_source_code_sha256=hashlib.sha256(Path(__file__).with_name("pit_sources.py").read_bytes()).hexdigest(),
            financial_reader_sha256=hashlib.sha256(Path(_csmar.__file__).read_bytes()).hexdigest())
    query_hash = hashlib.sha256(json.dumps(
        query_payload, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()
    metadata = {
        "pit_data_version": data_version, "source_version": pit_version,
        "limit_status_rulings_applied": market_rows.attrs.get("limit_status_rulings_applied", []),
        "contract_version": PIT_CONTRACT_VERSION,
        "contract_hash": contract_hash(), "query_hash": query_hash,
        "query": query_payload,
        "source": f"CSMAR data_csmar/TRD_Dalyr({universe}, PIT)",
        "source_manifest_anchor": anchor,
        "trading_calendar": {
            "source": "CSMAR/TRD_Dalyr observed trading dates",
            "version_sha256": calendar_hash, "rows": len(dates),
            "first": str(dates.min().date()), "last": str(dates.max().date()),
        },
        "adjustment": {
            "mode": adjustment,
            "configured_manual_policy": manual_adjustment_policy,
            "factor_source": ("1" if adjustment == "raw" else
                              "TRD_Dalyr.Adjprcwd/Clsprc" if adjustment == "csmar_total_return"
                              else "TRD_Dalyr.Adjprcnd/Clsprc"),
            "version_anchor": anchor,
            "note": "供应商数据版本冻结；用户裁定的单点修正另绑定配置指纹，原始文件不变",
        },
        "industry": {**industry_meta, "version": INDUSTRY_PIT_VERSION},
        "listing": listing_meta,
        "finance": finance_meta,
        "universe_type": getattr(bundle, "universe_type", ""),
        "universe_coverage": coverage,
        "quality_screen_use": "full-window quality screen is diagnostic only; not used to select PIT columns",
        "universe_index_code": _csmar._UNIVERSE_INDEX[universe],
        "requested_start": str(start_ts.date()),
        "effective_start": str(effective_start.date()),
        "revision_policy": "财务首披/修订版本按各自实际公告日逐事件生效",
        "data_shape_hash": _frame_hash(dates, codes),
        "known_limits": [
            "公告表仅有日期、无日内时间；before_open 自动滞后一交易日",
            "上市状态对复杂二次上市区间仅有部分证据，见 listing.known_limit",
            "is_tradable 是日频严格诊断，不替代逐笔成交可得性模拟",
            "指数池列集合按查询全区间曾为成分确定；按日使用时必须应用 universe_member，列集合本身未完成前缀不变性认证",
        ],
    }
    data.attrs["universe_coverage"] = metadata["universe_coverage"]
    panel = PITPanel(data, contracts, metadata, lineage, bundle)
    return _apply_panel_exclusions(panel, exclusions)


def get_corporate_actions(*, codes: Iterable[str], start: str, end: str,
                          exclude=None) -> dict:
    """从统一 PIT 数据层读取已实施的现金分红和送转股事件。

    仅使用 ``Schedu==3`` 且有 ``Exdistdt`` 的实施方案。现金优先取税后每股
    ``Atperdiv``，缺失才退回 ``Btperdiv``，退回次数会写入元数据。送股与
    转增按 ``1 + Perspt + Pertran`` 转为有理数比例。完全重复记录去重；
    冲突版本及同日多方案拒绝聚合。缺失送转腿的零值仅为诊断假设并明确留痕；
    此接口不授予严格结算资格。
    """
    frame, audit = _read_dividend_rows(codes=codes, start=start, end=end)
    return _diagnostic_actions(frame, audit, start=start, end=end, exclude=exclude)


def _read_dividend_rows(*, codes, start, end):
    """Shared original rows. Never resolve an entitlement conflict at ingestion."""
    code_set = {str(c).split(".", 1)[0].zfill(6) for c in codes}
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    if hi < lo:
        raise ValueError("end 必须不早于 start")
    raw = _csmar._load_table("CD_Dividend", year_lo=int(lo.year) - 1,
                            year_hi=int(hi.year))
    required = {"Stkcd", "Schedu", "Exdistdt", "Perspt", "Pertran",
                "Btperdiv", "Atperdiv"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise RuntimeError(f"CD_Dividend 缺必要字段: {missing}")
    x = raw.copy()
    x["code"] = x["Stkcd"].astype(str).str.slice(0, 6).str.zfill(6)
    x["ex_date"] = pd.to_datetime(x["Exdistdt"], errors="coerce")
    x["schedule"] = pd.to_numeric(x["Schedu"], errors="coerce")
    x = x[x["code"].isin(code_set) & x["ex_date"].between(lo, hi)
          & x["schedule"].eq(3)].copy()
    from .action_supplements import apply_action_supplements
    supplemented, supplement_audit = apply_action_supplements(
        x.to_dict('records'), root=Path(__file__).resolve().parents[1])
    # Provenance belongs in metadata; dict-valued columns would break the
    # diagnostic adapter's exact-row duplicate check.
    if supplemented:
        x = pd.DataFrame([{k:v for k,v in r.items() if k != 'supplement_provenance'}
                          for r in supplemented])
    return x, supplement_audit


def _diagnostic_actions(x, supplement_audit, *, start, end, exclude=None):
    """Check event identities before translating reviewed legs to execution units."""
    from .corporate_action_quality import prepare_diagnostic_events
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    exclusions = parse_exclusions(exclude)
    excluded_events = 0
    if exclusions:
        before = len(x)
        x = filter_events(x, exclusions)
        excluded_events = before - len(x)
    x, event_quality = prepare_diagnostic_events(x)
    event_quality["excluded_events"] = int(excluded_events)
    registry_payload = json.loads(CORPORATE_ACTION_POLICY_REGISTRY.read_text(encoding="utf-8"))
    registry = {str(x["key"]): dict(x) for x in registry_payload.get("events", [])}
    rows: list[dict] = []
    fallback_count = 0
    for (code, ex_date), group in x.groupby(["code", "ex_date"], sort=True):
        cash = 0.0
        split_ratio = Fraction(1, 1)
        for _, row in group.iterrows():
            after = pd.to_numeric(pd.Series([row.get("Atperdiv")]),
                                  errors="coerce").iloc[0]
            before = pd.to_numeric(pd.Series([row.get("Btperdiv")]),
                                   errors="coerce").iloc[0]
            if pd.notna(after):
                cash += max(float(after), 0.0)
            elif pd.notna(before):
                cash += max(float(before), 0.0)
                fallback_count += 1
            bonus = pd.to_numeric(pd.Series([row.get("Perspt")]),
                                  errors="coerce").fillna(0.0).iloc[0]
            transfer = pd.to_numeric(pd.Series([row.get("Pertran")]),
                                     errors="coerce").fillna(0.0).iloc[0]
            # Preserve source decimal entitlements exactly; a bounded-denominator
            # approximation can turn a finite decimal into a spurious ratio.
            leg = Fraction(1) + Fraction(str(float(bonus))) + Fraction(str(float(transfer)))
            split_ratio *= leg
        out_row = {
            "ex_date": pd.Timestamp(ex_date).date().isoformat(),
            "instrument": str(code),
            "cash_dividend_per_share": float(cash),
            "split_numerator": int(split_ratio.numerator),
            "split_denominator": int(split_ratio.denominator),
            "source_rows": int(len(group)),
        }
        # Preserve the supplier fields for semantic review. These are not
        # silently promoted to execution dates: Paydt/Divdt definitions and
        # account tax treatment must be bound by the strict event importer.
        out_row["source_date_fields"] = [{f: (None if pd.isna(row.get(f)) else str(row.get(f)))
            for f in ("Regdt", "Exdistdt", "Paydt", "Divdt", "Pdadt", "Ddadt")}
            for _, row in group.iterrows()]
        out_row["strict_settlement_ready"] = False
        event_key = f"{code}|{pd.Timestamp(ex_date).date().isoformat()}"
        if (split_ratio.numerator, split_ratio.denominator) != (1, 1):
            event_policy = registry.get(event_key)
            if event_policy:
                for key in ("fractional_policy", "cash_in_lieu_price_cents", "source_ref",
                            "source_url", "source_sha256"):
                    if event_policy.get(key) is not None:
                        out_row[key] = event_policy[key]
                out_row["fractional_claim_boundary"] = event_policy.get("claim_boundary")
            else:
                out_row["fractional_policy"] = "require_exact"
                out_row["fractional_claim_boundary"] = (
                    "未登记事件处置证据；若持仓产生非整股权益，回放将拒绝继续"
                )
        rows.append(out_row)
    return {
        "schema": "certalpha.corporate-actions-pit/v1",
        "rows": rows,
        "metadata": {
            "source": "CSMAR/CD_Dividend",
            "status_rule": "Schedu==3 and Exdistdt in range",
            "cash_rule": "Atperdiv preferred; Btperdiv fallback",
            "btperdiv_fallback_rows": int(fallback_count),
            "event_quality": event_quality,
            "event_supplements": supplement_audit,
            "data_anchor": _csmar.csmar_data_anchor(),
            "date_start": lo.date().isoformat(),
            "date_end": hi.date().isoformat(),
            "fractional_policy_registry": str(CORPORATE_ACTION_POLICY_REGISTRY),
            "fractional_policy_registry_sha256": hashlib.sha256(
                CORPORATE_ACTION_POLICY_REGISTRY.read_bytes()).hexdigest(),
            "fractional_policy_rule": "仅按事件键接入已核对证据；其余非整股 fail-closed",
        },
    }


def export_contract(path) -> None:
    from pathlib import Path
    payload = {"version": PIT_CONTRACT_VERSION, "sha256": contract_hash(),
               "fields": field_contracts()}
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                          encoding="utf-8")


