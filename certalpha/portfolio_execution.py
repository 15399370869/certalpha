# -*- coding: utf-8 -*-
"""组合层的工程级成交适配器。

本模块把因子分数和统一 PIT 面板接到 :mod:`certalpha.execution_core`。它不接受
只有 close/open 的研究面板：历史股票池、上市/退市、停牌、ST、一字涨跌停、
复权因子和公司行动任一缺失时均 fail-closed，避免把理想收益写成可交易收益。

信号在 t 收盘形成，订单在 t+1 开盘尝试成交；挂单每日续试，达到 horizon 后
取消。gross 与 net 使用同一批实际 fills，gross 只加回费用和价格摩擦，因此
不会因“零成本账户现金更多”而改变成交集合。
"""
from __future__ import annotations

from datetime import date
from dataclasses import replace
from decimal import Decimal
import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .evaluation_protocol import content_hash, default_protocol_ref, get_protocol
from .execution_core import DayResult, run_day
from .execution_metrics import cost_stats, perf_stats, recompute_account
from .execution_rates import default_stamp_calendar
from .execution_schema import (
    CorporateAction, ExecutionInputError, ExecutionPolicy, InstrumentState,
    LedgerReason, LiquiditySnapshot, MarketBar, OrderStatus, PortfolioState,
    Side, SignalRow, round_half_up_to_cent,
)
from .execution_world_builder import derive_board


SCHEMA = "certalpha.portfolio-execution/v1"
IMPACT_INPUT_VERSION = "adjusted-close-valid-returns-v2"
IMPACT_WINDOW = 20
MIN_IMPACT_OBS = 5  # execution_core._impact_bps, protocol §7.4
REQUIRED_FIELDS = frozenset({
    "open", "high", "low", "close", "volume", "amount",
    "adjustment_factor", "universe_member", "is_listed", "is_delisted",
    "listing_date", "is_suspended", "is_st", "has_market_row",
    "is_one_price_limit_up", "is_one_price_limit_down",
})


class PortfolioExecutionError(RuntimeError):
    """组合执行输入不完整或账务不守恒。"""

    def __init__(self, message, partial_journal=None):
        super().__init__(message)
        self.partial_journal = partial_journal


def _fields(panel: pd.DataFrame) -> set[str]:
    if not isinstance(panel.columns, pd.MultiIndex) or panel.columns.nlevels != 2:
        raise PortfolioExecutionError("组合执行要求 MultiIndex(field, code) 面板")
    return {str(x) for x in panel.columns.get_level_values(0)}


def _field(panel: pd.DataFrame, name: str) -> pd.DataFrame:
    try:
        out = panel[name].copy()
    except KeyError as exc:
        raise PortfolioExecutionError(f"组合执行缺 PIT 字段: {name}") from exc
    # Coverage is read from the source panel once. Per-field price lookups do
    # not consume it; pandas would deepcopy the entire receipt on each lookup.
    out.attrs.clear()
    out.columns = pd.Index([str(c).split(".", 1)[0].zfill(6) for c in out.columns])
    if out.columns.has_duplicates:
        dup = sorted(set(out.columns[out.columns.duplicated()].tolist()))
        raise PortfolioExecutionError(f"{name} 证券代码规范化后重复: {dup[:5]}")
    return out


def _bool(v: Any, *, name: str, day: pd.Timestamp, code: str) -> bool:
    if pd.isna(v):
        raise PortfolioExecutionError(f"{name}[{day.date()},{code}] 未知，禁止猜值")
    return bool(v)


def _price(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x > 0 else None


def _cent_price(v: float) -> float:
    """将供应商复权反算价按人民币分半入，满足严格成交契约。"""
    return round_half_up_to_cent(Decimal(str(v)) * 100) / 100.0


def _prediction_hash(scores: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update("|".join(pd.DatetimeIndex(scores.index).strftime("%Y-%m-%d")).encode())
    h.update("|".join(map(str, scores.columns)).encode())
    raw = scores.to_numpy(dtype=np.float64)
    # NaN 不能与真实 0 共用同一哈希；三类非有限掩码先入摘要，再编码数值。
    h.update(np.isnan(raw).tobytes(order="C"))
    h.update(np.isposinf(raw).tobytes(order="C"))
    h.update(np.isneginf(raw).tobytes(order="C"))
    arr = np.nan_to_num(raw, nan=0.0,
                        posinf=1e308, neginf=-1e308)
    h.update(arr.tobytes(order="C"))
    return h.hexdigest()


def _impact_inputs(close, amount, volume, dates):
    """Trailing inputs at signal close. Returns require two adjacent observed prices."""
    close = close.where(np.isfinite(close) & close.gt(0))
    amount = amount.where(np.isfinite(amount) & amount.gt(0))
    volume = volume.where(np.isfinite(volume) & volume.gt(0))
    returns = close.pct_change(fill_method=None)
    returns = returns.where(np.isfinite(returns))

    def observations(frame):
        return frame.notna().rolling(IMPACT_WINDOW, min_periods=1).sum().loc[dates].to_numpy(dtype=int)

    adv = amount.rolling(IMPACT_WINDOW, min_periods=MIN_IMPACT_OBS).mean().loc[dates]
    shares = volume.rolling(IMPACT_WINDOW, min_periods=MIN_IMPACT_OBS).mean().loc[dates]
    sigma = returns.rolling(IMPACT_WINDOW, min_periods=MIN_IMPACT_OBS).std(ddof=1).loc[dates]
    return adv, shares, sigma, observations(amount), observations(returns)


def execution_cost_hash(protocol, capital_cny=None, participation_rate=None):
    cost = protocol["cost_model"]
    return content_hash({
        "impact_inputs": IMPACT_INPUT_VERSION, "cost_model": cost,
        "capital_cny": float(cost["initial_aum_cny"] if capital_cny is None else capital_cny),
        "participation_rate": float(cost["participation_cap"] if participation_rate is None else participation_rate),
    })


def _policy(protocol: Mapping[str, Any], *, top_n: int | None,
            capital_cny: float, participation_rate: float | None) -> tuple[ExecutionPolicy, dict]:
    c = dict(protocol["cost_model"])
    spread = float(c.get("half_spread_bps_per_edge", 0.0))
    slip = float(c.get("residual_slippage_bps_per_edge",
                       c.get("fixed_slippage_bps_per_edge", 0.0)))
    combined = spread + slip
    pol = ExecutionPolicy.from_record({
        "policy_id": f"{protocol['protocol_id']}@{protocol['protocol_version']}",
        "top_percentile": float(protocol["top_k"].get("percentile", 0.1)),
        "top_n": int(top_n if top_n is not None else protocol["top_k"]["value"]),
        "capital_cents": int(round(float(capital_cny) * 100)),
        "participation_rate": float(participation_rate if participation_rate is not None
                                    else c["participation_cap"]),
        "slippage_bps": combined,
        "impact_k": float(c["impact_k"]),
        "impact_cap_bps": float(c["impact_cap_bps"]),
        "commission_rate_bps": float(c["commission_bps"]),
        "minimum_commission_cents": int(round(float(c["minimum_commission_cny"]) * 100)),
        "lot_size": int(c.get("lot_size", 100)),
        "new_listing_min_days": int(c.get("new_listing_min_days", 20)),
        "order_horizon_days": int(c["order_horizon_trading_days"]),
        "cash_priority": "delta_w_desc_instrument_asc",
    })
    return pol, {"spread_bps": spread, "slippage_bps": slip,
                 "combined_nonimpact_bps": combined}


def _corporate_actions(rows: Sequence[Mapping[str, Any]] | None) -> dict[date, tuple]:
    out: dict[date, list[CorporateAction]] = {}
    for row in rows or ():
        d = pd.Timestamp(row["ex_date"]).date()
        inst = str(row["instrument"]).split(".", 1)[0].zfill(6)
        cash = float(row.get("cash_dividend_per_share", 0.0) or 0.0)
        if cash > 0:
            out.setdefault(d, []).append(CorporateAction.from_record({
                "ex_date": d.isoformat(), "instrument": inst,
                "kind": "CASH_DIVIDEND",
                "per_share_cents": round_half_up_to_cent(Decimal(str(cash)) * 100),
            }))
        num = int(row.get("split_numerator", 1) or 1)
        den = int(row.get("split_denominator", 1) or 1)
        if (num, den) != (1, 1):
            split_record = {
                "ex_date": d.isoformat(), "instrument": inst,
                "kind": "SPLIT", "split_num": num, "split_den": den,
            }
            for key in ("fractional_policy", "cash_in_lieu_price_cents", "source_ref",
                        "source_url", "source_sha256"):
                if row.get(key) is not None:
                    split_record[key] = row[key]
            out.setdefault(d, []).append(CorporateAction.from_record(split_record))
    return {d: tuple(sorted(v, key=lambda a: (a.instrument, a.kind)))
            for d, v in out.items()}


def _rank_ic(scores: pd.DataFrame, raw_open: pd.DataFrame, raw_close: pd.DataFrame,
             eligible: pd.DataFrame, signal_locs: Sequence[int], hold: int) -> dict:
    vals: list[float] = []
    for i in signal_locs:
        if i + hold >= len(scores.index) or i + 1 >= len(scores.index):
            continue
        x = scores.iloc[i]
        y = raw_close.iloc[i + hold] / raw_open.iloc[i + 1] - 1.0
        ok = eligible.iloc[i] & x.notna() & y.notna() & np.isfinite(y)
        if int(ok.sum()) < 10:
            continue
        rho = x[ok].corr(y[ok], method="spearman")
        if pd.notna(rho):
            vals.append(float(rho))
    arr = np.asarray(vals, dtype=float)
    return {
        "mean_rankic": float(arr.mean()) if len(arr) else None,
        "icir": (float(arr.mean() / arr.std(ddof=1))
                 if len(arr) > 1 and arr.std(ddof=1) > 0 else None),
        "positive_share": float((arr > 0).mean()) if len(arr) else None,
        "n_signal_dates": int(len(arr)),
        "label": f"total_return_adjusted_close(t+{hold})/adjusted_open(t+1)-1",
    }


def _terminal_orders(days: Sequence[DayResult]) -> dict[str, Any]:
    out = {}
    for r in days:
        for o in r.orders:
            out[o.order_id] = o
    return out


def _gross_equity(days: Sequence[DayResult], *, initial_cash_cents: int,
                  val_prices: Mapping[str, Mapping[str, int]],
                  initial_asof: str) -> list[dict[str, Any]]:
    cash = int(initial_cash_cents)
    rows = [{"date": initial_asof, "equity_cents": cash, "phase": "initial"}]
    for r in days:
        cash += sum(int(a.get("cash_cents", 0))
                    for a in (r.corp_actions_applied or ()))
        for f in r.fills:
            notional = f.fill_qty * f.ref_price_cents
            cash += notional if f.side is Side.SELL else -notional
        px = val_prices[r.exec_date.isoformat()]
        eq = cash + sum(int(q) * int(px[inst])
                        for inst, q in r.positions_end.items())
        rows.append({"date": r.exec_date.isoformat(),
                     "equity_cents": int(eq), "phase": "exec"})
    return rows


def execution_campaign_identity(
    panel: pd.DataFrame,
    *,
    top_n: int | None = None,
    rebalance_days: int | None = None,
    capital_cny: float | None = None,
    participation_rate: float | None = None,
    protocol_ref: str | None = None,
    protocol_registry_path: str | None = None,
) -> dict[str, Any]:
    """Return the exact shared identity used by every portfolio journal.

    This function reads only protocol and panel metadata.  It does not evaluate a
    factor, a label, or a portfolio, so a campaign can freeze its complete
    candidate roster and common execution identity before the first result.
    """
    missing = sorted(REQUIRED_FIELDS - _fields(panel))
    if missing:
        raise PortfolioExecutionError(f"组合执行字段不完整: {missing}")
    ref = protocol_ref or default_protocol_ref("portfolio", path=protocol_registry_path)
    protocol = get_protocol(ref, path=protocol_registry_path)
    if protocol["stage"] != "portfolio":
        raise PortfolioExecutionError(f"协议阶段不是 portfolio: {ref}")
    hold = int(protocol["rebalance_frequency"]["trading_days"]
               if rebalance_days is None else rebalance_days)
    if hold <= 0:
        raise PortfolioExecutionError("rebalance_days 必须为正")
    cap = float(protocol["cost_model"]["initial_aum_cny"]
                if capital_cny is None else capital_cny)
    if cap <= 0:
        raise PortfolioExecutionError("capital_cny 必须为正")
    policy, friction = _policy(protocol, top_n=top_n, capital_cny=cap,
                               participation_rate=participation_rate)
    dates = pd.DatetimeIndex(panel.index)
    if dates.has_duplicates or not dates.is_monotonic_increasing or len(dates) < 2:
        raise PortfolioExecutionError("面板日期必须唯一、递增且至少 2 日（信号日与执行日）")
    universe = _field(panel, "universe_member").astype(float)
    from .execution_schema import _encode
    hash_input = panel.copy(deep=False)
    hash_input.attrs.clear()
    identity = {
        "protocol_ref": ref,
        "protocol_hash": content_hash(protocol),
        "effective_policy": _encode(policy),
        "rebalance_days": hold,
        "data_hash": hashlib.sha256(
            pd.util.hash_pandas_object(hash_input, index=True).values.tobytes()
            + repr(panel.columns.tolist()).encode()).hexdigest(),
        "cost_hash": execution_cost_hash(protocol, cap, policy.participation_rate),
        "universe_hash": _prediction_hash(universe),
    }
    return {
        "identity": identity,
        "dates": dates[1:].strftime("%Y-%m-%d").tolist(),
        "protocol": protocol,
        "policy": policy,
        "friction": friction,
        "capital_cny": cap,
        "rebalance_days": hold,
    }


def run_portfolio_execution(
    scores: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    corporate_actions: Sequence[Mapping[str, Any]] | None,
    top_n: int | None = None,
    rebalance_days: int | None = None,
    capital_cny: float | None = None,
    participation_rate: float | None = None,
    protocol_ref: str | None = None,
    protocol_registry_path: str | None = None,
    opening_auction_rows: Sequence[Mapping[str, Any]] | None = None,
    daily_stress: Mapping[str, Any] | None = None,
    tax_debit_rows: Sequence[Mapping[str, Any]] | None = None,
    tax_account_id: str | None = None,
    target_allocator=None,
    allocation_identity: Mapping[str, Any] | None = None,
    history_panel: pd.DataFrame | None = None,
    trading_design: Mapping[str, Any] | None = None,
    exploratory_history: bool = False,
) -> dict[str, Any]:
    """运行组合执行层并返回统一联合证据。

    ``corporate_actions`` 必须显式提供（可以是空列表，但调用方应保证数据源已
    查询并确认为空）；传 ``None`` 会拒绝，以免把“未加载”误写成“无分红”。
    """
    design_binding = None
    if trading_design is not None:
        from .trading_design import validate_design, apply_design
        design_binding = validate_design(trading_design)
        if 'selection' in design_binding:
            strategy_top_n = design_binding['selection']['top_n']
            if top_n is not None and top_n != strategy_top_n:
                raise PortfolioExecutionError('Execution top_n differs from trading design')
            top_n = strategy_top_n
        if rebalance_days is not None and rebalance_days != design_binding['rebalance_days']:
            raise PortfolioExecutionError('Execution rebalance differs from trading design')
        rebalance_days = design_binding['rebalance_days']
        scores = apply_design(scores, design_binding)
    if corporate_actions is None:
        raise PortfolioExecutionError("未提供公司行动查询结果；无法证明分红/送转已处理")
    if (target_allocator is None) != (allocation_identity is None):
        raise PortfolioExecutionError("优化器与冻结的配置/输入身份必须同时提供")
    if target_allocator is not None and not callable(target_allocator):
        raise PortfolioExecutionError("target_allocator 必须可调用")
    from .tax_cash_receipts import tax_debit_actions
    tax_actions = tax_debit_actions(tax_debit_rows, account_id=tax_account_id) if tax_debit_rows is not None else {}
    shared = execution_campaign_identity(
        panel, top_n=top_n, rebalance_days=rebalance_days,
        capital_cny=capital_cny, participation_rate=participation_rate,
        protocol_ref=protocol_ref, protocol_registry_path=protocol_registry_path)
    ref = shared["identity"]["protocol_ref"]
    protocol = shared["protocol"]
    fractional_policy = protocol.get('fractional_share_policy', 'require_exact')
    if fractional_policy != 'require_exact' and (protocol.get('prospective_daily_simulation') is not True
            or protocol.get('execution_model') == 'opening_auction_v1'):
        raise PortfolioExecutionError('fractional assumptions require a separately versioned daily simulation protocol')
    strict = protocol.get("execution_model") == "opening_auction_v1"
    stress = None
    stress_events = []
    if daily_stress is not None:
        from .daily_execution_stress import validate_stress, match_constraints
        stress = validate_stress(daily_stress)
        if strict:
            raise PortfolioExecutionError('daily stress cannot masquerade as observed auction execution')
        if set(('price_limit_up', 'price_limit_down', 'opening_reference_price')) - _fields(panel):
            raise PortfolioExecutionError('daily stress requires source price limits and reference prices')
        if pd.DatetimeIndex(panel.index).max() >= pd.Timestamp('2026-10-27') and protocol.get('prospective_daily_simulation') is not True:
            raise PortfolioExecutionError('daily stress entry is development-only')
    if opening_auction_rows is not None and not strict:
        raise PortfolioExecutionError("开盘观测必须绑定 opening_auction_v1 新协议，不能覆盖旧协议")
    asof_volume = stress is not None or protocol.get("tradability_mask", {}).get("participation_volume") == "adv20_shares_asof_signal_close"
    hold = shared["rebalance_days"]
    cap = shared["capital_cny"]
    policy, friction = shared["policy"], shared["friction"]

    if asof_volume and "limit_status_known" not in _fields(panel):
        raise PortfolioExecutionError("新协议缺少 limit_status_known；无法区分无涨跌停与状态缺失")
    dates = pd.DatetimeIndex(panel.index)
    required = REQUIRED_FIELDS | ({"limit_status_known"} if asof_volume else set())
    frames = {name: _field(panel, name) for name in required}
    codes = frames["close"].columns
    coverage = panel.attrs.get("universe_coverage", {"status": "UNVERIFIED"})
    from .execution_data_quality import inspect_execution_panel, require_execution_panel
    try:
        data_quality = (require_execution_panel(panel) if strict or protocol.get('dated_settlement_required')
                        else inspect_execution_panel(panel))
    except ValueError as exc:
        raise PortfolioExecutionError(str(exc)) from exc
    opening = {}
    settlement = None
    settlement_daily = {}
    if strict:
        if not coverage.get("membership_complete"):
            raise PortfolioExecutionError("严格回放要求完整历史股票池及覆盖审计")
        coverage_days = {r["date"]: r for r in coverage.get("daily", [])}
        for day in dates:
            audit = coverage_days.get(day.date().isoformat(), {})
            actual = frames["universe_member"].loc[day]
            if actual.isna().any() or audit.get("panel_members") != int(actual.astype(bool).sum()):
                raise PortfolioExecutionError("股票池覆盖审计与实际面板不符")
        from .strict_execution_inputs import opening_records, SettlementBook
        try:
            opening = opening_records(opening_auction_rows, dates, codes)
            settlement = SettlementBook(corporate_actions, dates[0].date())
        except (KeyError, ValueError) as exc:
            raise PortfolioExecutionError(str(exc)) from exc
    elif protocol.get('dated_settlement_required'):
        from .strict_execution_inputs import SettlementBook
        if not coverage.get('membership_complete'):
            raise PortfolioExecutionError('daily forward requires complete source-bound membership')
        settlement = SettlementBook(corporate_actions, dates[0].date(), fractional_policy=fractional_policy)
    if settlement is None and any(r.get('kind') == 'RIGHTS_ISSUE' for r in corporate_actions):
        from .strict_execution_inputs import SettlementBook
        settlement = SettlementBook(corporate_actions, dates[0].date(), fractional_policy=fractional_policy)
    for name, frame in frames.items():
        if not frame.columns.equals(codes):
            raise PortfolioExecutionError(f"{name} 的证券列与 close 不一致")
    scores = scores.copy()
    scores.attrs.clear()
    scores.columns = pd.Index([str(c).split(".", 1)[0].zfill(6) for c in scores.columns])
    if scores.columns.has_duplicates:
        raise PortfolioExecutionError("因子分数证券代码规范化后重复")
    scores = scores.reindex(index=dates, columns=codes)
    factor_hash = _prediction_hash(scores)
    journal_identity = {**shared["identity"], "factor_hash": factor_hash}
    research_floor = (exploratory_history is True and not strict and settlement is None
                      and stress is None and not protocol.get("dated_settlement_required"))
    if research_floor:
        journal_identity["research_scenario"] = "whole-shares-no-fractional-cash/v1"
    if design_binding is not None: journal_identity["trading_design_hash"] = content_hash(design_binding)
    allocation_audits = []
    if allocation_identity is not None:
        journal_identity["allocation_identity"] = dict(allocation_identity)
    if stress is not None:
        journal_identity['daily_stress'] = stress
    journal_identity["execution_inputs_hash"] = content_hash({
        "corporate_actions": list(corporate_actions), "opening_auction_rows": opening_auction_rows,
        **({"trading_design": design_binding} if design_binding else {}),
        "universe_coverage": coverage, "execution_model": protocol.get("execution_model", "daily_proxy"),
        "execution_data_quality": data_quality,
        **({'daily_stress': stress} if stress is not None else {})})
    if tax_debit_rows is not None:
        journal_identity['execution_inputs_hash'] = content_hash({'base':journal_identity['execution_inputs_hash'],
            'tax_debit_rows':list(tax_debit_rows),'tax_account_id':tax_account_id})
        if set(tax_actions)-set(dates[1:].strftime('%Y-%m-%d')):
            raise PortfolioExecutionError('tax debit outside execution dates cannot be silently discarded')

    adj = frames["adjustment_factor"].astype(float)
    if ((adj <= 0) & adj.notna()).any().any():
        raise PortfolioExecutionError("adjustment_factor 含非正值")
    raw = {k: frames[k].astype(float).div(adj)
           for k in ("open", "high", "low", "close")}
    volume = frames["volume"].astype(float)
    amount = frames["amount"].astype(float)
    # Execution and marks use raw OHLC above. Volatility uses the panel's
    # adjusted close (CSMAR Adjprcwd), including across the warmup boundary.
    observed_close = (frames["has_market_row"].eq(True) & frames["is_suspended"].eq(False)
                      & adj.gt(0) & np.isfinite(adj))
    liquidity_close = frames["close"].astype(float).where(observed_close)
    liquidity_amount, liquidity_volume = amount.where(observed_close), volume.where(observed_close)
    suspended_history = None
    warmup_suspensions = 0
    if history_panel is not None:
        hi = history_panel.index
        if (not isinstance(hi, pd.DatetimeIndex) or hi.has_duplicates or hi.hasnans
                or not hi.is_monotonic_increasing or (len(hi) and hi[-1]>=dates[0])):
            raise PortfolioExecutionError("流动性预热历史必须严格早于交易起点且日期唯一递增")
        if len(hi):
            history = {k:_field(history_panel.tail(20),k).astype(float)
                       for k in ("close","adjustment_factor","volume","amount")}
            # A newly listed member may have no pre-listing observations. Keep
            # those NaNs: rolling ADV/volatility still need real observations.
            # Missing history of an already listed security remains an error.
            pre_listing = pd.DataFrame(False,index=history_panel.tail(20).index,columns=codes)
            for code in codes:
                known_listing = pd.to_datetime(frames['listing_date'][code].dropna(),errors='coerce').dropna()
                if len(known_listing):
                    pre_listing[code] = pre_listing.index < known_listing.min()
            # A future constituent may be suspended outside the signal pool.
            # Keep absent quotes as NaN, and reject if a signal ever needs
            # them before they roll out of the 20-return volatility window.
            permitted = pre_listing
            flags = {"is_suspended", "has_market_row", "universe_member"}
            if not strict and not protocol.get("dated_settlement_required") and flags <= _fields(history_panel):
                prior_rows = history_panel.tail(20)
                suspended = (_field(prior_rows, "is_suspended").eq(1)
                             & _field(prior_rows, "has_market_row").eq(0)).fillna(False)
                if not exploratory_history:
                    suspended &= _field(prior_rows, "universe_member").eq(0).fillna(False)
                absent = suspended & history["close"].isna() & history["amount"].isna() & history["volume"].isna()
                if absent.to_numpy().any():
                    permitted = pre_listing | absent
                    if exploratory_history:
                        # Use the same observed-only rolling window as a suspension
                        # during the run. Never synthesize a price, volume or return.
                        warmup_suspensions = int(absent.to_numpy().sum())
                        journal_identity["warmup_suspended_cells"] = warmup_suspensions
                    else:
                        suspended_history = absent
            for name, frame in history.items():
                if not frame.columns.equals(codes) or np.isinf(frame.to_numpy()).any() or (frame.isna() & ~permitted).any().any():
                    if exploratory_history and frame.columns.equals(codes):
                        unknown = (frame.isna() & ~permitted) | np.isinf(frame)
                        if unknown.any().any():
                            a, b = np.argwhere(unknown.to_numpy())[0]
                            raise PortfolioExecutionError(
                                f"流动性预热历史 {name} 缺少可核实观测，涉及 {int(unknown.to_numpy().sum())} 个股票日，"
                                f"首处 {frame.index[a].date()} {codes[b]}")
                    raise PortfolioExecutionError(f"流动性预热历史 {name} 缺口或证券轴不一致")
                if (frame<0).any().any() or (name in {"close","adjustment_factor"} and (frame<=0).any().any()):
                    raise PortfolioExecutionError(f"流动性预热历史 {name} 数值非法")
            observed = ~pre_listing & history["adjustment_factor"].notna()
            if {"has_market_row", "is_suspended"} <= _fields(history_panel):
                prior_rows = history_panel.tail(IMPACT_WINDOW)
                observed &= (_field(prior_rows, "has_market_row").eq(True)
                             & _field(prior_rows, "is_suspended").eq(False))
                history["observed"] = observed
            liquidity_amount = pd.concat([history["amount"].where(observed), liquidity_amount])
            liquidity_volume = pd.concat([history["volume"].where(observed), liquidity_volume])
            liquidity_close = pd.concat([history["close"].where(observed), liquidity_close])
            journal_identity['liquidity_history_hash']=content_hash({k:_prediction_hash(v) for k,v in history.items()})
    adv20, adv20_shares, sigma20, adv_counts, return_counts = _impact_inputs(
        liquidity_close, liquidity_amount, liquidity_volume, dates)
    history_counts = np.minimum(adv_counts, return_counts)
    journal_identity["impact_input_version"] = IMPACT_INPUT_VERSION
    universe = frames["universe_member"].fillna(False).astype(bool)
    listed = frames["is_listed"]
    delisted = frames["is_delisted"]
    # A signal that has no same-day market row/close cannot be valued at t close
    # and is therefore ineligible for a new target.  Existing holdings are handled
    # separately with a disclosed stale valuation mark.
    signal_observable = (frames["has_market_row"].fillna(False).astype(bool)
                         & frames["close"].notna() & adj.notna())
    eligible = (universe & listed.fillna(False).astype(bool)
                & ~delisted.fillna(True).astype(bool) & signal_observable)
    # The axes above have been validated. Cache scalar inputs for the repeated
    # per-stock market-bar reconstruction across matched portfolio replays.
    field_values = {name: frame.to_numpy(copy=False) for name,frame in frames.items()}
    raw_values = {name: frame.to_numpy(copy=False) for name,frame in raw.items()}
    col_index = {code: j for j,code in enumerate(codes)}
    amount_checks = {} if research_floor else None
    state_conflicts = []
    state_uncertainties: list[dict[str, Any]] = []
    state_uncertainty_keys: set[tuple[str, str, str]] = set()
    stale_signal_valuations: list[dict[str, Any]] = []

    def conservative_flag(value: Any, *, name: str, day: pd.Timestamp,
                          code: str, unknown_value: bool, effect: str) -> bool:
        """Map an unknown buy-risk flag to a blocking value and disclose it.

        ST and suspension are asymmetric: treating an unknown as ``True`` blocks
        a new buy while ST still permits a risk exit.  This is a fail-closed
        execution decision, not an imputation that the stock was actually ST or
        suspended.
        """
        if pd.isna(value):
            key = (day.date().isoformat(), code, name)
            if key not in state_uncertainty_keys:
                state_uncertainty_keys.add(key)
                state_uncertainties.append({
                    "date": key[0], "instrument": code, "field": name,
                    "observed": None, "conservative_value": bool(unknown_value),
                    "effect": effect, "certified_actual_state": False,
                })
            return bool(unknown_value)
        return bool(value)
    action_by = {} if settlement is not None else _corporate_actions(corporate_actions)
    signal_locs = list(range(0, len(dates) - 1, hold))
    signal_set = set(signal_locs)

    prior = PortfolioState(asof_date=dates[0].date(),
                           cash_cents=policy.capital_cents,
                           positions={}, cost_basis_cents={})
    open_orders: tuple = ()
    results: list[DayResult] = []
    short_history_fills = []
    capacity_points: list[float] = []
    cal = default_stamp_calendar()

    for i in range(len(dates) - 1):
        t, e = dates[i], dates[i + 1]
        signal_rows: list[SignalRow] = []
        signal_codes: set[str] = set()
        if i in signal_set:
            row = scores.iloc[i]
            ok = eligible.iloc[i] & row.notna() & np.isfinite(row)
            if suspended_history is not None and i < 20:
                gaps = suspended_history.tail(20 - i).any() & ok
                if gaps.any():
                    raise PortfolioExecutionError(
                        f"{t.date()} {gaps[gaps].index[0]} 流动性预热历史含停牌缺口")
            for code in codes[ok.to_numpy(dtype=bool)]:
                signal_codes.add(code)
                signal_rows.append(SignalRow(
                    date=t.date(), instrument=code, score=float(row[code]),
                    model_id="portfolio_layer", fold_id="runtime",
                    prediction_hash=factor_hash,
                ))
            ranked = sorted(signal_rows, key=lambda r: (-r.score, r.instrument))
            chosen = ranked[:min(policy.top_n or len(ranked), len(ranked))]
            if chosen and target_allocator is None:
                w = 1.0 / len(chosen)
                for r in chosen:
                    a = adv20.at[t, r.instrument]
                    if pd.notna(a) and float(a) > 0:
                        capacity_points.append(policy.participation_rate * float(a) / w)

        needed = (signal_codes | set(prior.positions)
                  | {o.instrument for o in open_orders})
        if settlement is not None:
            needed |= settlement.rights.instruments
            needed |= {r["instrument"] for r in settlement.rows if r["ex_date"] == e.date().isoformat()}
        bars_t: dict[str, MarketBar] = {}
        bars_e: dict[str, MarketBar] = {}
        states: dict[str, InstrumentState] = {}
        liquidity: dict[str, LiquiditySnapshot] = {}

        def make_bar(day_i: int, code: str) -> MarketBar | None:
            day = dates[day_i]
            if strict and day_i == i + 1:
                from .strict_execution_inputs import opening_bar
                if (day, code) not in opening:
                    raise PortfolioExecutionError(f"开盘观测缺失: {day.date()} {code}")
                return opening_bar(opening[day, code])
            j = col_index[code]
            if not _bool(field_values["has_market_row"][day_i,j],
                         name="has_market_row", day=day, code=code):
                return None
            if asof_volume and day_i == i + 1 and not _bool(
                    field_values["limit_status_known"][day_i,j],
                    name="limit_status_known", day=day, code=code):
                raise PortfolioExecutionError(f"{day.date()} {code} 涨跌停状态缺失，不能当作可成交")
            vals = {k: _price(v[day_i,j]) for k,v in raw_values.items()}
            vol = _price(field_values["volume"][day_i,j])
            amt = _price(field_values["amount"][day_i,j])
            if any(v is None for v in vals.values()) or vol is None or amt is None:
                return None
            # 复权价/因子反算可能产生亚分小数；真实委托价与严格账本统一到分。
            vals = {k: _cent_price(v) for k, v in vals.items()}
            one_up = _bool(field_values["is_one_price_limit_up"][day_i,j],
                           name="is_one_price_limit_up", day=day, code=code)
            one_dn = _bool(field_values["is_one_price_limit_down"][day_i,j],
                           name="is_one_price_limit_down", day=day, code=code)
            suspended = conservative_flag(
                field_values["is_suspended"][day_i,j], name="is_suspended",
                day=day, code=code, unknown_value=True,
                effect="block execution on unknown suspension state")
            rec = {"date": day.date(), "instrument": code,
                   "open": vals["open"], "high": vals["high"],
                   "low": vals["low"], "close": vals["close"],
                   "volume": int(round(vol)), "amount": float(amt),
                   "limit_up": vals["open"] if one_up else None,
                   "limit_down": vals["open"] if one_dn else None,
                   "is_suspended": suspended}
            return MarketBar.from_record(rec, research_amount_checks=amount_checks)

        for code in sorted(needed):
            bt = make_bar(i, code)
            be = make_bar(i + 1, code)
            if bt is None and code in prior.positions:
                # A suspended/no-row holding still needs a decision-time book
                # value.  Use only the last observable raw close as a stale
                # valuation mark; it is never inserted into bars_exec and cannot
                # create a fill.  This avoids turning a missing market row into a
                # fictitious trade while keeping the cash/equity identity defined.
                hist = raw["close"].loc[:t, code].dropna()
                if hist.empty:
                    raise PortfolioExecutionError(
                        f"持仓 {code} 在 {t.date()} 无当日行情且没有历史收盘估值")
                px = _cent_price(float(hist.iloc[-1]))
                bt = MarketBar.from_record({
                    "date": t.date(), "instrument": code,
                    "open": px, "high": px, "low": px, "close": px,
                    "volume": 0, "amount": 0.0, "is_suspended": True,
                })
                stale_signal_valuations.append({
                    "date": t.date().isoformat(), "instrument": code,
                    "close_price_cny": px,
                    "source_date": pd.Timestamp(hist.index[-1]).date().isoformat(),
                    "purpose": "valuation_only",
                    "executable_price": False,
                })
            if bt is not None:
                bars_t[code] = bt
            if be is not None:
                bars_e[code] = be
            ld = frames["listing_date"].at[e, code]
            if pd.isna(ld):
                raise PortfolioExecutionError(f"listing_date[{e.date()},{code}] 缺失")
            is_listed = (opening[e, code]['listed'] if strict else
                         _bool(listed.at[e, code], name="is_listed", day=e, code=code))
            is_delisted = (not is_listed if strict else
                           _bool(delisted.at[e, code], name="is_delisted", day=e, code=code))
            if not strict and is_delisted and be is not None:
                state_conflicts.append({"date": e.date().isoformat(), "instrument": code,
                                       "reason": "退市标识与有效日行情同时存在，需核验；本次采用零回收情景"})
            is_suspended = opening[e, code]['suspended'] if strict else conservative_flag(
                frames["is_suspended"].at[e, code], name="is_suspended",
                day=e, code=code, unknown_value=True,
                effect="block execution on unknown suspension state")
            st_flag = opening[e, code]['st'] if strict else conservative_flag(
                frames["is_st"].at[e, code], name="is_st", day=e, code=code,
                unknown_value=True,
                effect="block new buy; risk exit remains allowed")
            member = _bool(universe.at[t if strict else e, code], name="universe_member", day=t if strict else e, code=code)
            states[code] = InstrumentState.from_record({
                "date": e.date(), "instrument": code,
                "listed": bool(is_listed and not is_delisted),
                "st": st_flag,
                "suspended": is_suspended,
                "board": derive_board(code).value, "lot_size": policy.lot_size,
                "currency": "CNY", "listing_date": pd.Timestamp(ld).date(),
                "buy_allowed": bool(member and is_listed and not is_delisted),
                "sell_allowed": bool(is_listed and not is_delisted),
            })
            if strict:
                observed = opening[e, code]
                # Replace retrospective execution-day risk flags entirely.
                states[code] = InstrumentState.from_record({
                    "date": e.date(), "instrument": code,
                    "listed": observed["listed"], "st": observed["st"],
                    "suspended": observed["suspended"],
                    "board": derive_board(code).value, "lot_size": policy.lot_size,
                    "currency": "CNY", "listing_date": pd.Timestamp(ld).date(),
                    "buy_allowed": bool(observed["buy_allowed"] and universe.at[t, code]),
                    "sell_allowed": observed["sell_allowed"],
                })
            if stress is not None:
                buy, sell, reasons = match_constraints(be.open_c if be else None,
                    panel.at[e, ('price_limit_up', code)], panel.at[e, ('price_limit_down', code)],
                    panel.at[e, ('opening_reference_price', code)], stress)
                states[code] = replace(states[code], buy_allowed=states[code].buy_allowed and buy,
                                       sell_allowed=states[code].sell_allowed and sell)
                if reasons:
                    stress_events.append({'date': e.date().isoformat(), 'instrument': code, 'reasons': reasons})
            a = adv20.at[t, code]
            sig = sigma20.at[t, code]
            hist = int(history_counts[i,col_index[code]])
            # The frozen snapshot schema requires finite numeric fields. Only
            # the short-history branch may use placeholders: core returns the
            # cap before reading either input. Measured zero sigma remains valid.
            if hist >= MIN_IMPACT_OBS and not (
                    math.isfinite(a) and a > 0 and math.isfinite(sig) and sig >= 0):
                raise PortfolioExecutionError(f"{t.date()} {code} 冲击成本估计值无效")
            liquidity[code] = LiquiditySnapshot(
                instrument=code, asof_date=t.date(), adv20_cny=float(a) if pd.notna(a) else 1.0,
                sigma20=float(sig) if pd.notna(sig) else 0.0, history_days=hist)

        day_actions = [a for a in action_by.get(e.date(), ())
                       if a.instrument in prior.positions]
        noncash = (settlement.receivable_cents + settlement.rights.last_value_cents) if settlement else 0
        saleable = None
        if settlement is not None:
            try:
                residual_prices = ({code: float(panel.at[e, ('opening_reference_price', code)])
                                    for code in codes if pd.notna(panel.at[e, ('opening_reference_price', code)])}
                                   if fractional_policy != 'require_exact' and 'opening_reference_price' in _fields(panel) else None)
                day_actions, saleable = settlement.before_open(e.date(), prior.positions,
                                                              residual_prices_cny=residual_prices)
            except ValueError as exc:
                raise PortfolioExecutionError(str(exc)) from exc
        # 退市日没有可信清算价时采用协议冻结的零回收核销；这比沿用最后收盘价
        # 形成“幽灵资产”更保守，也使退市损失进入 gross 与 net 的同一成交世界。
        for code in sorted(prior.positions):
            if strict:
                if code in states and not states[code].listed:
                    raise PortfolioExecutionError("严格回放遇终止上市状态：需真实处置证据")
                continue
            if code in states and bool(delisted.at[e, code]):
                day_actions.append(CorporateAction.from_record({
                    "ex_date": e.date().isoformat(), "instrument": code,
                    "kind": "DELISTING_WRITEOFF",
                }))
        day_actions.extend(tax_actions.get(e.date().isoformat(), []))
        try:
            sizing = None
            if strict:
                rules = protocol.get('order_size_rules', {})
                sizing = {}
                for code in needed:
                    board = derive_board(code).value
                    if board not in rules:
                        raise PortfolioExecutionError(f"严格协议未冻结 {board} 申报数量规则")
                    sizing[code] = tuple(rules[board])
            optimized_weights = None
            if target_allocator is not None and i in signal_set:
                if noncash:
                    raise PortfolioExecutionError("组合优化暂不支持非现金待结算权益；禁止忽略风险敞口")
                marked = {code: prior.positions[code]*bars_t[code].close_c for code in prior.positions}
                equity = prior.cash_cents + sum(marked.values())
                if equity <= 0:
                    raise PortfolioExecutionError("优化前实际账户净值非正")
                optimized_weights, allocation_audit = target_allocator(
                    date=t, scores=scores.iloc[i].copy(),
                    previous={code: value/equity for code, value in marked.items()},
                    eligible=frozenset(signal_codes), initial=(i == 0))
                # Validate before capacity or ledger calculations. No Top-N re-ranking.
                from .execution_core import build_targets
                targets = build_targets(signal_rows, policy, target_weights=optimized_weights)
                if abs(sum(r.weight for r in targets)-1) > 1e-7:
                    raise PortfolioExecutionError("优化组合须全额配置，目标权重之和不为1")
                allocation_audits.append({"date": str(t.date()), "weights": dict(optimized_weights),
                                          "diagnostics": allocation_audit})
                for target in targets:
                    a = adv20.at[t, target.instrument]
                    if pd.notna(a) and float(a) > 0:
                        capacity_points.append(policy.participation_rate * float(a)/target.weight)
            res = run_day(
                signal_date=t.date(), exec_date=e.date(), signals=tuple(signal_rows),
                prior=prior, bars_signal=bars_t, bars_exec=bars_e,
                target_weights=optimized_weights,
                states_exec=states, liquidity=liquidity,
                prior_orders=open_orders,
                actions=tuple(day_actions),
                exploratory_fraction_floor=research_floor,
                policy=policy, calendar=cal,
                sellable_positions=saleable,
                decision_prices=({code: bar.close_c for code, bar in bars_t.items()} if strict or stress is not None else None),
                noncash_equity_cents=noncash,
                order_size_rules=sizing,
                force_rebalance=bool((strict or stress is not None) and i in signal_set),
                extra_slippage_ticks=stress['extra_ticks'] if stress is not None else 0,
                participation_volume=({code: opening[e, code]["auction_volume_shares"] for code in needed}
                    if strict else {code: int(adv20_shares.at[t, code] * (stress['capacity_fraction'] if stress is not None else 1))
                    if pd.notna(adv20_shares.at[t, code]) else 0
                    for code in needed} if asof_volume else None))
        except ExecutionInputError as exc:
            partial = None
            if results:
                from .trade_journal import build_journal
                last_visible = raw['close'].ffill()
                marks = {r.exec_date.isoformat(): {c: int(round(float(last_visible.at[
                    pd.Timestamp(r.exec_date), c]) * 100)) for c in r.positions_end} for r in results}
                stale = {r.exec_date.isoformat(): [c for c in r.positions_end if pd.isna(
                    raw['close'].at[pd.Timestamp(r.exec_date), c])] for r in results}
                partial = build_journal(results, initial_cash_cents=policy.capital_cents,
                    initial_date=dates[0].date().isoformat(), valuation_prices=marks,
                    identity=journal_identity, stale_marks=stale)
                partial.update(complete=False, blocked_date=e.date().isoformat(),
                               requested_end=dates[-1].date().isoformat(), stop_reason=str(exc))
                partial['sha256'] = content_hash({k:v for k,v in partial.items() if k != 'sha256'})
            raise PortfolioExecutionError(str(exc), partial_journal=partial) from exc
        results.append(res)
        for fill in res.fills:
            j = col_index[fill.instrument]
            if history_counts[i, j] < MIN_IMPACT_OBS:
                short_history_fills.append({
                    "signal_date": t.date().isoformat(), "exec_date": e.date().isoformat(),
                    "instrument": fill.instrument, "order_id": fill.order_id,
                    "amount_obs": int(adv_counts[i, j]), "return_obs": int(return_counts[i, j]),
                    "impact_cents": fill.impact_cents,
                })
        if settlement is not None:
            settlement_daily[e.date().isoformat()] = settlement.after_close(e.date(), res.positions_end, prices={c: float(raw["close"].loc[:e, c].ffill().iloc[-1]) for c in settlement.rights.instruments})
        prior = PortfolioState(asof_date=e.date(), cash_cents=res.cash_row.end_cents,
                               positions=dict(res.positions_end),
                               cost_basis_cents=dict(res.cost_basis_end))
        open_orders = tuple(o for o in res.orders
                            if o.status in (OrderStatus.OUTSTANDING, OrderStatus.PARTIAL)
                            and o.outstanding_qty > 0)

    ever_held = sorted({c for r in results for c in r.positions_end})
    val_ffill = raw["close"].ffill()
    val_prices: dict[str, dict[str, int]] = {}
    for r in results:
        day = pd.Timestamp(r.exec_date)
        vals = {}
        for code in r.positions_end:
            p = _price(val_ffill.at[day, code])
            if p is None:
                raise PortfolioExecutionError(f"持仓估值缺价格: {day.date()} {code}")
            vals[code] = int(round(p * 100))
        val_prices[r.exec_date.isoformat()] = vals
    acct = recompute_account(results, policy.capital_cents, {}, val_prices,
                             initial_val_prices={}, initial_asof=dates[0].date())
    net_rows = acct["equity_series"]
    gross_rows = _gross_equity(results, initial_cash_cents=policy.capital_cents,
                               val_prices=val_prices,
                               initial_asof=dates[0].date().isoformat())
    for series in (net_rows, gross_rows):
        for row in series:
            sd = settlement_daily.get(str(row["date"]), {})
            row["equity_cents"] += sd.get("receivable_cents", 0) + sd.get('rights', {}).get('pending_value_cents', 0)
    net_perf, gross_perf = perf_stats(net_rows), perf_stats(gross_rows)
    costs = cost_stats(results, net_rows[-1]["equity_cents"],
                       policy.commission_rate_bps, policy.minimum_commission_cents)
    terminals = _terminal_orders(results)
    intent_value = sum(o.intent_qty * o.ref_price_cents for o in terminals.values())
    unfilled_value = sum((o.cancelled_qty + o.outstanding_qty) * o.ref_price_cents
                         for o in terminals.values())
    fill_ref = sum(f.fill_qty * f.ref_price_cents
                   for r in results for f in r.fills)
    combined_nonimpact = int(costs["slippage_cents"])
    denom = friction["combined_nonimpact_bps"]
    spread_cents = int(round(combined_nonimpact * friction["spread_bps"] / denom)) \
        if denom > 0 else 0
    slippage_cents = combined_nonimpact - spread_cents
    blocked_buy_reasons = {LedgerReason.SUSPENDED, LedgerReason.LIMIT_UP,
                           LedgerReason.NEW_LISTING, LedgerReason.ST,
                           LedgerReason.DELISTED, LedgerReason.BUY_FORBIDDEN}
    blocked_sell_reasons = {LedgerReason.SUSPENDED, LedgerReason.LIMIT_DOWN,
                            LedgerReason.DELISTED, LedgerReason.SELL_FORBIDDEN}
    blocked_buy = sum(1 for r in results for o in r.orders
                      if o.side is Side.BUY and o.reason in blocked_buy_reasons
                      and o.outstanding_qty > 0)
    blocked_sell = sum(1 for r in results for o in r.orders
                       if o.side is Side.SELL and o.reason in blocked_sell_reasons
                       and o.outstanding_qty > 0)
    horizon_failed = sum(1 for o in terminals.values()
                         if o.reason is LedgerReason.HORIZON_EXPIRED)
    partial = sum(1 for o in terminals.values() if 0 < o.fill_qty < o.intent_qty)
    final_eq = net_rows[-1]["equity_cents"]
    writeoffs = [a for r in results for a in (r.corp_actions_applied or ())
                 if a.get("kind") == "DELISTING_WRITEOFF"]
    writeoff_basis_cents = -sum(int(a.get("basis_cents", 0)) for a in writeoffs)
    capacity = float(np.percentile(capacity_points, 10)) if capacity_points else None
    # IC 使用供应商总回报复权的 open/close，组合则用 raw 价格+公司行动。
    # 两者都覆盖分红送转，避免原始价格在除权日制造虚假负收益。
    ic = _rank_ic(scores, frames["open"].astype(float),
                  frames["close"].astype(float), eligible, signal_locs, hold)
    initial = float(policy.capital_cents)
    cost_detail = {
        "commission_cny": costs["commission_cents"] / 100,
        "stamp_tax_cny": costs["stamp_tax_cents"] / 100,
        "spread_cny": spread_cents / 100,
        "slippage_cny": slippage_cents / 100,
        "impact_cny": costs["impact_cents"] / 100,
        "total_cny": costs["total_cost_cents"] / 100,
        "total_bps_of_initial_capital": costs["total_cost_cents"] / initial * 1e4,
    }
    summary = {
        "gross_return": gross_perf["total_return"],
        "net_return": net_perf["total_return"],
        "turnover": fill_ref / initial,
        "commission": costs["commission_cents"] / initial,
        "stamp_tax": costs["stamp_tax_cents"] / initial,
        "spread_cost": spread_cents / initial,
        "slippage_cost": slippage_cents / initial,
        "impact_cost": costs["impact_cents"] / initial,
        "unfilled_weight": unfilled_value / intent_value if intent_value else 0.0,
        "cash_weight": results[-1].cash_row.end_cents / final_eq if final_eq else None,
        "blocked_buy_count": int(blocked_buy),
        "blocked_sell_count": int(blocked_sell),
        "capacity_estimate": capacity,
        "delisting_writeoff_count": int(len(writeoffs)),
        "delisting_writeoff": writeoff_basis_cents / initial,
    }
    from .trade_journal import build_journal
    from .execution_schema import _encode
    journal = build_journal(results, initial_cash_cents=policy.capital_cents,
        initial_date=dates[0].date().isoformat(), valuation_prices=val_prices,
        identity=journal_identity,
        settlement=settlement_daily if settlement is not None else None,
        stale_marks={r.exec_date.isoformat(): [c for c in r.positions_end
                     if pd.isna(raw['close'].at[pd.Timestamp(r.exec_date), c])]
                     for r in results})
    result = {
        "schema": SCHEMA, "status": "COMPUTED",
        "allocation": {"method": "constrained_optimizer" if target_allocator is not None else "top_n_equal",
                       "identity": allocation_identity, "decisions": allocation_audits,
                       "target_constraints_are_fill_guarantees": False},
        "protocol_ref": ref, "protocol_hash": (content_hash({"execution": protocol, "allocation": allocation_identity})
                                                 if allocation_identity is not None else content_hash(protocol)),
        "base_execution_protocol_hash": content_hash(protocol),
        "factor_hash": factor_hash, "date_start": dates[0].date().isoformat(),
        "date_end": dates[-1].date().isoformat(), "n_days": len(results),
        "summary": summary,
        "trade_journal": journal,
        "universe_coverage": coverage,
        "execution_data_quality": data_quality,
        "execution_evidence": {"status": "insufficient", "opening_fill_certified": False,
            "state_conflicts": state_conflicts,
            "state_uncertainties": state_uncertainties,
            "stale_signal_valuations": stale_signal_valuations,
            "reason": "日线事后代理无法认证开盘真实成交；未知 ST/停牌按阻断值处理并逐条留痕，退市冲突逐条保留"},
        "metrics_units": {
            "gross_return": "decimal cumulative return",
            "net_return": "decimal cumulative return",
            "turnover": "sum absolute executed reference notional / initial capital",
            "commission": "cost / initial capital", "stamp_tax": "cost / initial capital",
            "spread_cost": "cost / initial capital", "slippage_cost": "cost / initial capital",
            "impact_cost": "cost / initial capital", "unfilled_weight": "terminal unfilled intent value / intent value",
            "cash_weight": "final cash / final net equity", "capacity_estimate": "CNY, 10th percentile ADV participation capacity",
            "delisting_writeoff": "written-off cost basis / initial capital; zero-recovery conservative scenario",
        },
        "factor_ic": ic,
        "portfolio": {
            "gross": gross_perf, "net": net_perf,
            "actual_fill_count": sum(len(r.fills) for r in results),
            "unique_order_count": len(terminals), "partial_order_count": partial,
            "rebalance_failure_count": horizon_failed,
            "delayed_order_count": sum(1 for o in terminals.values() if o.attempts > 1),
            "open_order_count_end": len(open_orders),
            "ever_held_count": len(ever_held),
            "delisting_writeoff_count": int(len(writeoffs)),
            "delisting_writeoff_basis_cny": writeoff_basis_cents / 100,
        },
        "cost_detail": cost_detail,
        "capacity": {
            "estimate_cny": capacity, "quantile": 0.10,
            "observations": len(capacity_points),
            "participation_rate": policy.participation_rate,
            "method": "p10(participation_rate * ADV20_asof_t / target_weight)",
            "note": "日线冲击情景容量，不是逐笔实盘容量承诺",
        },
        "execution": {
            "signal_time": "t_close", "entry_time": "t+1_open",
            "rebalance_days": hold, "top_n": policy.top_n if target_allocator is None else None,
            "target_source": "optimizer" if target_allocator is not None else "top_n_equal",
            "capital_cny": cap, "lot_size": policy.lot_size,
            "order_horizon_days": policy.order_horizon_days,
            "friction_bps_per_edge": friction,
            "corporate_action_rows": len(corporate_actions),
            **({"research_amount_checks": list(amount_checks.values()), "research_fractional_events": [
                {"date": str(r.exec_date), **a} for r in results for a in (r.corp_actions_applied or ())
                if a.get("fractional_policy") == "research_floor_unverified"
            ]} if research_floor else {}),
            "fractional_share_policy": (
                "exploratory scenario: unverified fractional shares rounded down, no cash assumed"
                if research_floor else
                "event-specific only; unknown non-integral entitlements fail closed; "
                "market-tail allocations use a disclosed floor lower-bound and are not account-certified"
            ),
            "participation_volume": ("ADV20 shares as of prior close; fewer than 5 observations => zero capacity"
                                     if asof_volume else "legacy execution-day total volume"),
            "limit_state_timing": "retrospective full-day one-price proxy, unavailable at opening; not an opening fill guarantee",
            "missing_limit_status": ("fail closed for execution-day market rows" if asof_volume
                                     else "legacy flags do not distinguish missing status"),
            "price_basis": "raw OHLC reconstructed from adjusted price / adjustment_factor",
            "impact_history": {
                "version": IMPACT_INPUT_VERSION, "asof": "signal_close",
                "sigma_basis": "panel_adjusted_close_simple_returns", "ddof": 1,
                "window": IMPACT_WINDOW, "minimum_obs": MIN_IMPACT_OBS,
                "cap_bps": policy.impact_cap_bps,
                **({"warmup_suspended_cells": warmup_suspensions} if exploratory_history else {}),
                "short_history_fill_count": len(short_history_fills),
                "short_history_impact_cny": sum(f["impact_cents"] for f in short_history_fills) / 100,
                "short_history_fills": short_history_fills,
            },
            "valuation": "raw close; suspended day carries last visible close for mark only",
            "delisting": "PIT-confirmed delisting without verified settlement price is written off at zero recovery",
        },
        "evidence_chain": {
            "factor_ic": ic.get("mean_rankic"),
            "portfolio_gross_return": summary["gross_return"],
            "turnover": summary["turnover"],
            "transaction_cost": 1.0 + summary["gross_return"] - (1.0 + summary["net_return"]),
            "portfolio_net_return": summary["net_return"],
            "capacity_cny": capacity,
            "same_pool_window_execution_time": True,
        },
        "claim_boundary": (
            "结果仅适用于本 protocol、日期、股票池、PIT 数据版本和成本情景；"
            "一字板判定使用执行日全天事后数据，非开盘可知；缺少开盘盘口及部分停牌时点；"
            "日线冲击/滑点为协议情景，不等同券商逐笔成交回放。"
        ),
    }
    from .portfolio_evaluation import evaluate_portfolio
    if stress is not None:
        result['daily_stress'] = {'config': stress, 'events': stress_events,
            'opening_fill_certified': False, 'formal_evaluation_authorized': False,
            'capacity_basis': 'previous-close ADV20 shares times scenario fraction; not observed auction volume',
            'tick_size_cny': .01, 'ticks_are_additional_to_existing_protocol_costs': True,
            'account_model': 'same constraints, separately funded counterfactual accounts',
            'corporate_action_boundary': 'input scenario retained; missing entitlement and investor tax certification not established'}
        result['claim_boundary'] = 'Development daily-data stress scenario only; retrospective daily states, unverified corporate actions and historical universe remain limitations. No auction fill or forward certification.'
    if strict:
        result["execution_evidence"].update(
            status="SOURCE_BOUND_AUCTION_SIMULATION", opening_fill_certified=False,
            reason="开盘观测约束的参与率模拟；没有券商订单回执和队列优先级，不认证实盘成交")
        result["execution"].update(
            participation_volume="observed 09:25 auction shares; matcher only",
            limit_state_timing="opening auction state, no execution-day high/low",
            order_quantity="prior close decision price; frozen before opening outcome",
            settlement="record-date rights; ex-date receivable; payment-date cash; share-availability locks")
        result["claim_boundary"] = "有来源的开盘集合竞价模拟；股票池历史公告、券商成交及前向独立性需分别认证"
        result["settlement_audit"] = settlement.audit
    result['analytics'] = evaluate_portfolio(result)
    return result


def safe_portfolio_execution(*args, **kwargs) -> dict[str, Any]:
    """网页/编排器入口：证据不足时返回结构化拒绝，不回退理想组合。"""
    try:
        return run_portfolio_execution(*args, **kwargs)
    except (PortfolioExecutionError, ExecutionInputError, KeyError, ValueError) as exc:
        return {
            "schema": SCHEMA, "status": "INSUFFICIENT_EXECUTION_EVIDENCE",
            "reason": str(exc)[:500],
            "trade_journal": getattr(exc, "partial_journal", None),
            "execution_evidence": {"status": "insufficient", "opening_fill_certified": False},
            "summary": {k: None for k in (
                "gross_return", "net_return", "turnover", "commission", "stamp_tax",
                "spread_cost", "slippage_cost", "impact_cost", "unfilled_weight",
                "cash_weight", "blocked_buy_count", "blocked_sell_count",
                "capacity_estimate", "delisting_writeoff_count",
                "delisting_writeoff")},
            "claim_boundary": "执行中止；若有账本，仅覆盖中止前已对账日期，不代表完整请求区间。不得据此前缀计算完整回测业绩。",
        }


__all__ = ["PortfolioExecutionError", "REQUIRED_FIELDS",
           "run_portfolio_execution", "safe_portfolio_execution"]
