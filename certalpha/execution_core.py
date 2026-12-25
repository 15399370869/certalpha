# -*- coding: utf-8 -*-
"""C1 执行仿真核心 — 纯函数状态机 (协议 §5/§6/§7 + amendments[0..2]).

纯度契约 (G1): 零文件IO / 零网络 / 零标签读取 / 零全局可变状态;
同输入 + 同 policy + 同日历 → to_bytes 逐字节一致 (含多进程)。

时点纪律 (SIG1-PIT):
  * 目标、Δw、可执行权益只用 signal_date 收盘 (prior 状态 × bars_signal close,
    公司行动在 exec 日盘前 — 决策估值严禁混入行动后状态);
  * 执行资格与成交量封顶用 exec_date 的状态与 bar;
  * 冲击数据 asof = signal_date 收盘 (协议 impact_data_asof=t_close)。

冻结口径 (改协议不改码, 逐条见协议 amendments):
  * targets: k=max(1, floor(p×N)) 精确十进制取整, 等权 1/k (修订②);
  * intent_value=round_half_up(Δw×equity(t−)) 到分; equity=Σqty×close(t)+现金 (修订①③);
  * 买: 手数地板; 卖: full_exit(target==0 或 |intent|≥pos_value) 允许尾仓, 否则手数地板 (修订③);
  * 资格矩阵序: suspended→limit_up→limit_down→new_listing→st→cash→participation (协议数组序);
  * 执行日缺 bar 行 → SUSPENDED 阻塞结转; 持仓估值缺 t close bar → E016;
    可成交单缺 liquidity → E016 (修订③④);
  * 同票参与率竞争: 先卖后买; 卖序=(signal_date,instrument,order_id),
    买序=(-Δw,instrument,order_id) (协议 cash_priority + 修订③①);
  * 成交价=round(ref×(1±(滑点+冲击)/1e4)) 单次舍入; V0=ref×intent; 归因按比例分摊残差入冲击 (修订②);
  * 佣金/印花税只对实际成交计提, 按订单不合单 (协议 §7.1 预注册);
  * 公司行动: ex_date==exec_date 盘前先于撮合 (src=scenario, core docstring);
  * horizon=执行尝试次数 (建单日=1), 达 order_horizon_days 未尽 → HORIZON_EXPIRED 结清;
  * 输出排序: orders/fills/fees=(exec_date, side_rank SELL<BUY, instrument, order_id),
    targets=(signal_date, instrument) — 序列化键序固定 (协议 output_sort)。

M5/M8 外部禁令: 零外部数据模块、零DB、零未授权绝对路径、零 bfill/fillna(0)/负shift/np.roll。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date as _Date
from decimal import ROUND_FLOOR, Decimal
from typing import Any, Mapping, Sequence

from certalpha.execution_rates import RateCalendar, commission_cents
from certalpha.execution_schema import (
    CashRow,
    CorporateAction,
    ErrorCode,
    ExecutionInputError,
    ExecutionPolicy,
    FeeRecord,
    Fill,
    InstrumentState,
    LedgerReason,
    LiquiditySnapshot,
    MarketBar,
    Order,
    OrderStatus,
    PortfolioState,
    Side,
    SignalRow,
    Target,
    _date as _parse_date,
    canonical_bytes,
    ensure_unique_keys,
    require_key,
    round_half_up_to_cent,
)


# --------------------------------------------------------------------------- #
# 纯工具
# --------------------------------------------------------------------------- #
def _floor_lot(qty: int, lot: int) -> int:
    """向可执行方向(不放大)取整到手数。"""
    if lot <= 0:
        raise ExecutionInputError(ErrorCode.E004_UNIT, f"lot 须>0: {lot}")
    if qty < 0:
        raise ExecutionInputError(ErrorCode.E007_NEG_VOLUME, f"qty 不得为负: {qty}")
    return (qty // lot) * lot


def _participation_cap(volume: int, rate: float) -> int:
    """参与率封顶股数 = floor(volume × rate) (协议: 执行日当日成交量参与)。"""
    if volume < 0:
        raise ExecutionInputError(ErrorCode.E007_NEG_VOLUME, f"volume 不得为负: {volume}")
    if not (0 < rate <= 1):
        raise ExecutionInputError(ErrorCode.E004_UNIT, f"participation_rate 须∈(0,1]: {rate}")
    return int((Decimal(volume) * Decimal(str(rate))).to_integral_value(rounding=ROUND_FLOOR))


def _impact_bps(policy: ExecutionPolicy, liq: LiquiditySnapshot, v0_cents: int) -> float:
    """§7.4 冲击 = min(cap, k×σ20×sqrt(V0/ADV20)×1e4); V0=ref×intent (修订②)。
    history_days<5 → 直接用 cap (协议 min_5d_est)。"""
    if liq.history_days < 5:
        return policy.impact_cap_bps
    if v0_cents < 0:
        raise ExecutionInputError(ErrorCode.E004_UNIT, f"V0 不得为负: {v0_cents}")
    ratio = Decimal(v0_cents) / Decimal(100) / Decimal(str(liq.adv20_cny))
    raw = (Decimal(str(policy.impact_k)) * Decimal(str(liq.sigma20))
           * Decimal(str(math.sqrt(float(ratio)))) * Decimal(10000))
    return float(min(Decimal(str(policy.impact_cap_bps)), raw))


def _fill_price(ref_cents: int, side: Side, slip_bps: float, impact_bps: float) -> int:
    """成交价 = round_half_up(ref × (1 ± (滑点+冲击)/1e4)) — 单次舍入 (修订②); 买+/卖−。"""
    if ref_cents <= 0:
        raise ExecutionInputError(ErrorCode.E006_NEG_PRICE, f"ref_price 须>0: {ref_cents}")
    sign = Decimal(1) if side is Side.BUY else Decimal(-1)
    factor = Decimal(1) + sign * (Decimal(str(slip_bps)) + Decimal(str(impact_bps))) / Decimal(10000)
    return round_half_up_to_cent(Decimal(ref_cents) * factor)


def _attribution(total_cents: int, slip_bps: float, impact_bps: float) -> tuple[int, int]:
    """价格效应归因: 按滑点/冲击 bps 比例分摊, 残差入冲击, 两者和恒等于 total (修订②)。"""
    if total_cents < 0:
        raise ExecutionInputError(ErrorCode.E004_UNIT, f"归因总额不得为负: {total_cents}")
    if total_cents == 0:
        return 0, 0
    denom = float(slip_bps) + float(impact_bps)
    if denom <= 0:
        raise ExecutionInputError(ErrorCode.E004_UNIT,
                                  f"价格效应>0 但滑点+冲击=0: {total_cents}")
    slip_attr = round_half_up_to_cent(
        Decimal(total_cents) * Decimal(str(slip_bps)) / Decimal(str(denom)))
    slip_attr = max(0, min(slip_attr, total_cents))
    return slip_attr, total_cents - slip_attr


def _checked_bar(bars: Mapping[str, MarketBar], inst: str, expect_date: _Date,
                 source: str) -> MarketBar | None:
    """取 bar 并强校验日期=预期 (PIT: 错期/未来 bar 一律 E005 fail-closed)。"""
    bar = bars.get(inst)
    if bar is None:
        return None
    if bar.date != expect_date:
        raise ExecutionInputError(
            ErrorCode.E005_DATE_ORDER,
            f"{source}[{inst}] bar.date={bar.date} != 预期 {expect_date}")
    return bar


def _eligibility_block(
    side: Side,
    state: InstrumentState | None,
    bar: MarketBar | None,
    exec_date: _Date,
    policy: ExecutionPolicy,
) -> LedgerReason:
    """协议资格矩阵 (顺序即标签优先级, 修订② reject_reason_priority)。
    bar=None (执行日缺行) → 按 SUSPENDED 阻塞结转 (修订③④)。"""
    if state is None:
        raise ExecutionInputError(ErrorCode.E016_MISSING_KEY, f"states_exec 缺 {exec_date} 状态")
    if state.date != exec_date:
        raise ExecutionInputError(ErrorCode.E005_DATE_ORDER,
                                  f"state.date={state.date} != exec_date={exec_date}")
    if state.suspended:
        return LedgerReason.SUSPENDED
    if not state.listed:
        return LedgerReason.DELISTED
    if bar is None:
        return LedgerReason.SUSPENDED
    if side is Side.BUY:
        if not state.buy_allowed:
            return LedgerReason.BUY_FORBIDDEN
        if bar.one_word_up():
            return LedgerReason.LIMIT_UP
        if state.listed_days(exec_date) < policy.new_listing_min_days:
            return LedgerReason.NEW_LISTING
        if state.st:
            return LedgerReason.ST
    else:
        if not state.sell_allowed:
            return LedgerReason.SELL_FORBIDDEN
        if bar.one_word_down():
            return LedgerReason.LIMIT_DOWN
    return LedgerReason.NONE


def build_targets(signals: Sequence[SignalRow], policy: ExecutionPolicy,
                  target_weights: Mapping[str, float] | None = None) -> tuple[Target, ...]:
    """§5 targets: 当日宇宙按 score 降序取 k=max(1,floor(p×N)), 等权 1/k (修订②)。

    v1.2 absolute_top_n 覆写 (协议 scenario_enumeration.top1_concentration_stress):
    policy.top_n 非 None 时 k=min(top_n, N) — 单票压力情景 top_n=1;
    Top1 (绝对只数) ≠ Top1% (percentile 0.01), 两模式互斥, 不看 top_percentile。
    """
    rows = tuple(signals)
    if target_weights is not None:
        ensure_unique_keys([(r.date, r.instrument) for r in rows], "signals")
        allowed = {r.instrument: r for r in rows}
        if len({r.date for r in rows}) > 1:
            raise ExecutionInputError(ErrorCode.E005_DATE_ORDER, "目标信号日期不一致")
        weights = {str(k): float(v) for k, v in target_weights.items()}
        if (any(not math.isfinite(v) or v < 0 or v > 1 for v in weights.values())
                or sum(weights.values()) > 1 + 1e-9):
            raise ExecutionInputError(ErrorCode.E015_WEIGHT_SUM, "优化目标权重非法")
        if any(k not in allowed and v > 0 for k, v in weights.items()):
            raise ExecutionInputError(ErrorCode.E016_MISSING_KEY, "优化目标缺少当日有效信号")
        ranked = sorted(((k, v) for k, v in weights.items() if v > 0), key=lambda kv: (-kv[1], kv[0]))
        return tuple(sorted((Target(signal_date=allowed[k].date, instrument=k, weight=v, rank=i+1)
                             for i, (k, v) in enumerate(ranked)), key=lambda r: r.instrument))
    if not rows:
        return ()
    ensure_unique_keys([(r.date, r.instrument) for r in rows], "signals")
    dates = {r.date for r in rows}
    if len(dates) != 1:
        raise ExecutionInputError(ErrorCode.E005_DATE_ORDER,
                                  f"一次 targets 须同一信号日: {sorted(dates)}")
    n = len(rows)
    if policy.top_n is not None:
        k = min(policy.top_n, n)          # 绝对只数模式 (n≥1 → k≥1)
    else:
        k = max(1, int((Decimal(str(policy.top_percentile)) * Decimal(n))
                       .to_integral_value(rounding=ROUND_FLOOR)))
    ranked = sorted(rows, key=lambda r: (-r.score, r.instrument))
    weight = 1.0 / k
    if weight * k > 1.0 + 1e-9:
        raise ExecutionInputError(ErrorCode.E015_WEIGHT_SUM, f"目标权重和>1: {weight * k}")
    out = tuple(
        Target(signal_date=r.date, instrument=r.instrument, weight=weight, rank=i + 1)
        for i, r in enumerate(ranked[:k])
    )
    return tuple(sorted(out, key=lambda t: (t.signal_date, t.instrument)))


# --------------------------------------------------------------------------- #
# 结果对象
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class DayResult:
    """单执行日输出 — 全整数分; to_bytes 为 G1 字节节基准。"""
    signal_date: _Date
    exec_date: _Date
    targets: tuple[Target, ...]
    orders: tuple[Order, ...]
    fills: tuple[Fill, ...]
    fees: tuple[FeeRecord, ...]
    cash_row: CashRow
    positions_end: Mapping[str, int]
    cost_basis_end: Mapping[str, int]
    equity_signal_cents: int | None
    # 已应用的公司行动审计记录(按应用顺序): {instrument, kind, qty, cash_cents, basis_cents}
    # 供 execution_metrics.recompute_account 重放(不得只依赖 cash_row 汇总)。
    corp_actions_applied: tuple[Mapping[str, Any], ...] = ()

    def to_record(self) -> dict[str, Any]:
        def enc(obj: Any) -> Any:
            if isinstance(obj, _Date):
                return obj.isoformat()
            if hasattr(obj, "value") and not isinstance(obj, (str, int, float, bool)):
                return obj.value
            if hasattr(obj, "to_record"):
                return obj.to_record()
            if isinstance(obj, Mapping):
                return {k: enc(obj[k]) for k in sorted(obj)}
            if isinstance(obj, (list, tuple)):
                return [enc(x) for x in obj]
            return obj

        return {
            "signal_date": self.signal_date.isoformat(),
            "exec_date": self.exec_date.isoformat(),
            "equity_signal_cents": self.equity_signal_cents,
            "targets": [enc(t) for t in self.targets],
            "orders": [enc(o) for o in self.orders],
            "fills": [enc(f) for f in self.fills],
            "fees": [enc(f) for f in self.fees],
            "cash_row": enc(self.cash_row),
            "positions_end": enc(self.positions_end),
            "cost_basis_end": enc(self.cost_basis_end),
            "corp_actions_applied": [enc(x) for x in self.corp_actions_applied],
        }

    def to_bytes(self) -> bytes:
        return canonical_bytes(self.to_record())


def _side_rank(side: Side) -> int:
    return 0 if side is Side.SELL else 1  # 输出序: SELL<BUY (协议 output_sort)


# --------------------------------------------------------------------------- #
# 主状态机
# --------------------------------------------------------------------------- #
def run_day(
    signal_date: Any,
    exec_date: Any,
    signals: Sequence[SignalRow],
    prior: PortfolioState,
    bars_signal: Mapping[str, MarketBar],
    bars_exec: Mapping[str, MarketBar],
    states_exec: Mapping[str, InstrumentState],
    liquidity: Mapping[str, LiquiditySnapshot],
    prior_orders: Sequence[Order],
    actions: Sequence[CorporateAction],
    policy: ExecutionPolicy,
    calendar: RateCalendar,
    *, participation_volume: Mapping[str, int] | None = None,
    sellable_positions: Mapping[str, int] | None = None,
    decision_prices: Mapping[str, int] | None = None,
    noncash_equity_cents: int = 0,
    order_size_rules: Mapping[str, tuple[int, int]] | None = None,
    force_rebalance: bool = False,
    extra_slippage_ticks: int = 0,
    target_weights: Mapping[str, float] | None = None,
    exploratory_fraction_floor: bool = False,
) -> DayResult:
    """单执行日: 公司行动(盘前) → 目标/新单 → 资格/手数/参与率/现金封顶 → 撮合 → 费用 → 账务。

    恒等式构造期断言: 订单守恒(E011/skill)、现金恒等(E018)、无负现金(E013)、无负持仓(E014)。
    """
    sd = _parse_date(signal_date, "signal_date")
    if type(extra_slippage_ticks) is not int or extra_slippage_ticks < 0:
        raise ValueError('extra slippage ticks must be a nonnegative integer')
    ed = _parse_date(exec_date, "exec_date")
    if sd >= ed:
        raise ExecutionInputError(ErrorCode.E005_DATE_ORDER,
                                  f"signal_date {sd} 须早于 exec_date {ed}")
    signals = tuple(signals)
    prior_orders = tuple(prior_orders)
    actions = tuple(actions)
    def size_rule(inst):
        minimum, step = (order_size_rules[inst] if order_size_rules is not None
                         else (policy.lot_size, policy.lot_size))
        if any(type(v) is not int or v <= 0 for v in (minimum, step)):
            raise ExecutionInputError(ErrorCode.E004_UNIT, "invalid order sizing rule")
        return minimum, step

    # ---- 0) 输入日期一致性 ----
    for r in signals:
        if r.date != sd:
            raise ExecutionInputError(ErrorCode.E005_DATE_ORDER,
                                      f"信号日 {r.date} != signal_date {sd}")
    for a in actions:
        if a.ex_date != ed:
            raise ExecutionInputError(ErrorCode.E005_DATE_ORDER,
                                      f"公司行动 ex_date {a.ex_date} != exec_date {ed}")
    for o in prior_orders:
        # 合法结转态: OUTSTANDING, 或 PARTIAL 且仍有 outstanding (部分成交次日续走)
        if o.status not in (OrderStatus.OUTSTANDING, OrderStatus.PARTIAL) \
                or o.outstanding_qty <= 0:
            raise ExecutionInputError(ErrorCode.E004_UNIT,
                                      f"prior_orders 须为未完成单: {o.order_id} {o.status}")
        if not o.signal_date < sd:
            raise ExecutionInputError(ErrorCode.E005_DATE_ORDER,
                                      f"结转单 signal_date {o.signal_date} 不早于 {sd}")

    # ---- 0) 停牌双源一致性闸 (P1-10) ----
    # raw bar 自带的 is_suspended 与 instrument_state.is_suspended 冲突即 fail-closed：
    # 两份数据不一致时不得静默放行成交(旧实现在适配器里验证后丢弃 raw 侧标记)。
    for _inst in sorted(set(bars_exec) & set(states_exec)):
        _bar = bars_exec[_inst]
        _st = states_exec[_inst]
        _bs = getattr(_bar, "is_suspended", None)
        if _bs is None:
            continue
        if bool(_bs) != bool(_st.suspended):
            raise ExecutionInputError(
                ErrorCode.E028_SUSPENSION_CONFLICT,
                f"{ed} {_inst} 停牌双源冲突: bar.is_suspended={bool(_bs)} "
                f"vs state.suspended={bool(_st.suspended)}")

    # ---- 1) 决策时点估值 (行动前, SIG1-PIT) ----
    equity: int | None = None
    pre_pos: dict[str, int] = dict(prior.positions)
    if signals or force_rebalance:
        total_val = 0
        for inst in sorted(pre_pos):
            bar_t = _checked_bar(bars_signal, inst, sd, "bars_signal")
            if bar_t is None:
                raise ExecutionInputError(ErrorCode.E016_MISSING_KEY,
                                          f"bars_signal 缺持仓票 {inst} (t close 估值硬错)")
            total_val += pre_pos[inst] * bar_t.close_c
        equity = prior.cash_cents + total_val + noncash_equity_cents
        if equity <= 0:
            raise ExecutionInputError(ErrorCode.E018_VALUE_IDENTITY, f"可执行权益须>0: {equity}")

    # ---- 2) 公司行动 (exec 盘前, 先于撮合; src=scenario 见 docstring) ----
    cash = prior.cash_cents
    positions: dict[str, int] = dict(prior.positions)
    basis: dict[str, int] = dict(prior.cost_basis_cents)
    corp_delta = 0
    corp_applied: list[dict[str, Any]] = []
    for a in sorted(actions, key=lambda x: (x.ex_date, x.instrument, x.kind)):
        # P0-06 修复: 未持仓(或零数量)股票的公司行动为零数量 no-op —— 不得要求持仓键存在
        # (真实股票池数千只, 组合只持其中一小部分; 旧实现 require_key 会在首次未持仓票
        #  分红/拆股时崩)。行动仍记录进审计序列, 便于重放与核对。
        qty = int(positions.get(a.instrument, 0))
        if a.kind in {"TAX_DEBIT", "RIGHTS_DEBIT"}:
            add = -a.cash_amount_cents
            if cash + add < 0:
                raise ValueError('observed tax debit exceeds available cash; arrears/credit policy required')
            cash += add
            corp_delta += add
            corp_applied.append({"instrument": a.instrument, "kind": a.kind, "qty": qty,
                                 "cash_cents": add, "source_ref": a.source_ref})
        elif a.kind == "CASH_PAYMENT":
            add = a.cash_amount_cents
            cash += add
            corp_delta += add
            corp_applied.append({"instrument": a.instrument, "kind": a.kind, "qty": qty,
                                 "cash_cents": add, "source_ref": a.source_ref})
        elif a.kind in {"SHARE_CREDIT", "RIGHTS_CREDIT"}:
            positions[a.instrument] = qty + a.share_credit_qty
            basis[a.instrument] = basis.get(a.instrument, 0) + a.subscription_basis_cents
            corp_applied.append({"instrument": a.instrument, "kind": a.kind,
                                 "qty": positions[a.instrument], "cash_cents": 0,
                                 "share_credit_qty": a.share_credit_qty, "subscription_basis_cents": a.subscription_basis_cents,
                                 "source_ref": a.source_ref})
        elif a.kind == "CASH_DIVIDEND":
            if a.per_share_cents is None:
                raise ExecutionInputError(ErrorCode.E002_MISSING_FIELD, "分红缺 per_share_cents")
            add = qty * a.per_share_cents
            cash += add
            corp_delta += add
            corp_applied.append({"instrument": a.instrument, "kind": a.kind, "qty": qty,
                                 "cash_cents": add, "basis_cents": None})
        elif a.kind == "SPLIT":
            if not a.split_num or not a.split_den:
                raise ExecutionInputError(ErrorCode.E002_MISSING_FIELD, "拆股缺 split_num/split_den")
            entitlement_num = qty * a.split_num
            new_qty, fractional_num = divmod(entitlement_num, a.split_den)
            cash_in_lieu = 0
            # A historical research scenario can value only whole shares. This
            # is not an issuer rule. Never replace a known event-specific rule.
            estimated = bool(fractional_num and a.fractional_policy == "require_exact"
                             and exploratory_fraction_floor is True)
            if fractional_num and not estimated:
                if a.fractional_policy == "require_exact":
                    raise ExecutionInputError(ErrorCode.E004_UNIT,
                                              f"{ed} {a.instrument} 拆股非整股且无可引用处置规则，"
                                              f"{qty} × {a.split_num}/{a.split_den} 股，"
                                              f"账户实际获配待核实（{new_qty} 或 {new_qty + 1} 股）")
                if a.fractional_policy == "cash_in_lieu":
                    # 小于一股的补偿金额仍可能包含不足一分的尾数；为避免高估，
                    # 按整数分向下取整并在审计记录中保留精确分子/分母。
                    cash_in_lieu = (fractional_num * int(a.cash_in_lieu_price_cents)) // a.split_den
                    cash += cash_in_lieu
                    corp_delta += cash_in_lieu
                elif a.fractional_policy != "market_tail_floor_lower_bound":
                    raise ExecutionInputError(ErrorCode.E008_UNKNOWN_STATE,
                                              f"非整股处置枚举外: {a.fractional_policy!r}")
            # P0-05 修复: 拆股只改「股数」与「每股成本」, **总成本基数不变**。
            # 旧实现 new_basis_total = basis*num//den 会把总基数按拆股比例放大(2:1 拆股 → 基数翻倍)。
            basis_now = int(basis.get(a.instrument, 0))
            if qty == 0:
                corp_applied.append({"instrument": a.instrument, "kind": a.kind, "qty": 0,
                                     "cash_cents": 0, "basis_cents": None,
                                     "fractional_policy": a.fractional_policy,
                                     "entitlement_numerator": 0,
                                     "entitlement_denominator": a.split_den,
                                     "fractional_numerator": 0,
                                     "account_level_certified": True,
                                     "source_ref": a.source_ref})
                continue
            positions[a.instrument] = new_qty
            basis[a.instrument] = basis_now
            corp_applied.append({"instrument": a.instrument, "kind": a.kind, "qty": new_qty,
                                 "cash_cents": cash_in_lieu, "basis_cents": basis_now,
                                 "fractional_policy": "research_floor_unverified" if estimated else a.fractional_policy,
                                 "entitlement_numerator": entitlement_num,
                                 "entitlement_denominator": a.split_den,
                                 "fractional_numerator": fractional_num,
                                 "quantity_lower_bound": new_qty,
                                 "quantity_upper_bound": new_qty + int(fractional_num > 0),
                                 "account_level_certified": fractional_num == 0,
                                 "cash_in_lieu_price_cents": a.cash_in_lieu_price_cents,
                                 "source_ref": a.source_ref,
                                 "source_url": a.source_url,
                                 "source_sha256": a.source_sha256})
        elif a.kind == "DELISTING_WRITEOFF":
            # PIT 已确认退市但没有可核验清算价格：按零回收保守核销。不能继续
            # 用最后收盘价估值，否则会把不可兑现的残余持仓计入净值。
            lost_basis = int(basis.pop(a.instrument, 0))
            positions.pop(a.instrument, None)
            corp_applied.append({"instrument": a.instrument, "kind": a.kind,
                                 "qty": qty, "cash_cents": 0,
                                 "basis_cents": -lost_basis})
        else:
            raise ExecutionInputError(ErrorCode.E008_UNKNOWN_STATE, f"公司行动类型外: {a.kind!r}")

    # ---- 3) 目标与新单 (决策口径=行动前; 可卖数量=行动后) ----
    # 目标集 ∪ 持仓: 掉出 top-k 的持仓 → target weight=0 → 清仓卖 (协议 §5/§6 再平衡)
    targets = build_targets(signals, policy, target_weights=target_weights)
    new_orders: list[Order] = []
    if (signals or force_rebalance) and equity is not None:
        weights = {t.instrument: t.weight for t in targets}
        gen_specs = [(inst, weights[inst]) for inst in sorted(weights)]
        gen_specs += [(inst, 0.0) for inst in sorted(positions) if inst not in weights]
        for inst, w_target in gen_specs:
            minimum, step = size_rule(inst)
            held_now = positions.get(inst, 0)          # 行动后 (可卖)
            bar_t = _checked_bar(bars_signal, inst, sd, "bars_signal")
            if bar_t is None:
                raise ExecutionInputError(ErrorCode.E016_MISSING_KEY,
                                          f"bars_signal 缺信号/持仓票 {inst}")
            pre_qty = pre_pos.get(inst, 0)              # 行动前 (决策)
            pos_value = pre_qty * bar_t.close_c
            pre_w = pos_value / equity
            d_w = w_target - pre_w
            intent_value = round_half_up_to_cent(Decimal(str(d_w)) * Decimal(equity))
            if intent_value == 0:
                continue
            bar_e = _checked_bar(bars_exec, inst, ed, "bars_exec")
            if bar_e is not None:
                ref = bar_e.open_c
            else:
                ref = bar_t.close_c  # 缺执行日bar: ref 暂用 t 收盘, 当日必被 SUSPENDED 阻塞
            if ref <= 0:
                raise ExecutionInputError(ErrorCode.E006_NEG_PRICE, f"{inst} ref 须>0")
            side = Side.BUY if intent_value > 0 else Side.SELL
            size_price = ref if decision_prices is None else decision_prices[inst]
            if size_price <= 0:
                raise ExecutionInputError(ErrorCode.E006_NEG_PRICE, "invalid decision-time price")
            qty_value = abs(intent_value) // size_price
            if side is Side.BUY:
                q = _floor_lot(qty_value, step)
                if q < minimum:
                    continue
            else:
                full_exit = (w_target == 0.0) or (abs(intent_value) >= pos_value)
                if held_now <= 0:
                    continue  # 无仓可卖 (target≥pos 恒不可能走到负)
                if full_exit:
                    q = held_now                     # 清仓方向允许卖尾仓 (修订③②)
                else:
                    q = min(_floor_lot(qty_value, step), _floor_lot(held_now, step))
                    if q < minimum:
                        continue
            if q <= 0:
                continue  # 手数取整后不足一手: 不生成订单 (取整方向=不放大)
            new_orders.append(Order(
                order_id=f"sig{sd.isoformat()}|{inst}|{side.value}",
                signal_date=sd, exec_date=ed, instrument=inst, side=side,
                delta_w=d_w, ref_price_cents=ref, intent_qty=q,
                fill_qty=0, cancelled_qty=0, outstanding_qty=q,
                status=OrderStatus.OUTSTANDING, reason=LedgerReason.NONE,
                attempts=1,
            ))

    # ---- 4) 结转: horizon 检查 (horizon=执行尝试次数, 建单日=1) ----
    carried: list[Order] = []
    expired: list[Order] = []
    superseded: list[Order] = []
    for o in prior_orders:
        if target_weights is not None:
            # A fresh optimization sizes against actual holdings. Old unfilled
            # intents must not trade alongside this new target allocation.
            superseded.append(o)
        elif o.attempts >= policy.order_horizon_days:
            expired.append(o)
        else:
            carried.append(o)

    # ---- 5) 撮合序列: 先卖后买 (协议 cash_priority); 卖序/买序见 docstring ----
    sells = sorted([o for o in carried + new_orders if o.side is Side.SELL],
                   key=lambda o: (o.signal_date, o.instrument, o.order_id))
    buys = sorted([o for o in carried + new_orders if o.side is Side.BUY],
                   key=lambda o: (-o.delta_w, o.instrument, o.order_id))
    new_ids = {o.order_id for o in new_orders}

    fills: list[Fill] = []
    fees: list[FeeRecord] = []
    final_orders: list[Order] = []
    usage: dict[str, int] = {}
    sold_today: dict[str, int] = {}
    cash_begin = prior.cash_cents
    sell_proceeds = 0
    buy_cost = 0
    total_comm = 0
    total_stamp = 0

    def _carry(order: Order, label: LedgerReason, attempts: int, ref: int) -> Order:
        status = (OrderStatus.PARTIAL if order.fill_qty > 0 else OrderStatus.OUTSTANDING)
        return Order(order_id=order.order_id, signal_date=order.signal_date, exec_date=ed,
                     instrument=order.instrument, side=order.side, delta_w=order.delta_w,
                     ref_price_cents=ref, intent_qty=order.intent_qty,
                     fill_qty=order.fill_qty, cancelled_qty=order.cancelled_qty,
                     outstanding_qty=order.outstanding_qty, status=status, reason=label,
                     attempts=attempts)

    def _process(order: Order) -> Order:
        nonlocal cash, sell_proceeds, buy_cost, total_comm, total_stamp
        inst = order.instrument
        minimum, step = size_rule(inst)
        is_new = order.order_id in new_ids
        state = require_key(states_exec, inst, "states_exec")
        bar_e = _checked_bar(bars_exec, inst, ed, "bars_exec")  # None→SUSPENDED 阻塞 (修订③④)
        if is_new:
            base, attempts = order, order.attempts
        else:
            ref_today = bar_e.open_c if bar_e is not None else order.ref_price_cents
            base = Order(order_id=order.order_id, signal_date=order.signal_date, exec_date=ed,
                         instrument=order.instrument, side=order.side, delta_w=order.delta_w,
                         ref_price_cents=ref_today, intent_qty=order.intent_qty,
                         fill_qty=order.fill_qty, cancelled_qty=order.cancelled_qty,
                         outstanding_qty=order.outstanding_qty, status=order.status,
                         reason=order.reason, attempts=order.attempts + 1)
            attempts = base.attempts

        blk = _eligibility_block(base.side, state, bar_e, ed, policy)
        if blk is not LedgerReason.NONE:
            return _carry(base, blk, attempts, base.ref_price_cents)

        assert bar_e is not None
        # Explicit v6 input is based on volume observed by the previous close.
        # Missing history means zero capacity; legacy callers retain their frozen rule.
        cap_volume = (bar_e.volume if participation_volume is None
                      else participation_volume.get(inst, 0))
        cap_total = _participation_cap(cap_volume, policy.participation_rate)
        used = usage.get(inst, 0)
        avail = max(0, cap_total - used)
        rem = base.outstanding_qty
        q_raw = min(rem, avail)
        if base.side is Side.SELL and sellable_positions is not None:
            remaining_inventory = max(0, sellable_positions.get(inst, 0) - sold_today.get(inst, 0))
            q_raw = min(q_raw, remaining_inventory)
            if q_raw <= 0:
                return _carry(base, LedgerReason.SELL_FORBIDDEN, attempts, base.ref_price_cents)
        odd_tail = (base.side is Side.SELL and base.intent_qty % step != 0)
        q = q_raw if odd_tail else _floor_lot(q_raw, step)
        label = LedgerReason.NONE
        if q <= 0:
            return _carry(base, LedgerReason.PARTICIPATION_CAPPED, attempts,
                          base.ref_price_cents)

        liq = require_key(liquidity, inst, "liquidity")
        if liq.asof_date != sd:
            raise ExecutionInputError(ErrorCode.E005_DATE_ORDER,
                                      f"liquidity.asof {liq.asof_date} != signal_date {sd}")
        v0 = base.ref_price_cents * base.intent_qty  # V0=ref×intent (修订②; 结转随当日 ref)
        imp = _impact_bps(policy, liq, v0)
        fp = _fill_price(base.ref_price_cents, base.side, policy.slippage_bps, imp)
        fp += extra_slippage_ticks * (1 if base.side is Side.BUY else -1)
        if fp <= 0:
            raise ValueError('stress fill price is nonpositive')
        stamp_fee = 0

        if base.side is Side.SELL:
            sold_today[inst] = sold_today.get(inst, 0) + q
            if q < rem:
                label = LedgerReason.PARTICIPATION_CAPPED
            gross = q * fp
            comm = commission_cents(gross, policy.commission_rate_bps,
                                    policy.minimum_commission_cents)
            stamp_fee = calendar.stamp_tax_cents(gross, ed)
            cash += gross - comm - stamp_fee
            sell_proceeds += gross
            total_comm += comm
            total_stamp += stamp_fee
            price_effect = (base.ref_price_cents - fp) * q
        else:
            def _cost(x: int) -> int:      # 现金封顶: 手数倍数上二分求最大可负担
                g = x * fp
                return g + commission_cents(g, policy.commission_rate_bps,
                                            policy.minimum_commission_cents)
            if order_size_rules is not None and is_new and _cost(minimum) > cash:
                return _carry(base, LedgerReason.CASH_CAPPED, attempts, base.ref_price_cents)
            lo, hi = 0, q // step
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if _cost(mid * step) <= cash:
                    lo = mid
                else:
                    hi = mid - 1
            q_aff = lo * step
            if q_aff == 0:
                return _carry(base, LedgerReason.CASH_CAPPED, attempts,
                              base.ref_price_cents)
            if q_aff < q:
                label = LedgerReason.CASH_CAPPED
            elif q < rem:
                label = LedgerReason.PARTICIPATION_CAPPED
            q = q_aff
            gross = q * fp
            comm = commission_cents(gross, policy.commission_rate_bps,
                                    policy.minimum_commission_cents)
            cash -= gross + comm
            buy_cost += gross
            total_comm += comm
            price_effect = (fp - base.ref_price_cents) * q

        usage[inst] = used + q
        tick_cost = extra_slippage_ticks * q
        slip_attr, imp_attr = _attribution(price_effect - tick_cost, policy.slippage_bps, imp)
        slip_attr += tick_cost
        fills.append(Fill(order_id=base.order_id, exec_date=ed, instrument=inst,
                          side=base.side, fill_qty=q, fill_price_cents=fp,
                          ref_price_cents=base.ref_price_cents,
                          slippage_cents=slip_attr, impact_cents=imp_attr,
                          unfilled_reason=label))
        gross_fee = q * fp
        fees.append(FeeRecord(order_id=base.order_id, exec_date=ed, instrument=inst,
                              side=base.side, notional_cents=gross_fee,
                              commission_cents=comm, stamp_tax_cents=stamp_fee))
        new_fill = base.fill_qty + q
        new_out = rem - q
        if new_fill == base.intent_qty:
            status, reason = OrderStatus.FILLED, LedgerReason.NONE
        else:
            status, reason = OrderStatus.PARTIAL, label
        return Order(order_id=base.order_id, signal_date=base.signal_date, exec_date=ed,
                     instrument=base.instrument, side=base.side, delta_w=base.delta_w,
                     ref_price_cents=base.ref_price_cents, intent_qty=base.intent_qty,
                     fill_qty=new_fill, cancelled_qty=base.cancelled_qty,
                     outstanding_qty=new_out, status=status, reason=reason,
                     attempts=attempts)

    for o in sells:
        final_orders.append(_process(o))
    for o in buys:
        final_orders.append(_process(o))

    for o in expired + superseded:   # 旧订单余量结清，保留累计成交及取消数量
        final_orders.append(Order(
            order_id=o.order_id, signal_date=o.signal_date, exec_date=ed,
            instrument=o.instrument, side=o.side, delta_w=o.delta_w,
            ref_price_cents=o.ref_price_cents, intent_qty=o.intent_qty,
            fill_qty=o.fill_qty, cancelled_qty=o.cancelled_qty + o.outstanding_qty,
            outstanding_qty=0, status=OrderStatus.CANCELLED,
            reason=(LedgerReason.TARGET_REPLACED if o in superseded else LedgerReason.HORIZON_EXPIRED), attempts=o.attempts))

    # ---- 6) 账务结算与恒等式 ----
    # 按实际成交顺序更新股数和平均成本。不能先汇总最终股数再逐笔缩减：
    # 同票两笔卖出会重复应用最终比例，先卖后买也会误用新买股数。
    for f in fills:
        inst = f.instrument
        held_before = positions.get(inst, 0)
        if f.side is Side.BUY:
            positions[inst] = held_before + f.fill_qty
            basis[inst] = basis.get(inst, 0) + f.fill_qty * f.fill_price_cents
        else:
            held_after = held_before - f.fill_qty
            if held_after < 0:
                raise ExecutionInputError(ErrorCode.E014_SHORT,
                                          f"卖出超过当时持仓: {inst}={held_before}, sell={f.fill_qty}")
            positions[inst] = held_after
            if held_after == 0:
                basis[inst] = 0
            elif held_before > 0:
                ratio = Decimal(held_after) / Decimal(held_before)
                basis[inst] = round_half_up_to_cent(Decimal(basis.get(inst, 0)) * ratio)
    positions = {k: v for k, v in positions.items() if v != 0}
    basis = {k: v for k, v in basis.items() if positions.get(k)}

    end_identity = (cash_begin + sell_proceeds - buy_cost - total_comm
                    - total_stamp + corp_delta)
    rounding_diff = end_identity - cash
    if rounding_diff != 0:
        raise ExecutionInputError(ErrorCode.E018_VALUE_IDENTITY,
                                  f"现金恒等式差 {rounding_diff} 分")
    if cash < 0:
        raise ExecutionInputError(ErrorCode.E013_CASH_NEGATIVE, f"现金为负: {cash}")
    for inst, q in positions.items():
        if q < 0:
            raise ExecutionInputError(ErrorCode.E014_SHORT, f"持仓为负: {inst}={q}")

    cash_row = CashRow(
        date=ed, begin_cents=cash_begin, sell_proceeds_cents=sell_proceeds,
        buy_cost_cents=buy_cost, commission_cents=total_comm,
        stamp_tax_cents=total_stamp, corp_actions_cents=corp_delta,
        end_cents=cash, rounding_diff_cents=rounding_diff)

    # ---- 7) 输出排序 (协议 output_sort) ----
    orders_sorted = tuple(sorted(final_orders,
                                 key=lambda o: (o.exec_date, _side_rank(o.side),
                                                o.instrument, o.order_id)))
    fills_sorted = tuple(sorted(fills,
                                key=lambda f: (f.exec_date, _side_rank(f.side),
                                               f.instrument, f.order_id)))
    fees_sorted = tuple(sorted(fees,
                               key=lambda f: (f.exec_date, _side_rank(f.side),
                                              f.instrument, f.order_id)))
    return DayResult(
        signal_date=sd, exec_date=ed, targets=targets, orders=orders_sorted,
        fills=fills_sorted, fees=fees_sorted, cash_row=cash_row,
        positions_end=dict(sorted(positions.items())),
        cost_basis_end=dict(sorted(basis.items())),
        equity_signal_cents=equity,
        corp_actions_applied=tuple(corp_applied),
    )


__all__ = ["build_targets", "run_day", "DayResult"]
