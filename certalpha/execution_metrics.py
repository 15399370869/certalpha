# -*- coding: utf-8 -*-
"""C3 报告核 — 账本重算、风险/交易/成本指标、成本瀑布、三口径、同源 HTML (规格 §8/§9/§10).

第一原则: **账本重算, 不收可信总数** — 一切从 fills/fees/orders 原语重算,
DayResult 汇总的 cash_row/positions_end 只作交叉核对, 不一致 → E018 fail-closed。

冻结口径 (协议):
  * waterfall_order (11 层, 序冻结): official_to_perf_integer_map → signal_delay → unfillable
    → lot_rounding → cash_constraint → participation_cap → commission_rate
    → commission_minimum_topup → stamp_tax → slippage → impact;
    各层加总 == 总差额, 误差 ≤1 分 (协议 waterfall_order);
  * 瀑布总差额 = 基线流量 − 实际流量 (现金流口径, 整数分):
    基线 = Σ 符号×(intent−cancelled)@ref (整手完美成交@ref, 零成本);
    实际 = Σ 符号×fill@成交价 − 佣金 − 印花税;
    未成交层按方向带符号 (买未成交=基线多流出→负, 卖未成交→正); 完美成交口径下
    lot_rounding/official_to_perf/signal_delay 由 baseline_extra 注入 (synthetic=0) — src=scenario;
  * g8_baseline = integer_lot_perfect_fill_at_ref_all_eligible_zero_cost,
    容差 tolerance_bps_of_equity = 20.0 bps (协议 g8_baseline);
  * risk_params: rf_annual = 0.0, trading_days = 252 (协议 metrics.risk_params);
  * 三曲线: official gross (历史口径, 本模块不重算) / execution gross (实际仓位, 费用置零)
    / execution net (扣全部费用滑点冲击) (规格 §8.1); 三口径并列禁择优 (R16/R17)。

纯函数: 零文件IO、零网络; render_report_html 由 metrics 字典单源生成 (C3 退出: HTML/JSON 同源)。
"""
from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

from certalpha.execution_core import DayResult
from certalpha.execution_rates import round_half_up_to_cent
from certalpha.execution_schema import (ErrorCode, ExecutionInputError,
                                        ExecutionPolicy, Side)

RF_ANNUAL = 0.0            # 协议 metrics.risk_params.rf_annual (src=scenario)
TRADING_DAYS = 252         # 协议 metrics.risk_params.trading_days (src=source)
G8_TOLERANCE_BPS = 20.0    # 协议 g8_baseline.tolerance_bps_of_equity (src=scenario)

WATERFALL_ORDER: tuple[str, ...] = (
    "official_to_perf_integer_map", "signal_delay", "unfillable", "lot_rounding",
    "cash_constraint", "participation_cap", "commission_rate",
    "commission_minimum_topup", "stamp_tax", "slippage", "impact",
)

_ELIGIBILITY_REASONS = frozenset({
    "SUSPENDED", "LIMIT_UP", "LIMIT_DOWN", "NEW_LISTING", "ST",
    "DELISTED", "BUY_FORBIDDEN", "SELL_FORBIDDEN", "HORIZON_EXPIRED",
})


# --------------------------------------------------------------------------- #
# 账本重算 (不收可信总数)
# --------------------------------------------------------------------------- #
def recompute_account(days: Sequence[DayResult],
                      initial_cash_cents: int,
                      initial_positions: Mapping[str, int],
                      val_prices: Mapping[str, Mapping[str, int]],
                      initial_val_prices: Mapping[str, int] | None = None,
                      initial_asof: Any = None,
                      ) -> dict[str, Any]:
    """从 fills/fees/公司行动原语重走现金与持仓; 与 DayResult 汇总字段交叉核对 (E018)。

    val_prices: {iso_date: {instrument: 估值价(分)}} — 每执行日收盘估值。
    initial_val_prices/initial_asof: 若给出, 权益序列**首行**为执行前初始权益
      (initial_cash + Σ 初始持仓 × 初始估值价), 否则首执行日的价格变化与费用会被
      吞进起点 (审计 P0-04)。
    P0-07 修复: 持仓重放按 DayResult.corp_actions_applied 重放拆股/分红行动原语,
      不再只由 fills 推导、也不再用 cash_row.corp_actions_cents 汇总数替代。
    返回 {cash_series, position_series, equity_series(分)}。
    """
    cash = initial_cash_cents
    pos: dict[str, int] = dict(initial_positions)
    cash_series: list[dict[str, Any]] = []
    pos_series: list[dict[str, Any]] = []
    equity_series: list[dict[str, Any]] = []
    if initial_val_prices is not None:
        asof = (initial_asof.isoformat() if hasattr(initial_asof, "isoformat")
                else str(initial_asof))
        eq0 = cash
        for inst, q in sorted(pos.items()):
            if inst not in initial_val_prices:
                raise ExecutionInputError(ErrorCode.E016_MISSING_KEY,
                                          f"初始估值缺 {inst}")
            eq0 += q * initial_val_prices[inst]
        if eq0 <= 0:
            raise ExecutionInputError(ErrorCode.E018_VALUE_IDENTITY,
                                      f"初始权益须>0: {eq0}")
        equity_series.append({"date": asof, "equity_cents": eq0, "phase": "initial"})
    for r in days:
        sells = sum(f.fill_qty * f.fill_price_cents for f in r.fills
                    if f.side is Side.SELL)
        buys = sum(f.fill_qty * f.fill_price_cents for f in r.fills
                   if f.side is Side.BUY)
        comm = sum(f.commission_cents for f in r.fees)
        stamp = sum(f.stamp_tax_cents for f in r.fees)
        # 公司行动: 按应用记录重放 (分红=现金, 拆股=股数替换), 与 fills 的顺序一致
        applied = list(getattr(r, "corp_actions_applied", ()) or ())
        corp = 0
        for act in applied:
            if act["kind"] in {"CASH_DIVIDEND", "CASH_PAYMENT", "TAX_DEBIT", "RIGHTS_DEBIT"}:
                corp += int(act["cash_cents"])
            elif act["kind"] in {"SPLIT", "SHARE_CREDIT", "RIGHTS_CREDIT"}:
                # 尾股现金补偿也是公司行动现金流；与 core 的 cash_in_lieu 一致。
                corp += int(act.get("cash_cents", 0))
                q = int(act["qty"])
                if q == 0:
                    pos.pop(act["instrument"], None)
                else:
                    pos[act["instrument"]] = q
            elif act["kind"] == "DELISTING_WRITEOFF":
                # 与 core 的零回收退市核销一致：无现金流，持仓从账本移除。
                pos.pop(act["instrument"], None)
        cash = cash + sells - buys - comm - stamp + corp
        if cash != r.cash_row.end_cents:
            raise ExecutionInputError(
                ErrorCode.E018_IDENTITY,
                f"{r.exec_date} 重算现金 {cash} != 汇总 {r.cash_row.end_cents}")
        if corp != r.cash_row.corp_actions_cents:
            raise ExecutionInputError(
                ErrorCode.E018_IDENTITY,
                f"{r.exec_date} 重放分红 {corp} != 汇总 {r.cash_row.corp_actions_cents}")
        for f in r.fills:
            d = f.fill_qty if f.side is Side.BUY else -f.fill_qty
            pos[f.instrument] = pos.get(f.instrument, 0) + d
        for inst, q in list(pos.items()):
            if q == 0:
                del pos[inst]
        if dict(pos) != dict(r.positions_end):
            raise ExecutionInputError(
                ErrorCode.E018_IDENTITY,
                f"{r.exec_date} 重算持仓 {pos} != 汇总 {r.positions_end}")
        prices = val_prices.get(r.exec_date.isoformat(), {})
        equity = cash
        for inst, q in sorted(pos.items()):
            if inst not in prices:
                raise ExecutionInputError(ErrorCode.E016_MISSING_KEY,
                                          f"{r.exec_date} 估值缺 {inst}")
            equity += q * prices[inst]
        cash_series.append({"date": r.exec_date.isoformat(), "cash_cents": cash})
        pos_series.append({"date": r.exec_date.isoformat(),
                           "positions": dict(sorted(pos.items()))})
        equity_series.append({"date": r.exec_date.isoformat(),
                              "equity_cents": equity, "phase": "exec"})
    return {"cash_series": cash_series, "position_series": pos_series,
            "equity_series": equity_series}


# --------------------------------------------------------------------------- #
# 交易/成本指标
# --------------------------------------------------------------------------- #
def trade_stats(days: Sequence[DayResult]) -> dict[str, Any]:
    """单边/双边换手(金额口径), 订单数, 成交率, 未成交率, 延迟率, 持仓数。"""
    # 结转订单会在多个 DayResult 中以累计口径重复出现。订单级统计必须只取
    # 每个 order_id 的末态；逐日全部相加会重复计算 intent/fill，并系统性低估
    # 未成交率。fills 则是当日增量，仍应全量相加。
    terminal: dict[str, Any] = {}
    for r in days:
        for o in r.orders:
            terminal[o.order_id] = o
    orders = list(terminal.values())
    fills = [f for r in days for f in r.fills]
    intent = sum(o.intent_qty for o in orders)
    fill = sum(o.fill_qty for o in orders)
    unfilled = intent - fill
    buy_amt = sum(f.fill_qty * f.fill_price_cents for f in fills
                  if f.side is Side.BUY)
    sell_amt = sum(f.fill_qty * f.fill_price_cents for f in fills
                   if f.side is Side.SELL)
    last_pos = days[-1].positions_end if days else {}
    n_delayed = sum(1 for o in orders if o.attempts > 1)
    return {
        "order_count": len(orders),
        "intent_qty": intent, "fill_qty": fill, "unfilled_qty": unfilled,
        "fill_ratio": (fill / intent) if intent else 1.0,
        "unfilled_ratio": (unfilled / intent) if intent else 0.0,
        "delay_ratio": (n_delayed / len(orders)) if orders else 0.0,
        "buy_amount_cents": buy_amt, "sell_amount_cents": sell_amt,
        "turnover_one_side_amount": buy_amt + sell_amt,   # 金额口径, 单边=成交额合计
        "turnover_two_side_amount": 2 * (buy_amt + sell_amt),
        "position_count": len(last_pos),
    }


def cost_stats(days: Sequence[DayResult], equity_cents: int,
               commission_rate_bps: float, minimum_commission_cents: int) -> dict[str, Any]:
    """总 bps、分项、每订单均值; 最低佣金单独列示 (规格 §9 成本组)。"""
    comm = sum(f.commission_cents for r in days for f in r.fees)
    stamp = sum(f.stamp_tax_cents for r in days for f in r.fees)
    slip = sum(f.slippage_cents for r in days for f in r.fills)
    imp = sum(f.impact_cents for r in days for f in r.fills)
    total = comm + stamp + slip + imp
    fees_rows = [f for r in days for f in r.fees]
    floor_n = 0
    for f in fees_rows:
        base = round(f.notional_cents * commission_rate_bps / 1e4)
        if f.notional_cents > 0 and f.commission_cents == minimum_commission_cents \
                and base < minimum_commission_cents:
            floor_n += 1
    if equity_cents <= 0:
        raise ExecutionInputError(ErrorCode.E018_IDENTITY,
                                  f"equity 须>0: {equity_cents}")
    n = len(fees_rows)
    return {
        "commission_cents": comm, "stamp_tax_cents": stamp,
        "slippage_cents": slip, "impact_cents": imp, "total_cost_cents": total,
        "total_cost_bps": total / equity_cents * 1e4,
        "commission_bps": comm / equity_cents * 1e4,
        "stamp_bps": stamp / equity_cents * 1e4,
        "slippage_bps": slip / equity_cents * 1e4,
        "impact_bps": imp / equity_cents * 1e4,
        "min_commission_orders": floor_n,
        "avg_cost_per_order_cents": (total // n) if n else 0,
        "orders_with_fees": n,
    }


# --------------------------------------------------------------------------- #
# 风险/收益 (rf=0, 252 冻结)
# --------------------------------------------------------------------------- #
def perf_stats(equity_series: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """累计/CAGR/年化波动/Sharpe/Sortino/最大回撤/回撤持续期/Calmar/胜率/盈亏比/
    偏度/峰度/最差日/VaR95/CVaR95 — 三折样本少, 尾部不称稳定 (规格 §9)。"""
    eq = [row["equity_cents"] for row in equity_series]
    if len(eq) < 2 or eq[0] <= 0:
        raise ExecutionInputError(ErrorCode.E018_IDENTITY,
                                  f"equity 序列须≥2且首值>0: {len(eq)}")
    rets = [eq[i] / eq[i - 1] - 1.0 for i in range(1, len(eq))]
    n = len(rets)
    mean = sum(rets) / n
    var = sum((x - mean) ** 2 for x in rets) / n
    sd = math.sqrt(var)
    dvar = sum(min(0.0, x) ** 2 for x in rets) / n
    dsd = math.sqrt(dvar)
    peak, mdd = eq[0], 0.0
    dur = max_dur = 0
    for v in eq:
        peak = max(peak, v)
        dd = v / peak - 1.0
        if dd < 0:
            dur += 1
            max_dur = max(max_dur, dur)
        else:
            dur = 0
        mdd = min(mdd, dd)
    total_ret = eq[-1] / eq[0] - 1.0
    years = n / TRADING_DAYS
    cagr = (eq[-1] / eq[0]) ** (1 / years) - 1.0 if years > 0 else 0.0
    wins = [x for x in rets if x > 0]
    losses = [x for x in rets if x < 0]
    m3 = sum((x - mean) ** 3 for x in rets) / n
    m4 = sum((x - mean) ** 4 for x in rets) / n
    skew = (m3 / sd ** 3) if sd > 0 else 0.0
    kurt = (m4 / sd ** 4) - 3.0 if sd > 0 else 0.0
    sr = ((mean - RF_ANNUAL / TRADING_DAYS) / sd * math.sqrt(TRADING_DAYS)) if sd > 0 else 0.0
    sortino = (mean / dsd * math.sqrt(TRADING_DAYS)) if dsd > 0 else 0.0
    calmar = (cagr / abs(mdd)) if mdd < 0 else 0.0
    k = max(1, int(math.floor(0.05 * n)))       # 历史法 95%, 确定性下分位
    srt = sorted(rets)
    var95 = -srt[k - 1]
    cvar95 = -sum(srt[:k]) / k
    return {
        "n_days": n, "total_return": total_ret, "cagr": cagr,
        "ann_vol": sd * math.sqrt(TRADING_DAYS), "sharpe": sr, "sortino": sortino,
        "max_drawdown": mdd, "max_dd_duration_days": max_dur, "calmar": calmar,
        "win_rate": len(wins) / n,
        "profit_factor": (sum(wins) / abs(sum(losses))) if losses else None,
        "skew": skew, "kurtosis_excess": kurt,
        "worst_day": min(rets), "var95": var95, "cvar95": cvar95,
        "rf_annual": RF_ANNUAL, "trading_days": TRADING_DAYS,
    }


def return_series(equity_series: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    eq = [row["equity_cents"] for row in equity_series]
    return [{"date": equity_series[i]["date"],
             "ret": eq[i] / eq[i - 1] - 1.0}
            for i in range(1, len(eq))]


# --------------------------------------------------------------------------- #
# 成本瀑布 (协议 waterfall_order, 误差≤1分, 现金流口径)
# --------------------------------------------------------------------------- #
def waterfall(days: Sequence[DayResult],
              baseline_extra: Mapping[str, int] | None = None,
              commission_rate_bps: float | None = None) -> dict[str, Any]:
    """11 层分解: 基线流量 − 实际流量 == Σ层 (整数分, 误差≤1分否则 E018)。

    * 未成交层按方向带符号: 卖未成交=+unf×ref, 买未成交=−unf×ref (基线多/少流出);
    * commission 两段: rate 部分 + 最低佣金补足 — 需注入 commission_rate_bps,
      未注入时全额记 rate 段 (topup=0) 并在 rates_injected 标注 false;
    * 跨日结转单: 基线按每日 fill 增量@当日 ref 累计, 未成交层取终态记录
      (intent/fill/cancelled 为累计口径, ref 随当日 — core L442/L472);
    * lot_rounding / official_to_perf_integer_map / signal_delay 属官方口径→基线段,
      synthetic 世界两口径同源 → 由 baseline_extra 注入 (默认 0) — src=scenario。
    """
    extra = dict(baseline_extra or {})
    for k in ("official_to_perf_integer_map", "signal_delay", "lot_rounding"):
        extra.setdefault(k, 0)

    unfilled_layers = {"unfillable": 0, "cash_constraint": 0, "participation_cap": 0}
    slip = imp = stamp = 0
    comm_rate = comm_topup = 0
    baseline_total = 0
    actual_flow = 0

    # 跨日结转单 (2026-09-28 E3 修复, 实测恒等破坏差 61,440,000 分):
    #   * intent/fill 为该单累计口径, 且同一 order_id 每日重复出现在 orders 列表
    #     → 基线按【每日成交增量 @ 当日 ref】累计 (core: 结转随当日 ref, fill 按
    #       当日 ref 计价 L442/L472), 直接 × 终态全量会逐日重复计数;
    #   * 未成交层只取【终态记录】(intent−fill−cancel) @ 终态 ref, 终态 reason 分桶;
    #   * side 跨日漂移 / fill 累计回退 = 数据坏 → E018 fail-loud。
    #   单日单次出现的订单: 增量==fill, 终态==当日 → 与旧行为逐字节一致 (审计 CLI 同).
    prev_fill: dict[str, int] = {}
    final_orders: dict[str, Any] = {}
    order_side: dict[str, str] = {}
    for r in days:
        for o in r.orders:
            if o.order_id in order_side and order_side[o.order_id] != o.side.value:
                raise ExecutionInputError(
                    ErrorCode.E018_IDENTITY,
                    f"order {o.order_id} 跨日 side 漂移: "
                    f"{order_side[o.order_id]} != {o.side.value}")
            order_side[o.order_id] = o.side.value
            prev = prev_fill.get(o.order_id, 0)
            incr = o.fill_qty - prev
            if incr < 0:
                raise ExecutionInputError(
                    ErrorCode.E018_IDENTITY,
                    f"order {o.order_id} fill 累计回退: {prev} → {o.fill_qty}")
            prev_fill[o.order_id] = o.fill_qty
            sign = -1 if o.side is Side.BUY else 1
            baseline_total += sign * incr * o.ref_price_cents   # 日增量@当日 ref
            final_orders[o.order_id] = o                        # 后写覆盖 = 终态
    for o in final_orders.values():
        unf = o.intent_qty - o.fill_qty - o.cancelled_qty
        sign = -1 if o.side is Side.BUY else 1
        # 基线补终态未成交项: active = 日增成交合计 + 终态未成交 (与旧
        # active×ref 单日口径逐字节一致), 定价 = 终态 ref (core: 结转随当日 ref)
        baseline_total += sign * unf * o.ref_price_cents
        if unf > 0:
            gap = sign * unf * o.ref_price_cents   # 终态未成交 @ 终态 ref, 带符号
            reason = o.reason.value
            if reason == "CASH_CAPPED":
                unfilled_layers["cash_constraint"] += gap
            elif reason == "PARTICIPATION_CAPPED":
                unfilled_layers["participation_cap"] += gap
            else:
                unfilled_layers["unfillable"] += gap   # 资格/遗留/未标注

    for r in days:
        for f in r.fills:
            sgn = -1 if f.side is Side.BUY else 1
            actual_flow += sgn * f.fill_qty * f.fill_price_cents
            slip += f.slippage_cents
            imp += f.impact_cents
        for f in r.fees:
            stamp += f.stamp_tax_cents
            if commission_rate_bps is not None:
                # P2-03 修复: 与 commission_cents() 同口径的 half-up 舍入
                # (旧实现用 Python round() 银行家舍入, 会把纯费率舍入差误记为「最低佣金补足」)
                base = round_half_up_to_cent(f.notional_cents * commission_rate_bps / 1e4)
                comm_rate += base
                comm_topup += max(0, f.commission_cents - base)
            else:
                comm_rate += f.commission_cents
        actual_flow -= sum(f.commission_cents + f.stamp_tax_cents for f in r.fees)

    layers: dict[str, int] = {
        "official_to_perf_integer_map": int(extra["official_to_perf_integer_map"]),
        "signal_delay": int(extra["signal_delay"]),
        "unfillable": int(unfilled_layers["unfillable"]),
        "lot_rounding": int(extra["lot_rounding"]),
        "cash_constraint": int(unfilled_layers["cash_constraint"]),
        "participation_cap": int(unfilled_layers["participation_cap"]),
        "commission_rate": int(comm_rate),
        "commission_minimum_topup": int(comm_topup),
        "stamp_tax": int(stamp),
        "slippage": int(slip),
        "impact": int(imp),
    }
    total_diff = baseline_total - actual_flow
    layer_sum = sum(layers.values())
    residual = layer_sum - total_diff
    if abs(residual) > 1:
        raise ExecutionInputError(
            ErrorCode.E018_IDENTITY,
            f"瀑布恒等违例: Σ层 {layer_sum} vs 总差额 {total_diff} (差 {residual} 分)")
    return {"order": list(WATERFALL_ORDER),
            "layers_cents": {k: layers[k] for k in WATERFALL_ORDER},
            "baseline_total_cents": baseline_total,
            "actual_total_cents": actual_flow,
            "total_diff_cents": total_diff,
            "identity_residual_cents": residual,
            "rates_injected": commission_rate_bps is not None}


# --------------------------------------------------------------------------- #
# G8 零成本等价
# --------------------------------------------------------------------------- #
def g8_equivalence_bps(baseline_equity_cents: int, actual_equity_cents: int) -> float:
    """(基线 − 实际)/权益 ×1e4; 与协议 20bps 容差比较。"""
    if baseline_equity_cents <= 0:
        raise ExecutionInputError(ErrorCode.E018_IDENTITY, "基线权益须>0")
    return (baseline_equity_cents - actual_equity_cents) / baseline_equity_cents * 1e4


# --------------------------------------------------------------------------- #
# 三口径 (规格 §8.1)
# --------------------------------------------------------------------------- #
def three_curves(net_equity_series: Sequence[Mapping[str, Any]],
                 gross_equity_series: Sequence[Mapping[str, Any]],
                 official_gross_returns: Sequence[float],
                 ) -> dict[str, Any]:
    """official gross / execution gross / execution net 并列 (不择优, 同屏披露)。"""
    def _cum(rets: Sequence[float]) -> float:
        v = 1.0
        for x in rets:
            v *= 1.0 + x
        return v - 1.0
    net_rets = [x["ret"] for x in return_series(net_equity_series)]
    gross_rets = [x["ret"] for x in return_series(gross_equity_series)]
    return {
        "official_gross_cum": _cum(official_gross_returns),
        "execution_gross_cum": _cum(gross_rets),
        "execution_net_cum": _cum(net_rets),
        "n_days": len(net_rets),
        "note": "三口径并列披露, 禁按数值择优 (协议 R16/R17 同源纪律)",
    }


# --------------------------------------------------------------------------- #
# 同源报告 (HTML/JSON 数值来自同一 metrics 字典)
# --------------------------------------------------------------------------- #
def render_report_html(metrics: Mapping[str, Any],
                       title: str = "执行成本对照报告") -> str:
    """单源渲染: 内嵌 canonical JSON + 表格取自同一对象 (C3 退出: HTML/JSON 同源)。"""
    blob = json.dumps(metrics, sort_keys=True, ensure_ascii=True,
                      separators=(",", ":"), default=str)

    def _fmt(v: Any) -> str:
        if isinstance(v, bool):
            return str(v)
        if isinstance(v, float):
            return f"{v:.6g}"
        if isinstance(v, int):
            return str(v)
        if isinstance(v, (dict, list)):
            return json.dumps(v, ensure_ascii=True, sort_keys=True, default=str)
        return str(v)

    rows = "\n".join(
        f"<tr><td>{key}</td><td>{_fmt(metrics[key])}</td></tr>"
        for key in sorted(metrics))
    return (
        "<!DOCTYPE html>\n<html lang=\"zh\">\n<head><meta charset=\"utf-8\">\n"
        f"<title>{title}</title></head>\n<body>\n"
        f"<h1>{title}</h1>\n"
        "<p>本页所有数值与内嵌 metrics JSON 同源 (单对象渲染, 禁二次录入)。</p>\n"
        "<table border=\"1\">\n<tr><th>metric</th><th>value</th></tr>\n"
        f"{rows}\n</table>\n"
        f"<script type=\"application/json\" id=\"metrics\">{blob}</script>\n"
        "</body>\n</html>\n"
    )


# --------------------------------------------------------------------------- #
# metrics.json 报告装配 (协议 v1.2 metrics_report_schema → execution-metrics-report-v1)
# --------------------------------------------------------------------------- #
def build_metrics_report(*, days: Sequence[DayResult],
                         policy: ExecutionPolicy,
                         bindings: Mapping[str, Any],
                         result_kind: str,
                         val_prices: Mapping[str, Mapping[str, int]],
                         initial_cash_cents: int,
                         initial_positions: Mapping[str, int],
                         fold_id: str | None = None,
                         gross_equity_series: Sequence[Mapping[str, Any]] | None = None,
                         official_gross_returns: Sequence[float] = (),
                         baseline_extra: Mapping[str, int] | None = None,
                         initial_val_prices: Mapping[str, int] | None = None,
                         initial_asof: Any = None,
                         ) -> dict[str, Any]:
    """单折/单格 metrics 报告 (15 组, 组名=协议 v1.2 metrics_report_schema.groups).

    诚实性规则 (协议 honesty_rules, 全部 fail-closed):
      * prediction 组恒 null + UPSTREAM-NOT-COMPUTED — 执行引擎不产 IC 类指标;
      * gross 未提供 → execution_gross/curves 状态 GROSS-NOT-PROVIDED, 禁以 net 冒充;
      * per_year/regime/topk_cost_grid_sensitivity/cost_share → PANEL-STAGE 占位;
      * result_kind (synthetic|outer_real) 必填无默认, 调用方显式声明;
      * 全部数值从 days 原语重算 (recompute_account, 不一致 E018), 零二次录入 —
        render_report_html 从本 dict 单源渲染 HTML。
    """
    if result_kind not in ("synthetic", "outer_real"):
        raise ExecutionInputError(ErrorCode.E004_UNIT,
                                  f"result_kind 须 synthetic|outer_real, 得 {result_kind!r}")
    if not isinstance(bindings, Mapping) or "protocol" not in bindings:
        raise ExecutionInputError(ErrorCode.E002_MISSING_FIELD,
                                  "bindings 缺 protocol (path/protocol_id/sha256)")
    if not days:
        raise ExecutionInputError(ErrorCode.E004_UNIT, "days 非空才可装配报告")
    # 审计 P0-04: 真实外折报告必须给出执行前初始估值点(否则首日收益/成本会被吞进起点)
    if result_kind == "outer_real" and initial_val_prices is None:
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD,
            "outer_real 报告须提供 initial_val_prices(执行前初始估值点)与 initial_asof")

    acct = recompute_account(days, initial_cash_cents, initial_positions, val_prices,
                             initial_val_prices=initial_val_prices, initial_asof=initial_asof)
    net_rows = acct["equity_series"]
    net_eq = net_rows[-1]["equity_cents"]
    p = perf_stats(net_rows)
    ts = trade_stats(days)
    cs = cost_stats(days, net_eq, policy.commission_rate_bps,
                    policy.minimum_commission_cents)
    wf = waterfall(days, baseline_extra=baseline_extra,
                   commission_rate_bps=policy.commission_rate_bps)
    rets = return_series(net_rows)
    ann_mean = (sum(r["ret"] for r in rets) / len(rets) * TRADING_DAYS) if rets else 0.0

    def _cum(rs: Sequence[float]) -> float:
        v = 1.0
        for x in rs:
            v *= 1.0 + x
        return v - 1.0

    def _worst_month() -> float | None:
        buckets: dict[str, list[float]] = {}
        for r in rets:
            buckets.setdefault(r["date"][:7], []).append(r["ret"])
        return min(_cum(v) for v in buckets.values()) if buckets else None

    has_gross = gross_equity_series is not None
    has_official = len(official_gross_returns) > 0

    ret_group = {
        "execution_net": {"cumulative": p["total_return"], "cagr": p["cagr"],
                          "ann_mean": ann_mean},
        "execution_gross": ({"cumulative": perf_stats(gross_equity_series)["total_return"],
                             "cagr": perf_stats(gross_equity_series)["cagr"]}
                            if has_gross else {"status": "GROSS-NOT-PROVIDED"}),
        "official_gross": ({"cumulative": _cum(official_gross_returns)}
                           if has_official else {"status": "OFFICIAL-NOT-PROVIDED"}),
        "upstream": {"status": "UPSTREAM-NOT-COMPUTED",
                     "note": "excess/top1/topk/LS_spread 属上游 OOF 段 (协议 metrics.return)"},
    }
    if has_gross:
        curves_group: dict[str, Any] = three_curves(
            net_rows, gross_equity_series, official_gross_returns)
        curves_group["note"] = "三口径并列披露, 禁按数值择优 (R16/R17 同源纪律)"
    else:
        curves_group = {
            "official_gross_cum": _cum(official_gross_returns) if has_official else None,
            "execution_gross_cum": None,
            "execution_net_cum": p["total_return"],
            "n_days": len(net_rows),
            "status": "GROSS-NOT-PROVIDED",
        }

    return {
        "schema": "execution-metrics-report-v1",
        "result_kind": result_kind,
        "status": "COMPUTED",
        "bindings": {
            "protocol": bindings["protocol"],
            "policy_id": policy.policy_id,
            "scenario_id": bindings.get("scenario_id"),
            "fold_id": fold_id,
        },
        "scenario": {
            "width_mode": ("absolute_top_n" if policy.top_n is not None
                           else "percentile"),
            "width_value": None if policy.top_n is not None else policy.top_percentile,
            "top_n": policy.top_n,
            "capital_cny": policy.capital_cents // 100,
            "participation_rate": policy.participation_rate,
            "slippage_bps": policy.slippage_bps,
        },
        "accounting": {
            "cash_end_cents": days[-1].cash_row.end_cents,
            "final_equity_cents": net_eq,
            "recompute_crosscheck": "PASS",   # 到达此处 = recompute 未抛 E018
        },
        "return": ret_group,
        "risk": {
            "ann_vol": p["ann_vol"], "sharpe": p["sharpe"], "sortino": p["sortino"],
            "max_drawdown": p["max_drawdown"],
            "dd_duration_days": p["max_dd_duration_days"], "calmar": p["calmar"],
        },
        "risk_params": {"rf_annual": p["rf_annual"], "trading_days": p["trading_days"]},
        "distribution": {
            "win_rate": p["win_rate"], "pl_ratio": p["profit_factor"],
            "skew": p["skew"], "kurtosis_excess": p["kurtosis_excess"],
            "worst_day": p["worst_day"], "worst_month": _worst_month(),
            "var95": p["var95"], "cvar95": p["cvar95"],
        },
        "trading": {
            "turnover": {"one_side_amount_cents": ts["turnover_one_side_amount"],
                         "two_side_amount_cents": ts["turnover_two_side_amount"]},
            "order_count": ts["order_count"],
            "fill_rate": ts["fill_ratio"],
            "delay_rate": ts["delay_ratio"],
            "unfilled_rate": ts["unfilled_ratio"],
            "holdings": ts["position_count"],
            "concentration": {"status": "PANEL-STAGE",
                              "note": "持仓集中度(HHI)需估值权重, 面板级登记"},
        },
        "cost": {
            "total_bps": cs["total_cost_bps"],
            "by_fee_category": {
                "commission_cents": cs["commission_cents"],
                "stamp_tax_cents": cs["stamp_tax_cents"],
                "slippage_cents": cs["slippage_cents"],
                "impact_cents": cs["impact_cents"],
                "total_cost_cents": cs["total_cost_cents"],
            },
            "per_order": {"avg_cost_cents": cs["avg_cost_per_order_cents"],
                          "orders_with_fees": cs["orders_with_fees"]},
            "per_day": {"avg_cost_cents": cs["total_cost_cents"] // len(days),
                        "n_days": len(days)},
            "cost_share_of_gross_alpha": {
                "value": None, "status": "PANEL-STAGE",
                "note": "成本/gross alpha 份额属面板级 (需 official gross 口径冻结后)"},
            "min_commission_orders": cs["min_commission_orders"],
        },
        "capacity_point": {
            "capital_cny": policy.capital_cents // 100,
            "participation_rate": policy.participation_rate,
            "slippage_bps": policy.slippage_bps,
            "width": ({"mode": "absolute_top_n", "top_n": policy.top_n}
                      if policy.top_n is not None
                      else {"mode": "percentile", "value": policy.top_percentile}),
            "net_cum_return": p["total_return"],
            "fill_rate": ts["fill_ratio"],
        },
        "stability": {
            "per_fold": [fold_id] if fold_id is not None else [],
            "per_year": {"status": "PANEL-STAGE"},
            "regime_segment": {"status": "PANEL-STAGE"},
            "topk_cost_grid_sensitivity": {
                "status": "PANEL-STAGE",
                "note": "宽度×成本网格敏感性 = 16 格宽度面板 (协议 v1.2)"},
        },
        "prediction": {
            "IC": None, "RankIC": None, "ICIR": None, "pct_RankIC_gt_0": None,
            "status": "UPSTREAM-NOT-COMPUTED",
            "note": "执行引擎不产 IC 类指标 (协议 v1.2 honesty_rules.prediction)",
        },
        "curves": curves_group,
        "waterfall": {
            "order": wf["order"],
            "layers_cents": wf["layers_cents"],
            "identity_residual_cents": wf["identity_residual_cents"],
            "baseline_total_cents": wf["baseline_total_cents"],
            "actual_total_cents": wf["actual_total_cents"],
            "total_diff_cents": wf["total_diff_cents"],
            "rates_injected": wf["rates_injected"],
        },
        "aux_not_in_score": {
            "note": "ICIR/pct_RankIC_gt_0/top1_ann_abs_return/LS_spread 属上游 OOF 段, "
                    "不计入总分 (协议 metrics.aux_not_in_score)",
        },
    }


__all__ = ["RF_ANNUAL", "TRADING_DAYS", "G8_TOLERANCE_BPS", "WATERFALL_ORDER",
           "recompute_account", "trade_stats", "cost_stats", "perf_stats",
           "return_series", "waterfall", "g8_equivalence_bps", "three_curves",
           "render_report_html", "build_metrics_report"]
