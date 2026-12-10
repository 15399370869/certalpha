"""Daily, fractional target-weight simulation. All monetary ledger fields are CNY."""
from __future__ import annotations

import math

import pandas as pd

ENGINE_VERSION = "fast_expression_sim/v2"
LEGACY_VERSION = "fast_expression_sim/v1"
COMMISSION = 0.0003
STAMP_TAX = 0.0005


def simulate(close, scores, cfg, *, buy_ok, sell_ok):
    if not close.index.is_monotonic_increasing or not close.index.is_unique or not close.columns.is_unique:
        raise ValueError("行情日期或证券轴无序或重复")
    for frame in (scores, buy_ok, sell_ok):
        if not frame.index.equals(close.index) or not frame.columns.equals(close.columns):
            raise ValueError("行情、信号与成交状态轴不一致")
    initial = cash = equity = float(cfg["capital_cny"])
    qty, marks = {}, {}
    pending = None
    daily = []
    journal = {key: [] for key in ("signals", "orders", "executions", "holding_pnl")}
    commissions = taxes = turnover = 0.
    unfilled = []
    for i, day in enumerate(close.index):
        date = day.date().isoformat()
        prices = close.iloc[i]
        old_equity = equity
        pnl = {}
        stale = []
        for code, units in qty.items():
            price = prices[code]
            if pd.isna(price) or not math.isfinite(price) or price <= 0:
                stale.append(code)  # Carry last mark only for valuation, never execution.
                pnl[code] = 0.
            else:
                pnl[code] = units * (price - marks[code])
                marks[code] = price
        gross = sum(pnl.values())
        journal["holding_pnl"].append(dict(date=date, by_code_cny=pnl, total_cny=gross,
                                            carried_marks=stale))
        before = cash + sum(qty[c] * marks[c] for c in qty)
        fee_today = 0.
        if pending is not None:
            oid, target = pending
            deltas = {c: before * target.get(c, 0.) - qty.get(c, 0.) * marks.get(c, 0.)
                      for c in sorted(qty.keys() | target.keys())}
            buys = []
            blocked = 0.
            def record(c, side, requested, notional, status):
                nonlocal cash, commissions, taxes, fee_today, turnover, blocked
                price = prices[c]
                commission = notional * COMMISSION
                tax = notional * STAMP_TAX if side == "sell" else 0.
                fees = commission + tax
                if notional:
                    sign = 1 if side == "buy" else -1
                    qty[c] = qty.get(c, 0.) + sign * notional / price
                    marks[c] = price
                    if qty[c] * price <= 1e-8:
                        qty.pop(c, None)
                    cash -= sign * notional + fees
                commissions += commission
                taxes += tax
                fee_today += fees
                turnover += notional / before
                blocked += requested - notional
                journal["executions"].append(dict(order_id=oid, date=date, code=c, side=side,
                    requested_cny=requested, filled_cny=notional, price=float(price) if notional else None,
                    commission_cny=commission, stamp_tax_cny=tax, status=status))
            for c, delta in deltas.items():
                if abs(delta) <= 1e-8:
                    continue
                side = "buy" if delta > 0 else "sell"
                price = prices[c]
                allowed = (buy_ok if delta > 0 else sell_ok).at[day, c]
                if pd.isna(price) or not math.isfinite(price) or price <= 0:
                    record(c, side, abs(delta), 0., "missing_price")
                elif pd.isna(allowed) or not allowed:
                    record(c, side, abs(delta), 0., "market_blocked")
                elif delta < 0:
                    record(c, side, -delta, -delta, "filled")
                else:
                    buys.append((c, delta))
            # Buy requests reserve commission in their cash budget. Blocked sales cannot fund buys.
            budget = sum(d for _, d in buys)
            scale = min(1., max(0., cash) / (budget * (1 + COMMISSION))) if budget else 0.
            for c, d in buys:
                record(c, "buy", d, d * scale, "filled" if scale >= 1 / (1 + COMMISSION) - 1e-10
                       else "cash_limited")
            # Commission reserved for buys is a cost, not a market rejection.
            unfilled.append(max(0., blocked - budget * min(1.-scale, COMMISSION/(1.+COMMISSION))) / before)
            pending = None
        equity = cash + sum(qty[c] * marks[c] for c in qty)
        if cash < -1e-6 or not math.isclose(equity, old_equity + gross - fee_today,
                                              abs_tol=1e-6, rel_tol=1e-11):
            raise ValueError("每日现金、持仓与净值无法对账")
        daily.append(dict(date=date, equity=equity, cash_cny=cash, holding_pnl_cny=gross,
                          fees_cny=fee_today, net_return=equity/initial-1))
        if i % cfg["rebalance_days"] == 0:
            picked = scores.iloc[i].dropna().sort_values(ascending=False, kind="stable").head(cfg["top_n"])
            target = {c: 1./len(picked) for c in picked.index}
            oid = "rebalance-" + date
            next_date = close.index[i+1].date().isoformat() if i+1 < len(close) else None
            journal["signals"].append(dict(date=date, id=oid, scores=picked.to_dict()))
            journal["orders"].append(dict(id=oid, signal_date=date, execution_date=next_date,
                target_weights=target, status="scheduled" if next_date else "pending_at_end"))
            pending = oid, target
    return daily, dict(engine="fast_expression_sim", engine_version=ENGINE_VERSION,
        capital_cny=initial, turnover=turnover/max(1,len(daily)), commission=commissions/initial,
        stamp_tax=taxes/initial, unfilled_weight=sum(unfilled)/len(unfilled) if unfilled else 0.), journal
