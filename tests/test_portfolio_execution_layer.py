from __future__ import annotations

import pandas as pd

from certalpha.execution_core import run_day
from certalpha.execution_metrics import trade_stats
from certalpha.execution_rates import default_stamp_calendar
from certalpha.execution_schema import (
    DEFAULT_POLICY_VALUES, InstrumentState, LedgerReason, LiquiditySnapshot,
    MarketBar, PortfolioState, SignalRow, ExecutionPolicy,
)
from certalpha.portfolio_execution import (
    REQUIRED_FIELDS, run_portfolio_execution, safe_portfolio_execution,
)


def _panel(n_days=35, n_stocks=12):
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    codes = [f"{i + 1:06d}" for i in range(n_stocks)]
    frames = {k: pd.DataFrame(index=dates, columns=codes) for k in REQUIRED_FIELDS | {"limit_status_known"}}
    for i, d in enumerate(dates):
        for j, c in enumerate(codes):
            drift = 0.0008 * (n_stocks - j)
            # execution_schema 按人民币“分”做确定性记账，测试行情也必须
            # 遵守真实 A 股价格精度，避免由夹具制造亚分价格。
            op = round(10.0 + j + i * 0.01, 2)
            cl = round(op * (1.0 + drift), 2)
            hi = round(max(op, cl) + 0.02, 2)
            lo = round(min(op, cl) - 0.02, 2)
            one_up = bool(i == 1 and j == 0)
            if one_up:
                cl = hi = lo = op
            vol = 2_000_000
            frames["open"].at[d, c] = op
            frames["high"].at[d, c] = hi
            frames["low"].at[d, c] = lo
            frames["close"].at[d, c] = cl
            frames["volume"].at[d, c] = vol
            frames["amount"].at[d, c] = cl * vol
            frames["adjustment_factor"].at[d, c] = 1.0
            frames["universe_member"].at[d, c] = True
            frames["is_listed"].at[d, c] = True
            frames["is_delisted"].at[d, c] = False
            frames["listing_date"].at[d, c] = pd.Timestamp("2010-01-01")
            frames["is_suspended"].at[d, c] = False
            frames["is_st"].at[d, c] = False
            frames["has_market_row"].at[d, c] = True
            frames["limit_status_known"].at[d, c] = True
            frames["is_one_price_limit_up"].at[d, c] = one_up
            frames["is_one_price_limit_down"].at[d, c] = False
    panel = pd.concat([frames[k] for k in sorted(frames)], axis=1,
                      keys=sorted(frames))
    panel.columns.names = ["field", "code"]
    scores = pd.DataFrame(
        [[float(n_stocks - j) for j in range(n_stocks)] for _ in dates],
        index=dates, columns=codes)
    return scores, panel


def test_engineering_portfolio_outputs_joint_evidence_and_blocking():
    scores, panel = _panel()
    actions = [{
        "ex_date": str(panel.index[3].date()), "instrument": "000001",
        "cash_dividend_per_share": 0.10,
        "split_numerator": 1, "split_denominator": 1,
    }]
    out = run_portfolio_execution(
        scores, panel, corporate_actions=actions, top_n=2,
        rebalance_days=5, capital_cny=1_000_000, participation_rate=0.05)
    assert out["status"] == "COMPUTED"
    s = out["summary"]
    expected = {
        "gross_return", "net_return", "turnover", "commission", "stamp_tax",
        "spread_cost", "slippage_cost", "impact_cost", "unfilled_weight",
        "cash_weight", "blocked_buy_count", "blocked_sell_count",
        "capacity_estimate",
    }
    assert expected <= set(s)
    assert s["gross_return"] >= s["net_return"]
    assert s["commission"] > 0 and s["spread_cost"] > 0
    assert s["blocked_buy_count"] >= 1, "t+1 一字涨停买单应被阻塞并顺延"
    assert out["evidence_chain"]["same_pool_window_execution_time"] is True
    assert out["factor_ic"]["n_signal_dates"] > 0
    assert out["portfolio"]["actual_fill_count"] > 0


def test_missing_execution_field_fails_closed_without_idealized_fallback():
    scores, panel = _panel()
    bad = panel.drop(columns="is_suspended", level=0)
    out = safe_portfolio_execution(scores, bad, corporate_actions=[])
    assert out["status"] == "INSUFFICIENT_EXECUTION_EVIDENCE"
    assert out["summary"]["net_return"] is None
    assert "is_suspended" in out["reason"]


def test_pit_delisting_is_zero_recovery_writeoff_not_ghost_mark():
    scores, panel = _panel(n_days=35, n_stocks=12)
    code = "000001"
    # 首次可成交调仓后再退市；此后即使行情夹具仍有价格，也不得继续把最后价
    # 当成可兑现资产。退市处理必须同时进入 gross/net 世界。
    delist_day = panel.index[9]
    panel.loc[delist_day:, ("is_listed", code)] = False
    panel.loc[delist_day:, ("is_delisted", code)] = True
    out = run_portfolio_execution(
        scores, panel, corporate_actions=[], top_n=1,
        rebalance_days=5, capital_cny=1_000_000, participation_rate=0.05)
    assert out["status"] == "COMPUTED"
    assert out["summary"]["delisting_writeoff_count"] == 1
    assert out["summary"]["delisting_writeoff"] > 0
    assert out["portfolio"]["delisting_writeoff_basis_cny"] > 0
    assert out["execution"]["delisting"].startswith("PIT-confirmed")


def test_company_action_query_must_be_explicit_even_when_empty():
    scores, panel = _panel()
    out = safe_portfolio_execution(scores, panel, corporate_actions=None)
    assert out["status"] == "INSUFFICIENT_EXECUTION_EVIDENCE"
    assert "公司行动" in out["reason"]


def test_trade_stats_uses_terminal_order_state_not_daily_duplicates():
    # 用同一订单连续两日受阻，trade_stats 的 order_count/intent 不得翻倍。
    policy = ExecutionPolicy.from_record({
        **DEFAULT_POLICY_VALUES, "policy_id": "dedup", "top_n": 1,
        "capital_cents": 1_000_000, "new_listing_min_days": 0,
    })
    d0, d1, d2 = [x.date() for x in pd.bdate_range("2022-01-03", periods=3)]

    def bar(d):
        return MarketBar.from_record({
            "date": d, "instrument": "000001", "open": 10, "high": 10,
            "low": 10, "close": 10, "volume": 100000, "amount": 1000000,
            "limit_up": 10, "is_suspended": False,
        })

    def state(d):
        return InstrumentState.from_record({
            "date": d, "instrument": "000001", "listed": True, "st": False,
            "suspended": False, "board": "MAIN", "lot_size": 100,
            "currency": "CNY", "listing_date": "2010-01-01",
        })

    sig = (SignalRow(d0, "000001", 1.0, "m", "f", "h"),)
    liq0 = {"000001": LiquiditySnapshot("000001", d0, 1e8, 0.02, 20)}
    r1 = run_day(d0, d1, sig, PortfolioState(d0, 1_000_000, {}, {}),
                 {"000001": bar(d0)}, {"000001": bar(d1)},
                 {"000001": state(d1)}, liq0, (), (), policy,
                 default_stamp_calendar())
    carry = tuple(o for o in r1.orders if o.outstanding_qty)
    liq1 = {"000001": LiquiditySnapshot("000001", d1, 1e8, 0.02, 20)}
    r2 = run_day(d1, d2, (), PortfolioState(d1, r1.cash_row.end_cents,
                                             r1.positions_end, r1.cost_basis_end),
                 {}, {"000001": bar(d2)}, {"000001": state(d2)}, liq1,
                 carry, (), policy, default_stamp_calendar())
    stats = trade_stats((r1, r2))
    assert stats["order_count"] == 1
    assert stats["intent_qty"] == r2.orders[0].intent_qty
    assert stats["unfilled_ratio"] == 1.0
    assert r2.orders[0].reason is LedgerReason.LIMIT_UP


def test_side_specific_buy_and_sell_permissions_are_enforced():
    policy = ExecutionPolicy.from_record({
        **DEFAULT_POLICY_VALUES, "policy_id": "side-permissions", "top_n": 1,
        "capital_cents": 1_000_000, "new_listing_min_days": 0,
        "slippage_bps": 0.0, "impact_k": 0.0,
    })
    d0, d1 = [x.date() for x in pd.bdate_range("2022-01-03", periods=2)]

    def bar(d, code):
        return MarketBar.from_record({
            "date": d, "instrument": code, "open": 10, "high": 10,
            "low": 10, "close": 10, "volume": 1_000_000,
            "amount": 10_000_000, "is_suspended": False,
        })

    def state(code, *, buy=True, sell=True):
        return InstrumentState.from_record({
            "date": d1, "instrument": code, "listed": True, "st": False,
            "suspended": False, "board": "MAIN", "lot_size": 100,
            "currency": "CNY", "listing_date": "2010-01-01",
            "buy_allowed": buy, "sell_allowed": sell,
        })

    liq = {c: LiquiditySnapshot(c, d0, 1e8, 0.02, 20)
           for c in ("000001", "000002")}
    bars0 = {c: bar(d0, c) for c in liq}
    bars1 = {c: bar(d1, c) for c in liq}
    sigs = (SignalRow(d0, "000001", 0.0, "m", "f", "h"),
            SignalRow(d0, "000002", 1.0, "m", "f", "h"))
    out = run_day(
        d0, d1, sigs,
        PortfolioState(d0, 10_000, {"000001": 100}, {"000001": 100_000}),
        bars0, bars1,
        {"000001": state("000001", sell=False),
         "000002": state("000002", buy=False)},
        liq, (), (), policy, default_stamp_calendar())
    reasons = {(o.instrument, o.side.value): o.reason for o in out.orders}
    assert reasons[("000001", "SELL")] is LedgerReason.SELL_FORBIDDEN
    assert reasons[("000002", "BUY")] is LedgerReason.BUY_FORBIDDEN
    assert out.positions_end == {"000001": 100}


def test_v6_requires_known_execution_day_limit_status():
    scores, panel = _panel()
    missing = panel.drop(columns="limit_status_known", level=0)
    out = safe_portfolio_execution(scores, missing, corporate_actions=[], top_n=1)
    assert out["status"] == "INSUFFICIENT_EXECUTION_EVIDENCE"
    assert "limit_status_known" in out["reason"]
    panel.loc[panel.index[1], ("limit_status_known", "000001")] = False
    out = safe_portfolio_execution(scores, panel, corporate_actions=[], top_n=1)
    assert out["status"] == "INSUFFICIENT_EXECUTION_EVIDENCE"
    assert "涨跌停状态缺失" in out["reason"]


def test_v6_records_opening_information_and_proxy_boundary():
    scores, panel = _panel()
    out = run_portfolio_execution(scores, panel, corporate_actions=[], top_n=2)
    assert out["protocol_ref"] == "portfolio_execution@6.0.0"
    assert "as of prior close" in out["execution"]["participation_volume"]
    assert "retrospective" in out["execution"]["limit_state_timing"]
    assert "非开盘可知" in out["claim_boundary"]


def test_unknown_st_blocks_new_buy_and_is_disclosed_without_aborting_replay():
    scores, panel = _panel()
    day, code = panel.index[1], "000001"
    panel.loc[day, ("is_st", code)] = None
    out = run_portfolio_execution(scores, panel, corporate_actions=[], top_n=2)
    assert out["status"] == "COMPUTED"
    rows = out["execution_evidence"]["state_uncertainties"]
    hit = [x for x in rows if x["date"] == str(day.date())
           and x["instrument"] == code and x["field"] == "is_st"]
    assert hit and hit[0]["conservative_value"] is True
    assert hit[0]["certified_actual_state"] is False
    assert "block new buy" in hit[0]["effect"]


def test_suspended_holding_uses_stale_close_for_valuation_only():
    scores, panel = _panel()
    baseline = run_portfolio_execution(scores, panel, corporate_actions=[], top_n=2)
    signal_i = next(i for i in range(5, len(panel.index) - 1, 5)
                    if baseline["trade_journal"]["days"][i - 2]["positions_end"])
    day = panel.index[signal_i]
    code = next(iter(baseline["trade_journal"]["days"][signal_i - 2]["positions_end"]))
    panel.loc[day, ("has_market_row", code)] = False
    panel.loc[day, ("is_suspended", code)] = True
    for field in ("open", "high", "low", "close", "volume", "amount"):
        panel.loc[day, (field, code)] = None
    out = run_portfolio_execution(scores, panel, corporate_actions=[], top_n=2)
    assert out["status"] == "COMPUTED"
    rows = out["execution_evidence"]["stale_signal_valuations"]
    hit = [x for x in rows if x["date"] == str(day.date()) and x["instrument"] == code]
    assert hit and hit[0]["purpose"] == "valuation_only"
    assert hit[0]["executable_price"] is False
    assert hit[0]["source_date"] < hit[0]["date"]


def test_execution_limit_blocks_only_the_relevant_order_side():
    from certalpha.execution_core import _eligibility_block
    from certalpha.execution_schema import Side
    d = pd.Timestamp("2022-01-04").date()
    state = InstrumentState.from_record({"date": d, "instrument": "000001",
        "listed": True, "st": False, "suspended": False, "board": "MAIN",
        "lot_size": 100, "currency": "CNY", "listing_date": "2010-01-01"})
    policy = ExecutionPolicy.from_record({**DEFAULT_POLICY_VALUES, "policy_id": "sides", "new_listing_min_days": 0})
    def bar(limit):
        return MarketBar.from_record({"date": d, "instrument": "000001", "open": 10,
            "high": 10, "low": 10, "close": 10, "volume": 10000,
            "amount": 100000, limit: 10, "is_suspended": False})
    up, down = bar("limit_up"), bar("limit_down")
    assert _eligibility_block(Side.BUY, state, up, d, policy) is LedgerReason.LIMIT_UP
    assert _eligibility_block(Side.SELL, state, up, d, policy) is LedgerReason.NONE
    assert _eligibility_block(Side.SELL, state, down, d, policy) is LedgerReason.LIMIT_DOWN
    assert _eligibility_block(Side.BUY, state, down, d, policy) is LedgerReason.NONE


def test_open_capacity_uses_explicit_previous_close_volume():
    d0, d1 = [x.date() for x in pd.bdate_range("2022-01-03", periods=2)]
    code = "000001"
    def bar(d, vol):
        return MarketBar.from_record({"date": d, "instrument": code, "open": 10,
            "high": 10, "low": 10, "close": 10, "volume": vol,
            "amount": 10 * vol, "is_suspended": False})
    state = InstrumentState.from_record({"date": d1, "instrument": code, "listed": True,
        "st": False, "suspended": False, "board": "MAIN", "lot_size": 100,
        "currency": "CNY", "listing_date": "2010-01-01"})
    policy = ExecutionPolicy.from_record({**DEFAULT_POLICY_VALUES, "policy_id": "asof",
        "top_n": 1, "new_listing_min_days": 0, "participation_rate": 0.1,
        "slippage_bps": 0, "impact_k": 0})
    args = dict(signal_date=d0, exec_date=d1,
        signals=(SignalRow(d0, code, 1.0, "m", "f", "h"),),
        prior=PortfolioState(d0, 10_000_000, {}, {}), bars_signal={code: bar(d0, 10000)},
        states_exec={code: state}, liquidity={code: LiquiditySnapshot(code, d0, 1e8, 0.02, 20)},
        prior_orders=(), actions=(), policy=policy, calendar=default_stamp_calendar())
    first = run_day(**args, bars_exec={code: bar(d1, 5000)}, participation_volume={code: 2000})
    second = run_day(**args, bars_exec={code: bar(d1, 500000)}, participation_volume={code: 2000})
    assert sum(f.fill_qty for f in first.fills) == 200
    assert sum(f.fill_qty for f in second.fills) == 200
    unknown = run_day(**args, bars_exec={code: bar(d1, 500000)}, participation_volume={})
    assert not unknown.fills


def test_exploratory_warmup_keeps_documented_suspension_missing_and_rejects_unexplained_gap():
    scores, panel = _panel(n_days=38,n_stocks=5)
    prior = panel.iloc[:20].copy()
    for key in ("amount","volume","close","adjustment_factor"):
        prior.loc[prior.index[10],(key,"000001")] = float("nan")
    prior.loc[prior.index[10],("has_market_row","000001")] = False
    args = dict(corporate_actions=[],top_n=2,history_panel=prior)
    def run(**kw):
        return safe_portfolio_execution(scores.iloc[20:],panel.iloc[20:],**args,**kw)
    assert run(exploratory_history=True)["status"] == "INSUFFICIENT_EXECUTION_EVIDENCE"
    prior.loc[prior.index[10],("is_suspended","000001")] = True
    before = prior.copy()
    assert run()["status"] == "INSUFFICIENT_EXECUTION_EVIDENCE"
    result = run(exploratory_history=True)
    assert result["status"] == "COMPUTED", result.get("reason")
    assert result["execution"]["impact_history"]["warmup_suspended_cells"] == 1
    pd.testing.assert_frame_equal(prior, before)


def test_fractional_scenario_is_explicit_and_never_certifies_account_allocation():
    scores, panel = _panel(n_days=30,n_stocks=5)
    actions = [{"ex_date": str(panel.index[9].date()), "instrument":"000001",
                "split_numerator":1000003,"split_denominator":1000000}]
    args = dict(corporate_actions=actions, top_n=2)
    blocked = safe_portfolio_execution(scores,panel,**args)
    assert blocked["status"] == "INSUFFICIENT_EXECUTION_EVIDENCE" and "非整股" in blocked["reason"]
    sim = run_portfolio_execution(scores,panel,exploratory_history=True,**args)
    assert sim["status"] == "COMPUTED"
    event, = sim["execution"]["research_fractional_events"]
    assert event["fractional_policy"] == "research_floor_unverified"
    assert not event["account_level_certified"] and event["source_ref"] is None
    assert event["quantity_lower_bound"] + 1 == event["quantity_upper_bound"]
    assert sim["trade_journal"]["identity"]["research_scenario"] == "whole-shares-no-fractional-cash/v1"
    assert "fractional_policy" not in actions[0]
    protected = dict(actions[0],fractional_policy="cash_in_lieu",cash_in_lieu_price_cents=1010,source_ref="test-only")
    given = run_portfolio_execution(scores,panel,exploratory_history=True,corporate_actions=[protected],top_n=2)
    assert given["execution"]["research_fractional_events"] == []
