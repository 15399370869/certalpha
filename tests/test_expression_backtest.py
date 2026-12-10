# -*- coding: utf-8 -*-
"""表达式区间回测：参数校验与指标计算。"""
import pytest

from certalpha import expression_backtest as bt


def base(**over):
    cfg = {"factors": [{"expression": "close", "weight": 1}], "universe": "hs300",
           "start": "2024-01-02", "end": "2024-06-28", "top_n": 30,
           "rebalance_days": 5, "capital_cny": 1000000}
    cfg.update(over)
    return cfg


def test_normalize_weights_sum_to_one():
    cfg = bt.normalize(base(factors=[{"expression": "close", "weight": 1},
                                     {"expression": "volume", "weight": 3}]))
    assert [round(f["weight"], 6) for f in cfg["factors"]] == [0.25, 0.75]


def test_normalize_accepts_text_lines():
    cfg = bt.normalize({"expressions": "close\nvolume", "weights": "1\n1",
                        "universe": "hs300", "start": "2024-01-02", "end": "2024-06-28"})
    assert len(cfg["factors"]) == 2
    assert cfg["factors"][0]["weight"] == 0.5


def test_rejects_bad_inputs():
    with pytest.raises(ValueError, match="股票池"):
        bt.normalize(base(universe="sz50"))
    with pytest.raises(ValueError, match="开始日期"):
        bt.normalize(base(start="2024-07-01", end="2024-01-02"))
    with pytest.raises(ValueError, match="持股数"):
        bt.normalize(base(top_n=0))
    with pytest.raises(ValueError, match="权重"):
        bt.normalize(base(factors=[{"expression": "close", "weight": 0}]))
    with pytest.raises(ValueError, match="1—10"):
        bt.normalize(base(factors=[]))


def test_metrics_computes_return_and_drawdown():
    daily = [{"date": "2024-01-02", "equity": 1000000.0},
             {"date": "2024-01-03", "equity": 1100000.0},
             {"date": "2024-01-04", "equity": 990000.0}]
    m = bt._metrics(daily, {"turnover": 0.5, "capital_cny": 1000000.0})
    assert m["net_return"] == pytest.approx(-0.01)
    assert m["max_drawdown"] == pytest.approx(-0.1)
    assert m["days"] == 3
    assert m["turnover"] == 0.5


def test_get_job_rejects_invalid_id():
    with pytest.raises(ValueError, match="无效回测编号"):
        bt.get_job("../etc")
def sim(prices, *, ranks=None, hold=5, buy_block=None, sell_block=None):
    import pandas as pd
    from certalpha.expression_close_ledger import simulate
    dates = pd.bdate_range("2026-01-05", periods=len(next(iter(prices.values()))))
    frame = pd.DataFrame(prices, index=dates)
    scores = pd.DataFrame(ranks, index=dates) if ranks else frame.notna().astype(float)
    buy = pd.DataFrame(True, index=dates, columns=frame.columns)
    sell = buy.copy()
    for mask, block in ((buy, buy_block), (sell, sell_block)):
        if block:
            mask.loc[dates[block[0]], block[1]] = False
    return simulate(frame, scores, dict(capital_cny=100., top_n=1, rebalance_days=hold),
                    buy_ok=buy, sell_ok=sell)


def test_orders_settle_after_close_and_summary_matches_initial_cash():
    daily, summary, journal = sim({"A": [100., 110., 110.]})
    net = 100/(1+.0003)
    assert [d["equity"] for d in daily] == pytest.approx([100, net, net])
    assert [d["holding_pnl_cny"] for d in daily] == [0, 0, 0]
    assert journal["orders"][0]["signal_date"] == daily[0]["date"]
    assert journal["orders"][0]["execution_date"] == daily[1]["date"]
    assert [e["date"] for e in journal["executions"]] == [daily[1]["date"]]
    assert journal["executions"][0]["price"] == 110
    assert daily[0]["fees_cny"] == 0
    assert daily[1]["fees_cny"] == pytest.approx(net*.0003)
    assert bt._metrics(daily, summary)["net_return"] == daily[-1]["net_return"]
    # The caller's opening capital is the denominator even if the first row is after a cost.
    assert bt._metrics([dict(date=daily[0]["date"], equity=99.)], summary)["net_return"] == pytest.approx(-.01)


@pytest.mark.parametrize("prices,block,reason", [
    ([100., float("nan"), 150.], None, "missing_price"),
    ([100., 110., 150.], (1, "A"), "market_blocked")])
def test_next_close_unfilled_expires_without_fee_or_overnight_exposure(prices, block, reason):
    daily, _, journal = sim({"A": prices}, buy_block=block)
    assert [d["cash_cny"] for d in daily] == [100]*3
    assert [d["equity"] for d in daily] == [100]*3
    assert [e["status"] for e in journal["executions"]] == [reason]
    assert journal["executions"][0]["filled_cny"] == 0


def test_blocked_sale_preserves_old_holding_and_cannot_fund_new_order():
    daily, _, journal = sim({"A":[100.,100.,110.,121.], "B":[100.,100.,100.,200.]},
        ranks={"A":[2,0,0,0],"B":[1,2,2,2]}, hold=1, sell_block=(2, "A"))
    executions = [e for e in journal["executions"] if e["date"] == daily[2]["date"]]
    assert {e["code"]: e["status"] for e in executions} == {"A":"market_blocked","B":"cash_limited"}
    assert daily[2]["fees_cny"] == pytest.approx(0, abs=1e-9)
    assert daily[3]["holding_pnl_cny"] == pytest.approx(100/1.0003*.11)
    sale = next(e for e in journal["executions"] if e["side"]=="sell" and e["filled_cny"]>0)
    assert sale["stamp_tax_cny"] == pytest.approx(sale["filled_cny"]*.0005)
    assert journal["orders"][-1]["status"] == "pending_at_end"


def test_legacy_read_adds_warning_without_rewriting_original(tmp_path, monkeypatch):
    ident="bt_0123456789abcdef"
    root=tmp_path/ident
    bt._write(root/"status.json", {"status":"COMPLETED"})
    bt._write(root/"result.json", {"summary":{"engine":"fast_expression_sim"}, "claim":"旧数据"})
    before=(root/"result.json").read_bytes()
    monkeypatch.setattr(bt, "ROOT", tmp_path)
    result=bt.get_job(ident)
    assert result["engine_version"] == bt.LEGACY_VERSION
    assert "仅供历史对照" in result["claim"]
    assert (root/"result.json").read_bytes() == before


def test_real_job_wiring_uses_execution_day_market_flags(tmp_path, monkeypatch):
    import pandas as pd
    from types import SimpleNamespace
    from certalpha import pit_data, paper_trading
    from certalpha.portfolio_execution import REQUIRED_FIELDS
    idx = pd.bdate_range("2025-01-02", periods=64)
    def frame(v):
        return pd.DataFrame({"A":[v]*len(idx)}, index=idx)
    fields = {f:frame(1.) for f in REQUIRED_FIELDS}
    fields.update({f:frame(False) for f in ("is_suspended", "is_limit_up", "is_limit_down")})
    fields["limit_status_known"] = frame(True)
    fields["close"] = frame(100.)
    fields["is_limit_up"].iloc[-2,0] = True
    panel = pd.concat(fields, axis=1)
    monkeypatch.setattr(pit_data, "get_panel", lambda **kw: SimpleNamespace(data=panel, metadata={}))
    monkeypatch.setattr(paper_trading, "signal", lambda p, f: frame(1.))
    path = tmp_path/"bt_123456789abcdef0"
    bt._write(path/"status.json", {"status":"RUNNING"})
    cfg = bt.normalize(base(start=str(idx[-3].date()), end=str(idx[-1].date())))
    bt._run(path, cfg)
    assert bt._read(path/"status.json")["status"] == "COMPLETED"
    j = bt._read(path/"ledger.json")
    assert [e["status"] for e in j["executions"]] == ["market_blocked"]
    assert bt._read(path/"result.json")["metrics"]["net_return"] == 0
