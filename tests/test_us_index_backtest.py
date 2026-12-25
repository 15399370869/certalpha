import ast

import numpy as np
import pandas as pd
import pytest

from certalpha import index_backtest as api
from certalpha import us_index_backtest as us


def test_currency_and_future():
    c = dict(universe="SP500", start="2024-01-01", end="2024-02-01", expression="rank(close)")
    with pytest.raises(ValueError):
        api.config(dict(**c, capital_cny=100000))
    assert "capital_cny" not in api.config(dict(**c, capital_usd=100000))
    with pytest.raises(us.Blocked):
        us.lookback(ast.parse("rank(delay(close,-1))", mode="eval"))
    assert us.lookback(ast.parse("ts_std(delay(close,5),20)", mode="eval")) == 24


def example():
    c = dict(top_n=1, capital_usd=10000, rebalance_days=5)
    days = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    bars = pd.DataFrame([dict(date=d, ticker="A", open=price, close=price, eligible=True,
                              crosscheck="within_2pct", unresolved=False, split_matched=split,
                              cash_matched=cash, payment=pay) for d,price,split,cash,pay in [
        (days[1], 100, np.nan, np.nan, ""),
        (days[2], 50, 2, np.nan, ""),
        (days[3], 49, np.nan, 1, "2024-01-08")]])
    scores = pd.DataFrame(dict(A=[1,0,0], B=[0,1,1]), index=days[:-1])
    return c, bars, scores, dict.fromkeys(days, 100)


def test_previous_close_split_and_unpaid_cash():
    j = us.replay(*example())["trade_journal"]
    assert j["orders"][0]["signal_date"] == "2024-01-02"
    assert j["orders"][0]["date"] == "2024-01-03"
    assert j["positions"][1]["shares"] == j["positions"][0]["shares"]*2
    assert j["daily"][-1]["receivable_usd"] == j["positions"][1]["shares"]
    assert j["daily"][-1]["cash_usd"] == j["daily"][0]["cash_usd"]
    assert j["daily"][-1]["equity_usd"] == j["daily"][0]["equity_usd"]


@pytest.mark.parametrize("idx,field,value", [(0,"ticker","B"), (1,"ticker","B"), (1,"eligible",False),
    (1,"unresolved",True), (1,"split_matched",1.5), (2,"payment",""), (0,"crosscheck","review")])
def test_no_replacement_or_invented_settlement(idx, field, value):
    c, bars, scores, bench = example()
    bars.at[idx, field] = value
    with pytest.raises(us.Blocked):
        us.replay(c, bars, scores, bench)


def test_frozen_inputs_and_double_submit(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "ROOT", tmp_path)
    p = tmp_path / ("idx_" + "f"*16)
    p.mkdir()
    c = dict(universe="NASDAQ100")
    api.write(p/"request.json", c)
    api.write(p/"contract.json", dict(config=c, protocol=us.PROTOCOL, code_sha256=api.package_fingerprint(),
                                      files={"request.json":api.sha(p/"request.json")}))
    fingerprint = api.sha(p/"contract.json")
    api.write(p/"status.json", dict(config=c,status="READY",contract_sha256=fingerprint))
    monkeypatch.setattr(api.POOL, "submit", lambda fn,*args: fn(*args))
    api.write(p/"request.json", {})
    api.execute(p.name, fingerprint)
    status = api.read(p/"status.json")
    assert status["status"] == "FAILED_EXECUTION" and "漂移" in status["error"]
    with pytest.raises(ValueError):
        api.execute(p.name, fingerprint)
