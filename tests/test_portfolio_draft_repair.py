import json
import pandas as pd
import pytest
from certalpha import multifactor_diagnostics as diag
from certalpha import paper_account_management as accounts
from certalpha.paper_trading import PaperTrading
from test_portfolio_execution_layer import _panel


def draft():
    return dict(universe="hs300", top_n=10, rebalance_days=5, factors=[
        dict(expression="rank(close)", weight=.3), dict(expression="-rank(close)", weight=.7)])


@pytest.mark.parametrize("key,value", [
    ("top_n",0),("top_n",2.5),("top_n",True),("top_n",101),("weight",0),("weight",False),
    ("weight",None),("weight",float("nan")),("weight",float("inf")),("weight",-1)])
def test_invalid_config_rejected_before_cache(key,value,monkeypatch):
    monkeypatch.setattr(diag, "load_cached", lambda *_: pytest.fail("cache touched"))
    p=draft()
    if key=="weight": p["factors"][0]["weight"]=value
    else: p[key]=value
    with pytest.raises(ValueError): diag.start_job(p)


def test_30_70_top10_draft_through_account_and_ledger(tmp_path,monkeypatch):
    p=draft()
    refs=[dict(runId=f"r{i}",expression=f["expression"],name="untrusted",metrics={"icir":999}) for i,f in enumerate(p["factors"])]
    p["sources"]=refs[::-1]
    history=tmp_path/"history.jsonl"
    history.write_text("\n".join(json.dumps(dict(runId=r["runId"],research_verdict="prescreen_passed",factor=dict(expression=r["expression"],name=r["runId"]),metrics={"icir":.25})) for r in refs))
    _,panel=_panel(85,14)
    store=PaperTrading(tmp_path/"isolated.sqlite3")
    monkeypatch.setattr(accounts, "PaperTrading", lambda:store)
    monkeypatch.setattr("certalpha.paper_trading.PaperTrading", lambda:store)
    monkeypatch.setattr("certalpha.paper_trading.query", lambda *_:(panel.iloc[:80],[]))
    r=accounts.api_request("create",None,p,history_file=history)
    contract=r["contract"]
    assert contract["execution"]["top_n"]==10 and [f["weight"] for f in contract["factors"]]==[.3,.7]
    assert [s["runId"] for s in contract["research_sources"]]==["r0","r1"]
    assert all(s["metrics"]["icir"]==.25 for s in contract["research_sources"])
    assert accounts.api_request("detail",contract["id"])["target_to_close"] is None
    store.advance(contract["id"],panel.iloc[:81],[])
    proof=accounts.api_request("detail",contract["id"])["target_to_close"]
    assert proof["exec_date"]==str(panel.index[80].date()) and proof["signal_date"]==str(panel.index[79].date())
    assert sum(s["target"]>0 for s in proof["stocks"])==10
    assert 0<sum(s["close"] for s in proof["stocks"])<=1
    p["factors"][0]["expression"]="rank(open)"
    with pytest.raises(ValueError,match="来源"):accounts.api_request("create",None,p,history_file=history)
    assert len(store.listing())==1


def test_matched_snapshot_and_concentration():
    codes=list("abcdefghijklmnopqrst")
    values=pd.Series(range(20),index=codes,dtype=float)
    yes=pd.Series(True,index=codes)
    fields=dict(universe_member=yes,is_listed=yes,is_delisted=~yes,has_market_row=yes,
                close=values+1,adjustment_factor=values*0+1)
    top,ww=diag.checked_parameters(draft())
    _,pre=diag.target_snapshot([values],ww[:1],fields,top)
    _,post=diag.target_snapshot([values,-values],ww,fields,top)
    sector=pd.Series(["X"]*10+["Y"]*9+[None],index=codes)
    result=diag.compare_targets(pre,post,top,sector,yes)
    assert result["available"] and len(result["stocks"])==20
    assert result["cash"]==pytest.approx([0,0]) and result["top10"]==pytest.approx([1,1])
    industries={r["name"]:r for r in result["industries"]}
    assert industries["X"]["before"]==-.5 and industries["X"]["after"]==pytest.approx(.5)
    assert industries["UNKNOWN"]["benchmark"]==.05
    assert not diag.compare_targets(pre.iloc[:9],post,top,sector,yes)["available"]


def test_config_changes_key():
    p=draft()
    assert diag.payload_hash(p)!=diag.payload_hash({**p,"top_n":30})
