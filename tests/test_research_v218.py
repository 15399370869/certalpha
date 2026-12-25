"""Offline tests for source timing, ablation controls and prospective routing."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from certalpha import autoresearch_web as web
from certalpha.autoresearch_benchmark import run, verify
from certalpha.factor_diagnostics import Period
from certalpha.factor_repair import MechanismFormula
from certalpha.research_v215 import _score, components, comparisons, measure
from certalpha.research_v218 import NEW, FIXED, ADAPTIVE, Expander
from certalpha.research_v29 import replay


def test_report_disclosure_dates_are_strict_and_deduplicated(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from research_sources import report_counts
    ix=pd.to_datetime(["2019-01-04","2019-01-07","2019-04-04","2019-04-05"])
    df=pd.DataFrame({"Stkcd":["A"]*6+["B"],"ReportID":["r","r","s","t","",None,"r"],
        "DeclareDate":["2019-01-04","2019-01-07","2019-01-06","bad","2018-01-01","2019-01-03","2019-04-04"]})
    df["Rptdt"]=df.DeclareDate
    counts=report_counts(df,ix,["A","B","C"])
    assert np.isnan(counts.A.iloc[0]) and counts.A.iloc[1:].tolist()==[2,2,1]
    assert counts.B.iloc[:3].isna().all() and counts.B.iloc[-1]==1 and counts.C.isna().all()
    pd.testing.assert_frame_equal(counts.iloc[:2],report_counts(df.iloc[:3],ix[:2],["A","B","C"]))
    assert report_counts(df.iloc[:1],ix,["A"]).iloc[-1,0]==0
    df.loc[0,"Rptdt"]="2019-01-07"
    df.loc[2,"Rptdt"]=None
    assert report_counts(df,ix,["A"]).iloc[:2].isna().all().all()
    assert report_counts(df,ix,["A"]).iloc[-1,0]==1


def test_support_mismatch_is_inconclusive(periods,monkeypatch):
    from certalpha import research_v215 as guard
    dev,_=periods
    f=MechanismFormula("low_vol",mechanism="source_range")
    def sparse(period,formula):
        s=_score(period,formula)
        if formula!=f:
            s=s.copy()
            s.iloc[0,1]=np.nan
        return s
    monkeypatch.setattr(guard,"_score",sparse)
    evidence=measure(dev,f)
    assert evidence["support_mismatch"]=={"simpler":1}
    checks=comparisons(f,dev.schedule,evidence)
    assert len(checks)==2 and all(r["reason"]=="stock_support_differs" for r in checks)
    evidence["paths"]["simpler"]=evidence["paths"]["joint"]
    with pytest.raises(ValueError,match="mismatch"):
        comparisons(f,dev.schedule,evidence)


@pytest.fixture(scope="module")
def periods():
    rng=np.random.default_rng(239)
    ix=pd.bdate_range("2018-09-03",periods=590)
    shape=(len(ix),48)
    def frame(v):
        return pd.DataFrame(v,index=ix,columns=list(map(str,range(48))))
    close=frame(100*(1+rng.normal(0,.013,shape)).cumprod(axis=0))
    volume=frame(rng.uniform(100,2000,shape))
    extra=dict(high=close*1.02,low=close*.98,amount=volume*close,
               rpt_cnt_3m=frame(rng.integers(0,10,shape)).astype(float))
    extra["rpt_cnt_3m"].iloc[:,0]=np.nan
    def build(start,stop):
        s=Period(dict(close=close,open=close*.997,volume=volume,is_tradable=frame(1),
            flag_limit_up=frame(0),flag_limit_down=frame(0),universe_member=frame(1),**extra),
            ix[start],ix[stop])
        s.panel=pd.concat([s.panel,pd.concat({k:s.data[k] for k in extra},axis=1)],axis=1)
        return s
    return build(85,334),build(335,589)


def test_rivals_are_executable_and_coverage_matched(periods):
    dev,_=periods
    assert len(NEW)==16
    for key,h in NEW.items():
        child=MechanismFormula(h.family,mechanism=key)
        score=_score(dev,child)
        assert score.count(axis=1).min()>=40
        rivals=components(child)
        assert "simpler" in rivals
        for rival in rivals.values():
            assert score.notna().equals(_score(dev,rival).notna())
        if "rpt_cnt_3m" in h.expression:
            assert "other_leg" in rivals and score["0"].isna().all()
    with pytest.raises(ValueError):
        MechanismFormula("trend",mechanism="source_unknown")


def test_ablation_missing_leg_blocks_retention(periods):
    dev,_=periods
    f=MechanismFormula("trend",mechanism="source_diffusion")
    proof=measure(dev,f)
    assert len(comparisons(f,dev.schedule,proof))==4
    del proof["paths"]["other_leg"]
    with pytest.raises(ValueError,match="controls"):
        comparisons(f,dev.schedule,proof)


def test_router_pilot_floor_and_credit():
    tasks=["trend-17-E"]
    fixed=Expander(tasks,20,FIXED)
    adaptive=Expander(tasks,20,ADAPTIVE)
    ledger=dict(interaction=dict(attempts=4,separated=4,mechanisms=0),
                source=dict(attempts=4,separated=2,mechanisms=1))
    assert fixed.route(10,ledger)==adaptive.route(5,ledger)=="interaction"
    assert adaptive.route(10,ledger)=="source"
    ledger["interaction"]["attempts"]=3
    assert adaptive.route(10,ledger)=="interaction"
    ledger["interaction"]["attempts"]=5
    adaptive.redirects=4
    assert adaptive.route(15,ledger)=="interaction"
    adaptive.routes={"a":"edit","b":"edit","c":"source","d":"source"}
    adaptive.paths=dict.fromkeys(adaptive.routes,{})
    adaptive.by_id=dict.fromkeys(adaptive.routes,"source_crowd")
    adaptive.retained=set(adaptive.routes)
    adaptive.neighbors={"c"}
    adaptive.unknown={"d"}
    assert adaptive.ledger()==dict(edit=dict(attempts=2,separated=2,mechanisms=1),
                                   source=dict(attempts=2,separated=0,mechanisms=0))


@pytest.mark.parametrize("mode,flag,version",[("sources_v217","sources",FIXED),("adaptive_v218","adaptive_sources",ADAPTIVE)])
def test_campaign_and_web_replay(tmp_path,periods,mode,flag,version,monkeypatch):
    dev,hist=periods
    monkeypatch.setattr(web,"RUNS",tmp_path)
    cfg=dict(mode=mode,families=["trend"],seeds=[239,241],budget=10,provider=None)
    assert "--"+mode.replace("_","-") in web.plan(cfg)
    with pytest.raises(ValueError):
        web.plan(dict(cfg,provider="forbidden"))
    directory=tmp_path/("autoresearch_v2_"+mode)
    kwargs=dict(binding={"universe":"synthetic"},families=("trend",),budget=10)
    with pytest.raises(ValueError):
        run(directory,dev,lambda:hist,**kwargs,sources=True,adaptive_sources=True)
    s=run(directory,dev,lambda:hist,**kwargs,**{flag:True})
    assert s["protocol"]["contract_version"]==version
    verified=verify(directory)
    routed=verified["productivity"]["diversity"]["routing"]
    assert sum(r["attempts"] for r in routed.values())==10
    assert routed["source"]["attempts"]>=2
    assert web.detail(directory.name)["verified"]
    events=[json.loads(l) for l in (directory/"events.jsonl").read_bytes().splitlines()]
    ledger=next(e["payload"]["routing"] for e in events if e["kind"]=="ATTEMPT")
    ledger["prior"]["interaction"]=dict(attempts=100,separated=100,mechanisms=100)
    with pytest.raises(ValueError,match="menu or reserve"):
        replay(events,s["protocol"])
