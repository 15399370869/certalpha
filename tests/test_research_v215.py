"""Offline controls for the preregistered novelty policy."""
from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from certalpha import autoresearch_web as web
from certalpha.autoresearch_benchmark import run, verify
from certalpha.factor_diagnostics import Period
from certalpha.factor_repair import Formula, MechanismFormula, execute
from certalpha.research_v215 import Falsifier, components, decide, measure, single_targets
from certalpha.research_v29 import replay

DATES = [str(x.date()) for x in pd.bdate_range("2020-01-01",periods=50)]
FORMULA = MechanismFormula("trend", smooth=3, mechanism="interaction:breakout:relative_volume:low")
BASE = dict(status="keep",reason="development_thresholds_met")


def fixture():
    rng = np.random.default_rng(125)
    ix = pd.bdate_range("2018-09-03",periods=580)
    def frame(x):
        return pd.DataFrame(x,index=ix,columns=[str(i) for i in range(40)])
    shape = (len(ix),40)
    price = frame(100*(1+rng.normal(0,.01,shape)).cumprod(axis=0))
    data = dict(close=price,open=price*.999,volume=frame(rng.uniform(2,200,shape)),
                is_tradable=frame(1),flag_limit_up=frame(0),flag_limit_down=frame(0),
                universe_member=frame(1))
    data["universe_member"].iloc[80:120,0] = 0
    return Period(data,ix[80],ix[329]),Period(data,ix[330],ix[-1])


def proof():
    controls = {k:v.code() for k,v in components(FORMULA).items()}
    paths = {k:{entry:dict(net=dict.fromkeys(DATES,.001 if k=="joint" else 0.),locked=0)
                for entry in ["1","2"]} for k in ["joint",*controls]}
    return dict(controls=controls,paths=paths)


def test_beats_both_legs_but_not_rank_sum_and_delayed_entry():
    data = proof()
    assert decide(BASE,FORMULA,DATES,data)["status"]=="keep"
    data["paths"]["additive"]["2"]["net"] = dict.fromkeys(DATES,.0006)
    result = decide(BASE,FORMULA,DATES,data)
    assert result["reason"]=="component_not_beaten"
    checks = result["novelty"]["checks"]
    assert sum(x["status"]=="keep" for x in checks)==5
    assert checks[-1]["mean_bp"]==pytest.approx(4)
    assert BASE["status"]=="keep"


def test_locks_uncertainty_and_missing_legs_cannot_pass():
    data = proof()
    data["paths"]["context"]["1"]["locked"] = 1
    assert decide(BASE,FORMULA,DATES,data)["reason"]=="novelty_inconclusive"
    data["paths"]["context"] = None
    assert decide(BASE,FORMULA,DATES,data)["status"]=="insufficient"
    data = proof()
    data["paths"]["joint"]["2"]["net"] = dict(zip(DATES,[-.1]*25+[.11]*25))
    assert decide(BASE,FORMULA,DATES,data)["status"]=="insufficient"
    data["paths"]["context"]["1"]["net"].pop(DATES[-1])
    with pytest.raises(ValueError,match="component evidence"):
        decide(BASE,FORMULA,DATES,data)
    data = proof()
    del data["paths"]["driver"]
    with pytest.raises(ValueError,match="controls"):
        decide(BASE,FORMULA,DATES,data)
    with pytest.raises(ValueError,match="missing"):
        decide(BASE,FORMULA,DATES,None)


def test_pre_blend_fingerprint_blocks_alias_at_ninety_percent():
    task = "trend-17-E"
    policy = Falsifier([task],10)
    def path(start):
        return {d:sorted(map(str,range(start,start+20))) for d in DATES}
    policy.register(task+"/0",DATES,path(0),path(0))
    data = dict(proof(),single=path(2))
    result = policy.guard(BASE,FORMULA,DATES,data,path(12))
    assert result["reason"]=="duplicate_exposure"
    assert result["novelty"]["nearest"]["single"]["overlap"]==.9
    data["single"] = path(3)
    assert policy.guard(BASE,FORMULA,DATES,data,path(12))["status"]=="keep"
    assert policy.guard(BASE,FORMULA,DATES,data,path(2))["status"]=="discard"
    data["single"] = {}
    assert policy.guard(BASE,FORMULA,DATES,data,path(12))["status"]=="insufficient"


def test_refuted_recipe_cannot_return_through_new_window():
    from dataclasses import asdict
    task = "trend-17-E"
    policy = Falsifier([task],10)
    data = proof()
    data["paths"]["driver"]["1"]["net"] = dict.fromkeys(DATES,.001)
    result = decide(BASE,FORMULA,DATES,data)
    policy.observe(task,dict(formula=asdict(FORMULA),edit="mechanism="+FORMULA.mechanism),
                   dict(status="EVALUATED",decision=result,candidate_id=task+"/5",schedule=DATES,
                        targets={d:sorted(map(str,range(20))) for d in DATES}))
    diag = dict(groups=dict(relative_volume=dict(low=dict(days=50,mean=.04),high=dict(days=50,mean=.01))))
    menu,_,_ = policy.allocation(task,10,Formula("trend",window=12),set(),diag,False,False)
    assert FORMULA.mechanism in policy.refuted
    assert not any(c.mechanism==FORMULA.mechanism for c in menu.values())
    assert all(c.window==12 for c in menu.values())
    assert policy.stats()["novelty"]["component_tests"]==6


def test_component_order_pit_and_modifiers():
    dev,_ = fixture()
    refs = components(FORMULA)
    volume = dev.data["volume"]
    low = (-volume/volume.rolling(20).mean()).where(dev.eligible).rank(axis=1)
    expected = low.rolling(3).mean().where(dev.eligible).rank(axis=1,pct=True)
    state = execute(refs["context"],dev.panel,dev.eligible,dev.data)
    pd.testing.assert_frame_equal(expected,state)
    assert len(single_targets(state.loc[dev.ix]))==len(dev.schedule)
    f = replace(FORMULA,condition="stable",curve="clip")
    refs = components(f)
    assert set(refs)=={"driver","context","additive","unweighted","weight"}
    assert refs["driver"].condition=="stable" and refs["driver"].curve=="clip"
    assert refs["unweighted"]==replace(f,condition="none")
    assert refs["weight"].smooth==1
    checked = decide(BASE,f,dev.schedule,measure(dev,f))
    assert len(checked["novelty"]["checks"])==10


def test_gate_integration_offline_and_replay(tmp_path,monkeypatch):
    dev,audit = fixture()
    monkeypatch.setattr(web,"RUNS",tmp_path)
    cfg=dict(mode="falsify_v215",families=["reversal"],seeds=[193,197],budget=10,provider=None)
    assert "--falsify-v215" in web.plan(cfg)
    with pytest.raises(ValueError):
        web.plan(dict(cfg,provider="forbidden"))
    d=tmp_path/"autoresearch_v2_v215"
    with pytest.raises(ValueError):
        run(d,dev,lambda:audit,binding={},compose=True,falsify=True,budget=10)
    summary=run(d,dev,lambda:audit,binding={"universe":"synthetic"},falsify=True,budget=10)
    stats=verify(d)["productivity"]["diversity"]["novelty"]
    assert sum(stats["reasons"].values())==stats["screened"]
    assert web.detail(d.name)["contract_version"]=="v2.15"
    events=[json.loads(l) for l in (d/"events.jsonl").read_bytes().splitlines()]
    corrupted=deepcopy(events)
    row=next(e["payload"] for e in corrupted if e["kind"]=="AUDIT")
    row["novelty_audit"]["schedule"].reverse()
    with pytest.raises(ValueError,match="audit schedule"):
        replay(corrupted,summary["protocol"],summary["rows"])
    root=next(e["payload"] for e in events if e["kind"]=="RESULT")
    root["single_targets"][dev.schedule[0]]=["alias"]*20
    with pytest.raises(ValueError,match="fingerprint"):
        replay(events,summary["protocol"])


def test_historical_checks_recomputed_from_paths():
    from certalpha.autonomous_research import judge
    from certalpha.research_v215 import audit_evidence, replay_audit
    _,hist=fixture()
    root=hist.evaluate(Formula("trend"))
    chosen=dict(hist.evaluate(FORMULA))
    # A controlled positive ordinary gate forces verification of all six stress contrasts.
    chosen.update(net=root["net"]+.01,ic=root["ic"]+.2,composite_ic=root["composite_ic"]+.2)
    base=judge(root,root,chosen)
    assert base["status"]=="keep"
    data=audit_evidence(hist,FORMULA,root,chosen,base)
    actual=decide(base,FORMULA,hist.schedule,data["proof"])
    row=dict(baseline_net=root["net"].to_dict(),net=chosen["net"].to_dict(),audit=actual)
    replay_audit(row,data,FORMULA,data["dates"])
    data["proof"]["paths"]["additive"]["1"]["net"][hist.schedule[0]]+=.01
    with pytest.raises(ValueError,match="verdict mismatch"):
        replay_audit(row,data,FORMULA,data["dates"])
