"""No network, no research files. Fixture is the synthetic 30-stock V2 panel."""
import json
from copy import copy, deepcopy

import pandas as pd
import pytest

from test_autoresearch_v2 import periods, make_reply
from certalpha import autoresearch_web, research_v213 as v213
from certalpha.autoresearch_benchmark import run, verify
from certalpha.factor_repair import Formula
from certalpha.hypothesis_engine import propose


def test_single_judge_preserves_evidence_requirements():
    dates=pd.Index(range(50))
    def sample(ret,rank=.02):
        return dict(schedule=dates,net=pd.Series(ret,index=dates),ic=pd.Series(rank,index=dates),
                    composite_ic=pd.Series(-1.,index=dates))
    base=sample(0.)
    better=sample(.001)
    assert v213.judge(base,base,better)["status"]=="keep"
    assert v213.judge(base,sample(.0008),better)["status"]=="discard"
    assert v213.judge(base,base,sample(.1,.014))["reason"]=="ic_guard_failed"
    better["net"]=better["net"].iloc[:39]
    assert v213.judge(base,base,better)["status"]=="insufficient"


def test_search_invariant_to_blend_and_audit(tmp_path,periods,monkeypatch):
    dev,audit=periods
    def once(folder,variant):
        d=copy(dev)
        if variant:
            d.base=d.base*(-100)
        d.evaluate=lambda f:pytest.fail("combined evaluator called during search")
        def load():
            events=(folder/"events.jsonl").read_text("utf8").splitlines()
            assert json.loads(events[-1])["kind"]=="FREEZE"
            a=copy(audit)
            if variant:
                a.labels={k:-v for k,v in a.labels.items()}
            return a
        result=run(folder,d,load,binding={},standalone=True,budget=5)
        assert verify(folder)["single_decisions"]>0
        ev=[json.loads(x) for x in (folder/"events.jsonl").read_text("utf8").splitlines()]
        assert all("composite" not in json.dumps(e["payload"]) for e in ev if e["kind"] in ("RESULT","ATTEMPT","PROPOSAL"))
        return ev,result
    ev,a=once(tmp_path/"one",False)
    other,b=once(tmp_path/"two",True)
    def path(events):
        return [(x["kind"],x["payload"]) for x in events if x["kind"] not in ("AUDIT","END")]
    assert path(ev)==path(other)
    assert a["rows"][0]["historical_ic"]!=b["rows"][0]["historical_ic"]
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from run_autoresearch_v2 import report
    view=deepcopy(a)
    view["protocol"]["source"]["universe"]="fixture"
    report(tmp_path/"one",view)
    rendered=(tmp_path/"one"/"report.md").read_text("utf8")
    assert v213.FALSIFIER in rendered and "仅按单因子排名选股" in rendered
    assert "单式及合成" not in rendered and "趋势与候选各占一半" not in rendered
    wrong=deepcopy(ev)
    dec=next(e["payload"]["decision"] for e in wrong if e["kind"]=="RESULT" and "decision" in e["payload"])
    dec["status"]="tampered"
    with pytest.raises(ValueError,match="decision mismatch"):
        v213.replay(wrong,a["protocol"],a["rows"])


def test_no_composite_in_model_objective():
    import random
    f=Formula("reversal")
    menu=dict(f.children(False))
    lead=dict(id="decay",anomaly="后半段 IC 下降",evidence={})
    class Fake:
        model=last_model="stub"
        def chat(self,_,message):
            payload=json.loads(message)
            assert "standalone Top20" in payload["objective"]
            assert "trend60" not in message and "合成" not in message
            return json.dumps(make_reply(payload))
    edit,_=propose("E",f,menu,[],{},random.Random(1),Fake(),candidates={"smooth=3":lead},standalone=True)
    assert edit=="smooth=3"


def test_single_web_contract_and_mode_separation(tmp_path,periods):
    args=autoresearch_web.plan(dict(families=["volume"],mode="single_v213",seeds=[17],budget=5,provider=None))
    assert args[0]=="search" and "--single-v213" in args and "--model" not in args
    with pytest.raises(ValueError):
        run(tmp_path,periods[0],lambda:periods[1],binding={},standalone=True,quality=True)

