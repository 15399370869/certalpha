"""One question, real calculation on synthetic panels, never use the local provider."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from certalpha import inquiry as iq, inquiry_design as design
from certalpha.factor_diagnostics import Period
from certalpha.search_evidence_journal import SearchEvidenceJournal

FACTS = {"relative_volume":{"label":"相对成交量","stronger":"high"},
         "volatility":{"label":"价格波动","stronger":"high"}}
TEXT = "短期反转会随交易拥挤增强吗？"
REQUEST = dict(mode="inquiry", family="reversal", question=TEXT, provider="a")
PLAN = dict(action="test", question="放量是否反映短期反转的交易压力？", evidence="relative_volume",
            direction="high", rival="volatility", basis="相对成交量高的一组表现更好",
            mechanism="放量下流动性冲击可能推动反转", alternative="价格波动可能同时导致成交量上升",
            distinguish="分层后差异消失则不能排除混杂")
GOOD = dict(effect=dict(status="supports",days=180), imbalance=dict(mean=.08, days=180))


@pytest.mark.parametrize("change", [dict(seeds=[1]), dict(family=["trend"]), dict(budget=1),
                                     dict(provider="other"), dict(question="用二十个参数随机搜索"),
                                     dict(question="复核结果显示这个效果很好")])
def test_input_gate(change):
    with pytest.raises(ValueError):
        iq.validate(dict(REQUEST, **change),dict(fingerprint="a",model="fake"))


@pytest.mark.parametrize("change", [dict(evidence="made_up"),dict(rival="relative_volume"),
                                    dict(direction="low"),dict(window=12),dict(basis="相对成交量高组IC为0.99"),
                                    dict(alternative="这是另外一种机制")])
def test_unbound_design(change):
    with pytest.raises(iq.Halt):
        design.decision(json.dumps(dict(PLAN, **change)), FACTS)


def test_no_identical_experiment(tmp_path):
    key = iq.trial_id("reversal",PLAN)
    iq.reserve(tmp_path,key,"first")
    with pytest.raises(iq.Halt,match="first"):
        iq.reserve(tmp_path,iq.trial_id("reversal",dict(PLAN, direction="low",rival="liquidity")),"second")


def test_cutoffs():
    dates = pd.bdate_range("2020-01-01",periods=200)
    s = pd.Series(.01,index=dates)
    assert design.summarize(s,dates)["status"]=="supports"
    assert design.summarize(-s,dates)["status"]=="contradicts"
    s.iloc[100:] *= -1
    assert design.summarize(s,dates)["status"]=="mixed"
    assert design.summarize(s.iloc[:160],dates)["status"]=="insufficient"
    assert not design.warrants_control(dict(GOOD,imbalance=dict(mean=.049,days=180)))
    assert not design.warrants_control(dict(GOOD,imbalance=dict(mean=.1,days=150)))


@pytest.mark.parametrize("status", ["supports","mixed","insufficient","contradicts"])
def test_only_registered_control_and_no_feedback(tmp_path,monkeypatch,status):
    out = tmp_path / (iq.PREFIX+"test")
    log = SearchEvidenceJournal(out/"events.jsonl",binding={})
    timeline = []
    def load(dates):
        timeline.append(dates)
        return SimpleNamespace(start=pd.Timestamp(dates[0]),end=pd.Timestamp(dates[1]))
    monkeypatch.setattr(iq,"discover",lambda *x:FACTS)
    monkeypatch.setattr(iq,"coverage",lambda *x:[dict(first="relative_volume",second="volatility",days=200,eligible=200)])
    def measure(period,*args,control=False):
        timeline.append("control" if control else "main")
        records = [json.loads(line)["kind"] for line in log.path.read_bytes().splitlines()]
        assert "REGISTER" in records
        assert not control or "CONTROL_PLAN" in records
        if period.start.year==2021:
            assert "LOCK" in records
        return dict(GOOD,effect=dict(status=status,days=180))
    monkeypatch.setattr(iq,"measure",measure)
    def model(out,journal,campaign,name,prompt,data):
        assert iq.REVIEW not in timeline
        assert "history" not in data and "2021" not in str(data)
        timeline.append(name)
        if name=="design":
            return json.dumps(PLAN)
        assert data["new_observations"]["M2"]["mean"]==.08
        return json.dumps(dict(action="control", evidence="M2", reason="需要排查波动差异导致的混杂"))
    iq.conduct(out,log,REQUEST,load,None,solicit=model)
    log.close()
    expected = [iq.DISCOVERY,"design",iq.PRIMARY,"main"]
    if status=="supports":
        expected += ["review","control",iq.REVIEW,"main","control"]
    else:
        expected += [iq.REVIEW,"main"]
    assert timeline==expected
    assert iq.view(out,False)["state"]=="unconfirmed"
    (out/"summary.json").write_text(json.dumps({"tail":log.previous}))
    assert iq.view(out,False)["verified"]
    (out/"question.json").write_text(json.dumps(REQUEST))
    assert iq.duplicate_question(tmp_path,REQUEST) == out.name
    log.path.write_bytes(log.path.read_bytes().replace(b'"PRIMARY"',b'"FAKE"'))
    with pytest.raises(ValueError):
        iq.view(out,False)


def test_no_evidence_no_request(tmp_path,monkeypatch):
    monkeypatch.setattr(iq,"discover",lambda *x:{})
    period=SimpleNamespace(start=pd.Timestamp(iq.DISCOVERY[0]),end=pd.Timestamp(iq.DISCOVERY[1]))
    iq.execute_study(tmp_path, dict(REQUEST,model="mock"),{}, lambda dates:period,lambda:None)
    result=iq.view(tmp_path,False)
    assert result["state"]=="stopped"
    assert [r["kind"] for r in result["events"]]==["RUN","OBSERVE","EVIDENCE","HALT"]


def test_real_math():
    days = pd.bdate_range("2018-08-01","2019-12-31")
    a,b=np.indices((len(days),130))
    def frame(v):
        return pd.DataFrame(v,index=days)
    close=frame(20+np.sin(a*.17+b)+np.cos(a*(b+1)*.0005))
    data=dict(close=close,open=close*.999,volume=frame(50+20*np.cos(a*b*.013)+b),
              is_tradable=close*0+1,universe_member=close*0+1,
              flag_limit_up=close*0,flag_limit_down=close*0)
    p=Period(data,*iq.DISCOVERY)
    facts=design.discover(p,"reversal")
    assert set(facts)==set(design.STATES)
    counts = design.coverage(p,"reversal")
    assert len(counts)==3 and all(len(c["minima"])==4 for c in counts)
    for key in facts:
        res=design.measure(p,"reversal",dict(PLAN,evidence=key))
        assert res["effect"]["days"]>200 and res["economic"]["n_pairs"]>=40
    assert len(design.measure(p,"reversal",PLAN,control=True)["strata"])==2


def test_no_control_without_new_reference():
    with pytest.raises(iq.Halt):
        design.decision(json.dumps(dict(action="control", evidence="M1", reason="没有新的混杂观察")), FACTS, follow=True)


def test_failed_provider_no_fallback(tmp_path):
    calls=[]
    class Campaign:
        task = {}
        def for_candidate(self, name):
            calls.append(name)
            raise ConnectionError("never display secrets")
    journal = SearchEvidenceJournal(tmp_path/"events.jsonl",binding={})
    with pytest.raises(iq.Halt,match="模型调用失败"):
        iq.ask(tmp_path,journal,Campaign(),"design","prompt",{})
    journal.close()
    assert calls==["design"]
    assert b"secrets" not in journal.path.read_bytes()


def test_user_cancel_before_reading_data(tmp_path):
    (tmp_path/"cancel.request").touch()
    iq.execute_study(tmp_path,dict(REQUEST,model="fake"),{},lambda dates:pytest.fail("loaded"),lambda:None)
    assert iq.view(tmp_path,False)["state"]=="stopped"


def test_clarify_missing_metric_definition_once(tmp_path):
    old = tmp_path/(iq.PREFIX+"prior")
    req = dict(REQUEST, model="one")
    binding=dict(family=req["family"],question=TEXT,files={"x":"original"}, discovery=iq.DISCOVERY,
                 primary=iq.PRIMARY,history=iq.REVIEW,rules=iq.RULES)
    log=SearchEvidenceJournal(old/"events.jsonl",binding=binding)
    (old/"question.json").write_text(json.dumps(req))
    for kind, data in [("OBSERVE",{}),("EVIDENCE",dict(observations=FACTS)),("REQUEST",{}),
                       ("RECEIPT",dict(state="matched")),("HALT",dict(reason="AI 建议停止"))]:
        log.append(kind,data)
    log.close()
    (old/"summary.json").write_text(json.dumps(dict(tail=log.previous)))
    out=tmp_path/(iq.PREFIX+"new")
    log=SearchEvidenceJournal(out/"events.jsonl",binding=dict(binding,measurement=design.MEASUREMENT))
    assert iq.clarification_source(out,req)["id"]==old.name
    with pytest.raises(iq.Halt):
        iq.clarification_source(out,req)
    log.close()


def test_inadequate_control_stops_before_registration(tmp_path, monkeypatch):
    monkeypatch.setattr(iq,"discover",lambda *x:FACTS)
    monkeypatch.setattr(iq,"coverage",lambda *x:[dict(first="relative_volume",second="volatility",days=200,eligible=3)])
    log=SearchEvidenceJournal(tmp_path/"events.jsonl",binding={})
    def load(dates):
        assert dates==iq.DISCOVERY
        return SimpleNamespace(start=pd.Timestamp(dates[0]),end=pd.Timestamp(dates[1]))
    with pytest.raises(iq.Halt,match="分层后共同样本不足"):
        iq.conduct(tmp_path,log,REQUEST,load,None,solicit=lambda *x:json.dumps(PLAN))
    log.close()
    assert b"REGISTER" not in log.path.read_bytes()
