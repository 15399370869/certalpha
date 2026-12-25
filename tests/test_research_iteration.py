"""Offline, isolated tests of pre-evaluation checks, replay and content-addressed appends."""
from contextlib import nullcontext
import json
import numpy as np
import pandas as pd
import pytest

from certalpha import history_signals as hs, research_iteration as ri
from certalpha.autoresearch_benchmark import run, verify
from certalpha.autoresearch_review import reconcile, verify_plans
from certalpha.factor_diagnostics import Period
from certalpha.factor_repair import Formula
from certalpha.research_preparation import historical
from certalpha.search_evidence_journal import SearchEvidenceJournal, digest


def make_data(year,seed):
    rng=np.random.default_rng(seed)
    dates=pd.bdate_range(f"{year-1}-09-01",f"{year+1}-12-31")
    cols=[str(i) for i in range(35)]
    def frame(a):
        return pd.DataFrame(a,index=dates,columns=cols)
    shape=len(dates),len(cols)
    close=frame(20*(1+rng.normal(0,.012,shape)).cumprod(axis=0))
    return dict(close=close,open=close*.999,volume=frame(rng.uniform(5,100,shape)),
                universe_member=frame(1),is_tradable=frame(1),
                flag_limit_up=frame(0),flag_limit_down=frame(0))


def study(path,formulas):
    protocol=dict(schema="certalpha.autoresearch/v2",pool_admitted=False,independent_validation=False)
    writer=SearchEvidenceJournal(path/"events.jsonl",binding=protocol)
    for i,f in enumerate(formulas):
        writer.append("PROPOSAL",dict(candidate_id=f"test/{i}",code=f.code()))
    writer.append("FREEZE",{})
    writer.append("AUDIT",dict(code=Formula("low_vol",8).code()))
    summary=dict(protocol=protocol)
    writer.append("END",dict(summary_digest=digest(summary)))
    writer.close()
    (path/"summary.json").write_text(json.dumps(dict(summary,tail=writer.previous)),"utf8")
    return path


@pytest.fixture
def archive(tmp_path,monkeypatch):
    data=make_data(2019,711)
    panel=pd.concat({"close":data["close"],"volume":data["volume"]},axis=1)
    def panel_data():
        return panel,data["close"].notna(),"f"*64
    monkeypatch.setattr(hs,"panel_data",panel_data)
    monkeypatch.setattr(ri,"panel_data",panel_data)
    cache=tmp_path/"archive"
    old=study(tmp_path/"autoresearch_v2_old",[Formula("trend")])
    assert hs.build([],tmp_path,cache)["stored"]==1
    return cache,old,data


def test_append_reuses_blocks_no_audit_and_retry_is_idempotent(archive,monkeypatch):
    cache,old,_=archive
    work=old.parent
    original,first=hs.read_index(cache)
    pinned=ri.Reference(True,cache)
    called=[]
    real=hs.execute
    def counted(*a,**kw):
        called.append(1)
        return real(*a,**kw)
    monkeypatch.setattr(hs,"execute",counted)
    path=study(work/"autoresearch_v2_next",[Formula("trend"),Formula("trend",13),Formula("trend",13)])
    result=hs.extend(path,cache)
    assert result["added"]==result["reused"]==len(called)==1
    current,key=hs.read_index(cache)
    assert first!=key and pinned.check(Formula("trend"))["tested"]==1
    assert len(current["parts"])==2 and current["parts"][0]==original["parts"][0]
    assert current["stats"]["stored"]==2 and current["stats"]["journals"]==2
    assert {r["code"]["expression"] for r in current["rows"]}=={Formula("trend",n).code()["expression"] for n in (5,13)}
    assert ri.Reference(True,cache).check(Formula("trend",13))["flagged"]["same"]>=1
    assert hs.extend(path,cache)["status"]=="unchanged"
    assert hs.read_index(cache)[1]==key and len(called)==1
    assert hs.build([],work,cache)["reused"]==2 and len(called)==1


def test_interrupted_publish_bad_journal_and_corrupt_segments(archive,monkeypatch):
    cache,old,_=archive
    before=hs.read_index(cache)
    path=study(old.parent/"autoresearch_v2_next",[Formula("trend",13)])
    real=hs.save
    def broken(p,obj):
        if p==cache/"index.json":
            raise OSError("interrupted")
        real(p,obj)
    monkeypatch.setattr(hs,"save",broken)
    with pytest.raises(OSError):
        hs.extend(path,cache)
    assert hs.read_index(cache)==before
    monkeypatch.setattr(hs,"save",real)
    assert hs.extend(path,cache)["added"]==1
    index,key=hs.read_index(cache)
    s=json.loads((path/"summary.json").read_bytes())
    (path/"summary.json").write_text(json.dumps(dict(s,changed=True)))
    with pytest.raises(ValueError,match="summary"):
        hs.extend(path,cache)
    (cache/(index["parts"][-1][0]+".bin")).write_bytes(b"bad")
    with pytest.raises(ValueError,match="rank cache"):
        hs.extend(old,cache)
    assert hs.read_index(cache)[1]==key


def test_writer_timeout_cannot_publish_unlocked(archive,monkeypatch):
    from certalpha import task_control
    cache,old,_=archive
    before=hs.read_index(cache)
    monkeypatch.setattr(task_control,"file_lock",lambda *a,**k:nullcontext(False))
    with pytest.raises(TimeoutError):
        hs.extend(old,cache)
    assert hs.read_index(cache)==before


def test_prefer_unseen_and_only_evidence_backed_repair(archive):
    cache,_,_=archive
    policy=ri.Reference(True,cache).policy
    parent=Formula("trend")
    menu=dict(parent.children(False))
    def item(n):
        return dict(days=50,mean=n)
    diag=dict(early=item(.05),late=item(.01),last_test=dict(status="discard",reason="net_gain_below_minimum"))
    known=[ri.formula_key(menu["smooth=3"])]
    policy.update(known=known,known_hash=digest(known))
    plans,guide=ri.plan(policy,parent,menu,diag)
    assert guide["reason"]=="net" and guide["avoided"]==["smooth=3"]
    assert "smooth=3" not in plans and "smooth=5" in plans and "window=8" not in plans
    assert not ri.plan(policy,parent,menu,{"last_test":diag["last_test"]})[0]
    assert ri.repair(dict(status="discard",ic_up_net_down=True))[0]=="divergence"
    assert ri.repair(dict(status="insufficient"))==("coverage",[])
    assert ri.repair(dict(status="failed",reason="invalid_proposal"))==("proposal",[])
    assert ri.repair(dict(status="failed",reason="IOError"))==("execution",[])
    with pytest.raises(ValueError):
        ri.plan(dict(policy,known=[]),parent,menu,diag)


def test_real_loop_before_evaluation_no_duplicate_model_request_and_replay(archive,monkeypatch):
    cache,old,data=archive
    parent=Formula("reversal")
    study(old.parent/"autoresearch_v2_prior",[f for _,f in parent.children(False)])
    hs.build([],old.parent,cache)
    ref=ri.Reference(True,cache)
    monkeypatch.setattr(ri,"Reference",lambda adaptive:ref)
    dev=Period(data,*ri.WINDOW)
    def audit():
        return Period(make_data(2021,18),"2021-01-01","2021-12-31")
    class Model:
        task={"task_id":"isolated","identity":{"requested_model":"offline"}}
        def chat(self,*args,**kwargs):
            pytest.fail("unexpected model request")
    out=old.parent/"result"
    order=[]
    check,ev=ref.check,dev.evaluate
    def checked(f):
        order.append("checked")
        return check(f)
    def evaluated(f):
        order.append("evaluated")
        return ev(f)
    ref.check=checked
    dev.evaluate=evaluated
    binding=dict(history_policy=ri.VERSION,preparation=historical(["reversal"],dev.start))
    summary=run(out,dev,audit,binding=binding,budget=1,model=Model())
    assert order==["evaluated","checked","evaluated"]
    assert summary["rows"][0]["model_requests"]==0 and summary["rows"][0]["spent"]==1
    assert verify(out)["verified"] and not reconcile(out,summary)["issues"]
    log=list(map(json.loads,(out/"events.jsonl").read_bytes().splitlines()))
    att=next(e["payload"] for e in log if e["kind"]=="ATTEMPT")
    prop=next(e["payload"] for e in log if e["kind"]=="PROPOSAL" and e["payload"]["parent_candidates"])
    assert att["strategy"]["all_seen"] and not att["model_request"] and not prop["references"]["sent"]
    assert prop["archive_check"]["status"]=="computed"
    assert "diagnostics" not in prop["archive_check"]
    prop["archive_check"]["tested"]+=1
    with pytest.raises(ValueError,match="binding"):
        ri.verify_checks(summary["protocol"],log)
    att["strategy"]["all_seen"]=False
    with pytest.raises(ValueError,match="plan changed"):
        verify_plans(log,summary["protocol"])


def test_control_isolation_and_unavailable_archive(monkeypatch):
    def missing(*a):
        raise FileNotFoundError
    monkeypatch.setattr(ri,"Reference",missing)
    protocol=dict(source=dict(history_policy=ri.VERSION),arms={"E":"ordinary"},search=ri.WINDOW)
    with pytest.raises(ValueError):
        ri.attach(dict(protocol,arms={"E":"","F":""}))
    with pytest.raises(ValueError):
        ri.attach(dict(protocol,search=["2018-01-01","2018-12-31"]))
    assert ri.attach(protocol) is None and protocol["archive_policy"]["mode"]=="unavailable"
    assert ri.attach(dict(source={})) is None
