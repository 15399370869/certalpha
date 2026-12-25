"""Local tests only. No network, credentials, registered trials or publication."""
from datetime import datetime,timezone
import json
import numpy as np
import pandas as pd
import pytest

from certalpha import research_preparation as prep, paper_formulas as papers
from certalpha.signal_neighbors import compare,history_candidates,preview
from certalpha.autoresearch_benchmark import run,verify
from certalpha.factor_diagnostics import Period


def test_extract_indices_and_hash(tmp_path,monkeypatch):
    book=papers.paper()
    assert len(book['rows'])==101
    assert sum('expression' in r for r in book['rows'])==15
    assert book['rows'][11]['page']==9 and book['rows'][11]['fields']==['close','volume']
    assert book['rows'][1]['reason'] and 'expression' not in book['rows'][1]
    with pytest.raises(ValueError):
        papers.extract(b"wrong PDF")
    tmp=tmp_path/"index.json"
    tmp.write_text("{}","utf8")
    monkeypatch.setattr(papers,"PROFILE",tmp)
    with pytest.raises(ValueError):
        papers.paper()


@pytest.mark.parametrize("text",["delay(close,-1)","close.__class__","log(volume)","earnings/close",
                                 "close if 1 else open","ts_min(close,1.5)","sum(close,0)"])
def test_translate_rejects_approximation(text):
    with pytest.raises((ValueError,SyntaxError)):
        papers.translate(text)


def test_dates_history_and_disjoint_projections(monkeypatch,tmp_path):
    assert not prep.historical(["trend"],"2016-03-18")["families"]["trend"]
    p=prep.historical(["trend"],"2019-01-01")
    assert p["families"]["trend"]
    monkeypatch.setattr(prep,"STORE",tmp_path)
    topics=tmp_path/"topics"
    topics.mkdir()
    for i,date in enumerate([None,"2030-04-01T00:00:00Z","2024-04-01T00:00:00Z"]):
        row=dict(name="Momentum secret"+str(i),url="https://arxiv.org/abs/"+str(i))
        (topics/f"{i}.json").write_text(json.dumps(dict(rows=[row],collected=date)),"utf8")
    a=dict(runId="visible",kind="prescreen",status="failed",finishedAt="2024-01-01 23:29:59",
           factor=dict(data_source="csmar",family="momentum",expression="rank(close)"),metrics={"secret":1000})
    hist=[a,dict(a,runId="future",finishedAt="2030-04-01 00:00:00"),dict(a,runId="blocked",kind="confirm"),
          dict(a,runId="unknown",finishedAt=None),dict(a,runId="sealed",evaluation_only=True)]
    s=prep.desk(hist,["trend"],datetime(2025,1,1,tzinfo=timezone.utc))["cards"]["trend"]
    assert s["recent"]==[dict(id="visible",state="failed")]
    assert [v["name"] for v in s["literature"]]==["Momentum secret2"]
    assert list(history_candidates(hist))==[("visible","rank(close)")]
    assert "secret" not in json.dumps(p) and "metrics" not in json.dumps(s)
    with pytest.raises(ValueError):
        preview(hist,48)


def test_same_inverse_unstable_and_insufficient():
    s=pd.DataFrame(np.tile(np.arange(31),(22,1)),index=pd.bdate_range("2019-01-01",periods=22))
    flip=s.copy()
    flip.iloc[::2]*=-1
    r=compare(s,dict(up=(s*s).iloc[::-1,::-1],down=-s,mixed=flip))
    assert {x["id"]:x["flag"] for x in r["nearest"]}==dict(up="same",down="inverse",mixed="mixed")
    assert compare(s,dict(flat=s*0,small=s.iloc[:,:29],short=s.iloc[:19]))["status"]=="insufficient"


class Fake:
    def __init__(self):
        self.requests=[]

    def chat(self,system,user):
        p=json.loads(user)
        self.requests.append(p)
        edit=p["allowed_edits"][0]
        observation,direction=p["bindings"][edit]
        return json.dumps(dict(edit=edit,hypothesis="Test delayed information diffusion",
                               evidence_id=observation,direction=direction))


def test_prepared_run_proposal_and_replay(tmp_path):
    rng=np.random.default_rng(711)
    ix=pd.bdate_range("2018-09-01",periods=590)
    def frame(x):
        return pd.DataFrame(x,index=ix,columns=list(map(str,range(30))))
    c=frame(20*(1+rng.normal(0,.012,(len(ix),30))).cumprod(axis=0))
    d=dict(close=c,open=c*.999,volume=frame(rng.uniform(5,100,c.shape)),universe_member=frame(1),
           is_tradable=frame(1),flag_limit_up=frame(0),flag_limit_down=frame(0))
    dev=Period(d,ix[80],ix[329])
    packet=prep.historical(["reversal"],dev.start)
    m=Fake()
    run(tmp_path,dev,lambda:Period(d,ix[330],ix[-1]),binding=dict(preparation=packet),budget=1,model=m)
    assert len(m.requests)==1
    lit=m.requests[0]["prior_literature"]
    assert lit["digest"]==packet["sha256"] and lit["references"]
    assert not {"history","metrics","audit","recent"}.intersection(lit)
    rows=[json.loads(x) for x in (tmp_path/"events.jsonl").read_bytes().splitlines()]
    prop=[x["payload"] for x in rows if x["kind"]=="PROPOSAL"][-1]
    assert prop["references"]["sent"] and prop["neighbors"]["comparable"]==1
    assert prop["neighbors"]["end"]==str(ix[329].date())
    assert verify(tmp_path)["attempts"]==1
    with pytest.raises(ValueError,match="unverified"):
        run(tmp_path/"other",dev,None,binding=dict(preparation=dict(packet,sha256="bad")),budget=1)


def test_group_label_does_not_override_signal_definition(tmp_path,monkeypatch):
    monkeypatch.setattr(prep,"STORE",tmp_path)
    rows=[dict(id=k,url="https://example.org",name=n,group=g) for k,n,g in [
        ("JKP:ret_60_12","Long-term reversal","reversal"),
        ("JKP:ocfq_saleq_std","Cash flow volatility","volatility"),
        ("JKP:ret_1_0","Short-term reversal","reversal"),
        ("JKP:rvol_21d","Return volatility","volatility")]]
    (tmp_path/"catalog.json").write_text(json.dumps(dict(rows=rows,collected="2024-01-01T00:00:00Z")),"utf8")
    cards=prep.desk([],["reversal","low_vol"],datetime(2025,1,1,tzinfo=timezone.utc))["cards"]
    assert [r["id"] for r in cards["reversal"]["sources"]]==["JKP:ret_1_0"]
    assert [r["id"] for r in cards["low_vol"]["sources"]]==["JKP:rvol_21d"]
