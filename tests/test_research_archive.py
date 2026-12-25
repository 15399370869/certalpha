import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from certalpha import history_signals as hs
from certalpha.signal_neighbors import compare, coverage
from certalpha.paper_formulas import paper
from certalpha.paper_runtime import calculate, normalize, neutral
from certalpha.research_inputs import adjusted_vwap
from certalpha.failure_diagnosis import diagnosis,development_notes
from certalpha.factor_repair import Formula


def test_extended_index_is_only_for_research():
    valid=lambda extended:[r for r in paper(extended=extended)["rows"] if r.get("expression")]
    assert len(valid(True))==68 and len(valid(False))==15
    assert [x for x in valid(True) if not x.get("engine")]==valid(False)
    assert paper(extended=True)["rows"][47]["reason"].startswith("行业")


@pytest.mark.parametrize("bad",["delay(close,-1)","delay(close,0.2)","rank(close.__class__)",
   "IndNeutralize(close,IndClass.subindustry)","volume/adv20","delay(close,volume)","exec(close)"])
def test_refuse_unsupported(bad):
    with pytest.raises((SyntaxError,ValueError)):
        normalize(bad)


def test_windows_missing_groups_and_adjustment():
    close=pd.DataFrame([[1.,3.,2.],[2.,np.nan,1.],[4.,2.,0.]])
    panel=pd.concat({"close":close},axis=1)
    eligible=close.notna()|True
    expression,_=normalize("((close > delay(close, 1.8)) ? 1 : -1)")
    result=calculate(expression,panel,eligible)
    assert result.iloc[0].isna().all() and result[1].isna().all()
    assert result[0].iloc[1:].tolist()==[1,1] and result[2].iloc[1:].tolist()==[-1,-1]
    dates=calculate("decay_linear(close, 2)",panel,eligible)
    assert dates.iloc[2,0]==pytest.approx(10/3) and np.isnan(dates.iloc[2,1])
    groups=pd.DataFrame([["A","A",None],["A",None,"B"],["A","B","B"]])
    centered=neutral(close,groups,eligible)
    assert centered.iloc[0,:2].tolist()==[-1,1] and centered.iloc[1].isna().all()
    assert centered.iloc[2,1:].tolist()==[1,-1] and np.isnan(centered.iloc[0,2])
    s=pd.Series
    v=adjusted_vwap(s([200,200,200]),s([20,0,10]),s([30]*3),s([10]*3),s([29]*3),s([31]*3))
    assert v[0]==30 and v[1:].isna().all()


def test_rank_intersection_ties_constant_too_thin_and_inverse(monkeypatch):
    rng=np.random.default_rng(801)
    def frame():
        a=pd.DataFrame(rng.integers(-3,4,(72,64)).astype(float))
        return a.mask(rng.random(a.shape)<.22)
    x,y=frame(),frame()
    x.iloc[0]=1.
    y.iloc[1,12:]=np.nan
    q,r=map(hs.encode_ranks,(x,y))
    fast=hs.correlations(q,r)
    slow=compare(x,{"ref":y})["nearest"][0]
    assert slow["days"]==len(fast)
    assert slow["mean"]==pytest.approx(fast.mean())
    assert slow["absolute"]==pytest.approx(np.abs(fast).mean())
    np.testing.assert_allclose(hs.correlations(q,hs.encode_ranks(-x)),-1)
    assert coverage(x)["signal_days"]==71
    monkeypatch.setattr(hs,"_fast",lambda:None)
    np.testing.assert_allclose(hs.correlations(q,r),fast,atol=1e-13)


def test_build_preserves_modifiers_and_checks_archive(monkeypatch,tmp_path):
    x=pd.DataFrame(np.arange(3600).reshape(90,40)+1.,index=pd.date_range("2019-01-01",periods=90),
                   columns=[str(i) for i in range(40)])
    panel=pd.concat({"close":x,"volume":x**2},axis=1)
    monkeypatch.setattr(hs,"panel_data",lambda:(panel,x.notna(),"v1"))
    formula=Formula("trend",condition="quiet",curve="clip")
    entry=dict(code=formula.code(),source="study",study="s",id="s/one")
    monkeypatch.setattr(hs,"candidates",lambda *args:({"one":entry},{"inputs":{"study":1}}))
    hs.build([],cache=tmp_path)
    index,_=hs.read_index(tmp_path)
    signal=hs.execute(formula,panel,x.notna(),{})
    result=hs.comparison(signal,index,"v1",tmp_path)
    assert result["nearest"][0]["flag"]=="same"
    with pytest.raises(ValueError):
        hs.comparison(signal,index,"wrong-panel",tmp_path)
    p=tmp_path/(index["sha256"]+".bin")
    p.write_bytes(bytes(p.stat().st_size))
    with pytest.raises(ValueError):
        hs.comparison(signal,index,"v1",tmp_path)
    p=tmp_path/"index.json"
    obj=json.loads(p.read_bytes())
    obj["as_of"]="2099-01-01T00:00:00Z"
    p.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        hs.read_index(tmp_path)


def test_chain_and_freeze_boundary(tmp_path):
    protocol=dict(schema="certalpha.autoresearch/v2",pool_admitted=False,independent_validation=False)
    previous="0"*64
    lines=[]
    for i,(kind,data) in enumerate([("RUN",protocol),("PROPOSAL",dict(candidate_id="dev",code={})),
                                    ("FREEZE",{}),("PROPOSAL",dict(candidate_id="sealed",code={})),("END",dict(summary_digest=hs.digest(dict(protocol=protocol))))]):
        e=dict(kind=kind,payload=data,previous=previous,sequence=i,at_utc="2020-01-01T00:00:00Z")
        previous=e["sha256"]=hs.digest(e)
        lines.append(json.dumps(e))
    (tmp_path/"summary.json").write_text(json.dumps(dict(protocol=protocol,tail=previous)))
    log=tmp_path/"events.jsonl"
    log.write_text("\n".join(lines))
    now=datetime.now(timezone.utc)
    assert hs.journal_cards(tmp_path,now)==([("dev",{})],previous)
    log.write_text("\n".join(lines).replace("sealed","other"))
    with pytest.raises(ValueError):
        hs.journal_cards(tmp_path,now)


def test_diagnosis_requires_measured_evidence():
    row=dict(status="rejected",reason="预筛拒绝: |RankIC|=0.009 < 0.02; ICIR=-0.12 < 0.3")
    assert diagnosis(row)["kind"]=="RankIC 与 ICIR 未达标"
    assert diagnosis(dict(row,evaluated=False))["kind"]=="未评价"
    assert diagnosis(dict(row,reason="表达式编译失败: 字段未挂载"))["kind"]=="字段缺失"
    assert diagnosis(dict(row,error_class="BACKTEST_DATA_GAP"))["kind"]=="数据缺口"
    assert diagnosis(dict(row,reason="ICIR 说法不明确"))["kind"]=="证据不足"
    fail=dict(status="reject")
    t=dict(valid_cycles=40,gross=.01,net=-.02,mean_fee=.03,one_way_turnover=.88)
    assert len(development_notes(fail,dict(trading=t)))==2
    for patch in (dict(mean_fee=.01),dict(net=float("nan")),dict(gross=-.01),dict(mean_fee=True)):
        assert len(development_notes(fail,dict(trading=dict(t,**patch))))==1
    assert not development_notes(dict(status="keep"),dict(trading=t))
