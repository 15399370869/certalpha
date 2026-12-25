"""Offline counterexamples for exposure screening and causal timing reconstruction."""
from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from certalpha import autoresearch_web as web
from certalpha.autoresearch_benchmark import run, verify
from certalpha.economic_hypotheses import hypothesis_for
from certalpha.factor_diagnostics import Period
from certalpha.factor_repair import MechanismFormula, execute
from certalpha.research_v215 import components, measure
from certalpha.research_v216 import (STYLES, alternative, decide, exposure_path, profile,
                                     style_panel, summarize)
from certalpha.research_v29 import replay


@pytest.fixture(scope="module")
def sample():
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


def test_rank_replica_and_sparse_exposure(sample):
    dev,_ = sample
    style = style_panel(dev)
    score = style["volume_dryup"]**3
    path = profile(dev,score)
    assert summarize(dev.schedule,path)["reason"]=="style_replica"
    # A negative clone has completely different winners, yet no independent variation.
    negative = profile(dev,-score)
    assert summarize(dev.schedule,negative)["reason"]=="style_replica"
    shifted = score.copy()
    shifted.iloc[:90,:] = np.nan
    assert summarize(dev.schedule,profile(dev,shifted))["reason"]=="exposure_coverage"
    with pytest.raises(ValueError,match="dates"):
        summarize(dev.schedule,{})
    with pytest.raises(ValueError,match="misaligned"):
        exposure_path(score,style,dev.labels[5].iloc[::-1])


def test_residual_has_sign_and_no_label_in_fitting(sample):
    dev,_=sample
    rng=np.random.default_rng(40)
    score=dev.base.copy()
    score.iloc[:,:]=rng.normal(size=score.shape)
    styles=style_panel(dev)
    positive=exposure_path(score,styles,score)
    negative=exposure_path(score,styles,-score)
    assert summarize(dev.schedule,positive)["status"]=="keep"
    assert summarize(dev.schedule,negative)["reason"]=="nonpositive_residual"
    missing=exposure_path(score,styles,score*np.nan)
    assert summarize(dev.schedule,missing)["status"]=="insufficient"
    for date,row in positive.items():
        assert row["rho"]==missing[date]["rho"] and row["r2"]==missing[date]["r2"]
    bad=deepcopy(positive)
    bad[dev.schedule[0]]["ic"]=float("nan")
    with pytest.raises(ValueError,match="daily"):
        summarize(dev.schedule,bad)
    for n,row in enumerate(positive.values()):
        row.update(r2=.93,ic=.2 if n%2==0 else -.199)
    assert summarize(dev.schedule,positive)["reason"]=="residual_uncertain"


def test_time_variant_controls_and_future_invariance(sample):
    dev,_=sample
    base=MechanismFormula("trend",mechanism="interaction:breakout:relative_volume:low")
    for suffix in ("prior","shock"):
        child=replace(base,mechanism=base.mechanism+":"+suffix)
        ctrls=components(child)
        assert ctrls["static"]==base
        assert set(ctrls)=={"driver","context","additive","static"}
        assert "delay(volume/ts_mean(volume,20),5)" in child.expression()
        altered=dev.panel.copy()
        altered.loc[dev.ix[100]:,:]=999.
        def calc(panel):
            return execute(child,panel,dev.eligible,dev.data).loc[:dev.ix[99]]
        pd.testing.assert_frame_equal(calc(dev.panel),calc(altered))
        proof=measure(dev,child,profile=profile)
        out=decide(dict(status="keep",reason="development_thresholds_met"),child,dev.schedule,proof)
        assert len(out["novelty"]["checks"])==8
        assert set(out["novelty"]["exposure"]["correlations"])==set(STYLES)
        del proof["paths"]["static"]
        with pytest.raises(ValueError,match="controls"):
            decide(dict(status="keep"),child,dev.schedule,proof)
    for suffix in (":shock:prior",":forward",":level"):
        with pytest.raises(ValueError):
            hypothesis_for(base.mechanism+suffix)


def test_only_refuted_evidence_triggers_alternative():
    assert alternative(dict(status="insufficient",reason="novelty_inconclusive")) is None
    assert alternative(dict(status="keep",reason="development_thresholds_met")) is None
    assert alternative(dict(status="discard",reason="net_gain_below_minimum"))==("shock","net")
    assert alternative(dict(status="discard",reason="ic_guard_failed"))==("prior","ic")
    checks=[dict(ref="context",mean_bp=-5,status="discard"),dict(ref="driver",mean_bp=0,status="discard")]
    assert alternative(dict(status="discard",reason="component_not_beaten",novelty=dict(checks=checks)))==("prior","context")


def test_reconstruction_requires_branch_local_counterexample_and_replays(sample,tmp_path,monkeypatch):
    dev,audit=sample
    monkeypatch.setattr(web,"RUNS",tmp_path)
    cfg=dict(mode="reconstruct_v216",families=["reversal"],seeds=[223,227],budget=10,provider=None)
    assert "--reconstruct-v216" in web.plan(cfg)
    with pytest.raises(ValueError):
        web.plan(dict(cfg,provider="forbidden"))
    d=tmp_path/"autoresearch_v2_v216"
    with pytest.raises(ValueError):
        run(d,dev,lambda:audit,binding={},reconstruct=True,falsify=True,budget=10)
    s=run(d,dev,lambda:audit,binding={"universe":"synthetic"},reconstruct=True,budget=10)
    v=verify(d)["productivity"]["diversity"]["novelty"]
    assert v["revisions"]["reversal-17-E/6"]["source"]=="reversal-17-E/5"
    detail=web.detail(d.name)
    row=next(x for x in detail["rows"] if x["id"]=="reversal-17-E/6")
    assert row["parent"]!="reversal-17-E/5" and row["counterexample"]["source"]=="reversal-17-E/5"
    events=[json.loads(l) for l in (d/"events.jsonl").read_bytes().splitlines()]
    bad=deepcopy(events)
    a=next(e["payload"] for e in bad if "counterexample" in e["payload"])
    a["counterexample"]["source"]="reversal-17-E/10"
    with pytest.raises(ValueError,match="menu or reserve"):
        replay(bad,s["protocol"])
    result=next(e["payload"] for e in events if "novelty_evidence" in e["payload"])
    result["novelty_evidence"]["exposure"][dev.schedule[0]]["ic"]=2.
    with pytest.raises(ValueError,match="daily"):
        replay(events,s["protocol"])


def test_frozen_review_does_not_change_parents_or_access_audit(sample,tmp_path):
    from certalpha import exposure_review as review
    from certalpha.search_evidence_journal import digest
    from certalpha.research_v215 import single_targets,_score
    from dataclasses import asdict
    dev,hist=sample
    cid="volume-223-E/3"
    f=MechanismFormula("volume",mechanism="volume_dryup")
    summary=dict(tail="one",protocol=dict(contract_version="v2.15",source=dict(
        code={"certalpha/research_v216.py":"bound"}),search=[str(dev.start.date()),str(dev.end.date())]))
    ids={cid:"volume_dryup"}
    proof=dict(tail="one",verified=True,productivity=dict(diversity=dict(mechanism_candidates=ids)))
    directory=tmp_path/"run"
    directory.mkdir()
    events=[dict(kind="PROPOSAL",payload=dict(candidate_id=cid,formula=asdict(f))),
            dict(kind="RESULT",payload=dict(candidate_id=cid,decision=dict(status="keep"),ast_hash=f.identity,
                 novelty_evidence=dict(single=single_targets(_score(dev,f))))),
            dict(kind="FREEZE",payload=dict(selected=cid))]
    journal=directory/"events.jsonl"
    journal.write_text("\n".join(map(json.dumps,events))+"\nUNREADABLE AUDIT",encoding="utf8")
    before=journal.read_bytes()
    out=review.build(directory,summary,proof,dev)
    assert out["rows"][cid]["reason"]=="style_replica"
    assert journal.read_bytes()==before
    with pytest.raises(ValueError):
        review.build(directory,summary,proof,hist)
    path=review.path_for(directory)
    path.parent.mkdir()
    path.write_text(json.dumps(dict(data=out,digest=digest(out))))
    assert review.read(directory,"one",ids)==out
    assert "error" in review.read(directory,"other",ids)
    assert "error" in review.read(directory,"one",{})
    out["rows"][cid]["status"]="keep"
    path.write_text(json.dumps(dict(data=out,digest="altered")))
    assert "error" in review.read(directory,"one",ids)
