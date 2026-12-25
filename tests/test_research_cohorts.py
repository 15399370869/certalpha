"""No archives or licensed market data required for cross-stock research tests."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from certalpha import autoresearch_web
from certalpha.factor_diagnostics import Period,H,simulate
from certalpha.mechanism_stress import Tape
from certalpha.research_cohorts import DEVELOPMENT,VALIDATION,SEARCH,LATER
from certalpha.research_cohorts import events
from certalpha.research_cohorts.comparison import compare, route_metrics
from certalpha.research_cohorts.web import view
from certalpha.research_cohorts.diagnosis import (structure_difference,diagnose,paired_costs,
    execute_path,compare_stress,Execution,composition)
from certalpha.research_cohorts.engine import run,verify,verify_development,config,screened
from certalpha.research_cohorts.hypotheses import (Idea,signal,supported,canonical,rank_fingerprint,
    EVENTS,event_leg)
from certalpha.research_cohorts.memory import FailureMemory,export
from certalpha.research_cohorts.policy import Planner,reward,evidence,shortlist
from certalpha.research_cohorts.trial import Development,match_rate


def test_actual_publication_clock_and_no_same_day_access():
    dates=pd.to_datetime(["2019-05-09","2019-05-10","2019-05-13","2019-05-14"])
    codes=pd.Index(["A","B"])
    g=pd.DataFrame(dict(StockCode=["A","A","B","B"],PubliDate=["2019-05-10"]*4,
        AccPeriod=["2019-06-30"]*4,ForecFinReportType=["大增","大增","转亏","扭亏"]))
    x=events.pulses(events.guidance(g),dates,codes)
    assert x.A.iloc[:2].isna().all() and x.A.iloc[2]==1 and x.B.isna().all()
    df=pd.DataFrame(dict(Stkcd=["A","B","A","B"],Accper=["2019-03-31","2019-03-31","2019-03-31","2019-06-30"],
        Actudt=["2019-05-11",None,"2019-05-13","2019-05-12"]))
    f=events.pulses(events.filings(df),dates,codes)
    assert f.A.iloc[2]==1 and f.A.count()==1 and f.B.isna().all()
    g["PubliDate"]="2020-01-01"
    assert events.pulses(events.guidance(g),dates,codes).isna().all().all()


def test_forecasts_are_paired_by_institution_and_year_and_not_reissued():
    def report(key,firm,pub,eps,end="2019-12-31",written=None):
        return dict(ReportID=key,Stkcd="A",InstitutionID=firm,DeclareDate=pub,Feps=eps,
                    Fenddt=end,Rptdt=written or pub)
    rows=[report("a","L","2019-01-09",1.),report("b","M","2019-02-01",3.),
          report("c","L","2019-03-02",4.,"2020-12-31"),report("a","L","2019-03-04",2.),
          report("d","L","2019-04-01",2.,written="2019-04-03"),
          report("e","L","2019-04-07",3.),report("f","L","2019-04-07",9.),
          report("g","L","2019-04-18",4.),report("h","M","2019-12-17",5.)]
    frame=pd.DataFrame(rows)
    rec=events.revisions(frame)
    assert len(rec)==1 and rec.value.iloc[0]==pytest.approx(1/3)
    dates=pd.bdate_range("2019-04-01","2019-04-08")
    x=events.pulses(rec,dates,pd.Index(["A"]),forecast=True)
    assert x.A.first_valid_index()==pd.Timestamp("2019-04-04")
    pd.testing.assert_frame_equal(rec,events.revisions(frame.iloc[:5]))
    assert events.revisions(frame.assign(Fenddt=None)).empty
    assert events.revisions(frame.assign(Rptdt=None)).empty


def test_industry_vintages_strictly_prior_and_unresolved_change():
    f=pd.DataFrame(dict(IndustryClassificationName=["中证行业分类2016年版"]*4,Symbol=["A"]*4,
        ImplementDate=["2018-11-01","2019-01-07","2019-01-09","2019-01-09"],
        IndustryCode=["01020304","02030303","03020202","01030303"]))
    dates=pd.bdate_range("2019-01-07",periods=5)
    s=events.sector_history(f,dates,pd.Index(["A","B"]),2016)
    assert s.A.iloc[:3].tolist()==[1.,2.,2.]
    assert s.A.iloc[3:].isna().all() and s.B.isna().all()


def sample(bucket=1,dates=SEARCH):
    rng=np.random.default_rng(300+bucket)
    start,end=dates
    ix=pd.bdate_range(pd.Timestamp(start)-pd.Timedelta(days=120),end)
    names=[f"{17*(i+1)+bucket:06}" for i in range(50)]
    def df(x):
        return pd.DataFrame(x,index=ix,columns=names)
    shape=(len(ix),len(names))
    c=df(30*(1+rng.normal(0,.015,shape)).cumprod(0))
    volume=df(rng.uniform(1,1000,shape))
    z=Period(dict(open=c*.997,close=c,volume=volume,is_tradable=df(1),universe_member=df(1),
        flag_limit_up=df(0),flag_limit_down=df(0),amount=c*volume,rpt_cnt_3m=df(4.)),start,end)
    news={key:df(rng.choice([-1.,np.nan,1.],shape,p=[.01,.98,.01])) for key in EVENTS}
    return SimpleNamespace(period=z,bucket=bucket,sector=df(rng.integers(1,7,shape)),news=news,
        cap=df(rng.uniform(1e6,1e8,shape)),coverage=lambda:dict(bucket=bucket,start=start,end=end,
        eligible=123,observations={}))


def test_fast_simulation_preserves_cash_exits_ties_and_missing_names():
    m=sample()
    z=m.period
    score=z.base.copy()
    score.iloc[0]=.5
    score.iloc[H]=np.nan
    picks=score.iloc[2*H].nlargest(20).index
    z.test["flag_limit_down"]=z.test["flag_limit_down"].copy()
    z.test["flag_limit_down"].loc[z.ix[3*H],picks[0]]=1
    z.test["flag_limit_up"]=z.test["flag_limit_up"].copy()
    z.test["flag_limit_up"].iloc[1,:]=1
    path=execute_path(z,Tape.from_panel(z.test),score)
    net,targets,info=simulate((score+z.base)/2,z.test,z.labels[H])
    pd.testing.assert_series_equal(net,path.curves["net"],atol=1e-13,rtol=0)
    assert info["blocked_entries"]==path.blocked==20
    assert path.bad_exits==1 and path.thin==1
    assert targets[z.schedule[0]]==list(score.columns[path.stocks[0]])
    assert match_rate(path.stocks,path.stocks)==1
    assert match_rate(path.stocks,path.stocks[:]*0-1) is None


def test_matched_cost_crossing_and_incomplete_exit_are_distinct():
    dates=pd.RangeIndex(90)
    def path(gross,fee):
        fee=pd.Series(fee,index=gross.index)
        return Execution(dict(schedule=dates,net=gross-fee),np.zeros((90,20)),gross,fee,0,0,0)
    baseline=path(pd.Series(.01,index=dates),.001)
    child=path(pd.Series(.0106,index=dates),.0012)
    record=paired_costs(baseline,child)
    assert record["cost_crossing"] and record["net_bp"]==pytest.approx(4)
    assert record["extra_fees_bp"]==pytest.approx(2)
    sparse=path(pd.Series(.02,index=dates[:61]),.001)
    assert paired_costs(baseline,sparse)["cost_crossing"] is None
    def stress(gain,locked=0):
        return {(e,b):dict(net=pd.Series(gain[(e,b)],index=dates),fees=pd.Series(.001,index=dates),
                        blocked=0,stale=1,locked=locked) for e,b in gain}
    returns={(1,0):.0007,(1,10):.0003,(2,10):-.0002}
    a=stress(dict.fromkeys(returns,0.))
    assert compare_stress(a,stress(returns))["cost_crossing"]
    assert compare_stress(a,stress(returns,1))["status"]=="insufficient"
    assert compare_stress(a,stress(returns,1))["cost_crossing"] is None


def test_structure_requires_both_mix_and_gap_abatement():
    def item(shares,raw,adj):
        return dict(bucket=1,mix=dict(sector=dict(shares=shares,coverage=.95)),
            within=dict(sector={str(i):[raw,adj] for i in range(80)}),
            gate=dict(status="discard",reason="ic_guard_failed",child_ic=.01),
            costs=dict(cost_crossing=False,unstable=True),scheduled=80,stress={},
            style=dict(reason="nonpositive_residual"))
    a=item({"1":.6,"2":.4},.03,.015)
    b=item({"1":.35,"2":.65},.01,.012)
    b["bucket"]=2
    assert structure_difference(a,b,80)["sector"]["signal"]
    assert {"structure","style","unstable"}<=set(diagnose([a,b])[1]["flags"])
    assert not structure_difference(a,item(a["mix"]["sector"]["shares"],.01,.012),80)["sector"]["signal"]
    b["mix"]["sector"]["coverage"]=.1
    assert structure_difference(a,b,80)["sector"]["signal"] is None
    with pytest.raises(ValueError):
        composition(pd.DataFrame([[1,2]]),pd.DataFrame([[1,2]]),dict(size=pd.DataFrame([[1]])))


def test_event_signal_uses_only_available_revisions_and_observable_support():
    m=sample()
    for channel in (*EVENTS,"peer","independent","steady","depth"):
        idea=Idea("volume_stability",20,channel)
        score,controls,count=signal(m,idea)
        assert set(controls)>={"driver"}
        assert all(score.notna().equals(x.notna()) for x in controls.values())
        assert supported(count)
        if channel in EVENTS:
            prior=score.loc[:"2019-06"]
            m.news[channel].loc["2019-07":]=np.nan
            pd.testing.assert_frame_equal(signal(m,idea)[0].loc[:"2019-06"],prior)
    m.news["revision"].loc[:]=np.nan
    m.news["revision"].loc["2019-12-30"]=1
    assert event_leg(m,"revision",40).loc["2020-01"].isna().all().all()
    assert not supported(signal(m,Idea("volume_stability",20,"revision"))[2])


def test_safe_formula_equivalence_rank_grid_and_negative_control():
    def identity(expr):
        return canonical(dict(expression=expr,channel="plain"))
    assert identity("rank(close+volume)")==identity("2*(volume+close)+1")
    assert identity("close-volume")!=identity("volume-close")
    assert identity("-close")!=identity("close")
    x=pd.DataFrame([[1.,3.,np.nan],[3.,3.,1.]])
    same=rank_fingerprint({1:x})
    assert same==rank_fingerprint({1:x**3})
    for y in (-x,x.fillna(0),x.iloc[::-1],x.rename(columns={2:"A"})):
        assert same!=rank_fingerprint({1:y})


def fake_rows(values):
    return [dict(bucket=b,decision=dict(status=s,reason="x"),diagnosis=dict(flags=["style"]),
                 costs=dict(upper_bp=-10),gate=dict(reason="net_gain_below_minimum"),
                 controls={},style=dict(reason="residual_positive")) for b,s in zip(DEVELOPMENT,values)]


def test_causal_credit_and_supported_memory_only():
    passed="keep";failed="discard";thin="insufficient"
    a=fake_rows([passed,failed,thin])
    b=fake_rows([failed,passed,passed])
    assert reward(a,True)==0 and reward(a,False)==1
    assert reward(b,True)==1 and reward(b,False)==0
    assert reward(fake_rows([passed]*3),True)==2
    a[-1]["bucket"]=15
    with pytest.raises(ValueError):
        reward(a,True)
    trial=dict(candidate_id="z",idea=Idea("lottery",5).describe(),rank_hash="fp",rows=fake_rows([failed,failed,thin]))
    archive=export("a","run1",[trial])
    mem=FailureMemory("a",[archive])
    assert mem.check(trial["idea"]["identity"])["match"]=="equivalent_formula"
    assert mem.check("else","fp")["match"]=="same_development_ranks"
    assert mem.check("else","other") is None
    for states in ([failed,thin,thin],[thin]*3):
        assert not export("a","run",[dict(trial,rows=fake_rows(states))])["items"]
    safe=export("a","run2",[dict(trial,rows=b)])
    assert FailureMemory("a",[archive,safe]).check(trial["idea"]["identity"]) is None
    with pytest.raises(ValueError,match="contract"):
        FailureMemory("other",[archive])
    with pytest.raises(ValueError,match="non-development"):
        export("a","run",[dict(trial,rows=a)])


def test_rebuild_changes_channel_and_driver_and_does_not_reuse_reward():
    p=Planner("v2.21",263,["trend"],FailureMemory("scope"))
    first=p.next(lambda x:x.describe()["identity"])
    trial=dict(first,rows=fake_rows(["discard"]*3),consensus="discard")
    p.observe(trial)
    rebuilt=p.next(lambda x:x.describe()["identity"])
    assert rebuilt["trigger"]==evidence(trial)
    assert rebuilt["idea"]["spec"]["driver"]!=first["idea"]["spec"]["driver"]
    assert rebuilt["idea"]["spec"]["channel"]=="independent"
    attempted=dict(rebuilt,rows=fake_rows(["keep"]*3),consensus="keep")
    p.observe(attempted)
    assert screened(attempted)["recovered"]
    assert p.credits["rebuild"]==2
    assert shortlist([attempted,dict(attempted,candidate_id="later")])==[attempted["candidate_id"]]
    assert evidence(dict(trial,rows=fake_rows(["insufficient"]*3))) is None


def test_previous_study_blocks_before_scoring_and_can_redirect_equivalent_rank():
    def fp(item):
        return "rank-of-"+item.driver
    first=Planner("v2.21",263,["trend"],FailureMemory("test")).next(fp)
    trial=dict(first,rows=fake_rows(["discard"]*3))
    archive=export("test","verified",[trial])
    called=[]
    def other(item):
        called.append(item)
        return trial["rank_hash"] if len(called)==1 else "other"
    planner=Planner("v2.22",263,["trend"],FailureMemory("test",[archive]))
    rerouted=planner.next(other)
    assert [q["match"] for q in rerouted["rejected"]][:2]==["equivalent_formula","same_development_ranks"]
    assert all(f.describe()["identity"]!=first["idea"]["identity"] for f in called)
    assert rerouted["rank_hash"]!=first["rank_hash"]
    assert not planner.counts


def test_three_group_reward_can_change_next_allocation():
    def pick(version):
        p=Planner(version,263,["trend"],FailureMemory("test"))
        fp=lambda f:f.describe()["identity"]
        t=p.next(fp)
        p.observe(dict(t,rows=fake_rows(["keep","discard","discard"])))
        t=p.next(fp)
        p.observe(dict(t,rows=fake_rows(["discard","keep","keep"])))
        return p.next(fp)
    assert pick("v2.20")["route"]=="explore"
    assert pick("v2.21")["route"]=="rebuild"


def test_web_only_registered_offline_cohorts():
    good=dict(mode="cohort",version="v2.23",budget=10,seeds=[263,269],development_only=True)
    args=autoresearch_web.plan(good)
    assert args[0]=="study" and "--auto-memory" in args and "--development-only" in args
    paired=autoresearch_web.plan(dict(good,version="compare",budget=20,development_only=False))
    assert paired==["study","--versions","v2.19","v2.20","v2.21","v2.22","v2.23",
                    "--seeds","263","269","--budget","20","--auto-memory"]
    for change in (dict(provider="forbidden"),dict(budget=True),dict(version="v2.15"),dict(seeds=[263,263]),dict(development_only="yes")):
        with pytest.raises(ValueError):
            autoresearch_web.plan(dict(good,**change))
    with pytest.raises(ValueError):
        config(["v2.23"],[263,269],30)
    with pytest.raises(ValueError):
        Development([SimpleNamespace(bucket=15)],["volume"])


def test_cohort_studies_do_not_contaminate_legacy_expression_archive(tmp_path,monkeypatch):
    from certalpha import history_signals
    (tmp_path/"autoresearch_v2_cohort_demo").mkdir()
    monkeypatch.setattr(history_signals,"journal_cards",lambda *args:pytest.fail("read cohort evidence"))
    items,stats=history_signals.candidates([],tmp_path,None)
    assert not items and stats["skipped"]=={"cohort":1} and stats["journals"]==0


def test_failed_evidence_is_not_exposed_as_an_empty_discovery_list(tmp_path):
    import json
    journal=tmp_path/"development.jsonl"
    cfg=config(["v2.20","v2.21"],[263,269],5)
    record=json.dumps(dict(kind="RUN",payload={"settings":cfg}))
    journal.write_text(record+'\n{"kind": "RESULT"}\n{"kind": "RESULT"',encoding="utf8")
    info=view(tmp_path,active=True)
    assert info["total"]==80 and info["progress"]==1
    assert not info["verified"] and "summary" not in info and "trials" not in info
    (tmp_path/"interrupted.json").write_text("{}",encoding="utf8")
    assert view(tmp_path)["state"]=="failed"
    (tmp_path/"cancel.request").touch()
    assert view(tmp_path)["state"]=="cancelled"
    assert view(tmp_path,active=True)["state"]=="stopping"


def test_workbench_submit_and_cancel_use_only_the_registered_runner(tmp_path,monkeypatch):
    from certalpha import mining_workbench
    from pathlib import Path
    calls=[]
    def capture(command,**kwargs):
        calls.append(command)
        return SimpleNamespace(pid=23456,poll=lambda:None,returncode=None)
    (tmp_path/"workspace").mkdir()
    monkeypatch.setattr(autoresearch_web,"RUNS",tmp_path)
    monkeypatch.setattr(autoresearch_web,"_jobs",{})
    monkeypatch.setattr(autoresearch_web.subprocess,"Popen",capture)
    monkeypatch.setattr(mining_workbench,"active",lambda:False)
    monkeypatch.setattr(autoresearch_web,"provider",lambda:None)
    posted=dict(mode="cohort",version="compare",seeds=[263,269],budget=20,development_only=True)
    job=autoresearch_web.start(posted)["id"]
    assert job.startswith("autoresearch_v2_cohort_") and len(calls)==1
    assert Path(calls[0][1]).name=="run_cohort_research.py" and calls[0][2:-2]==autoresearch_web.plan(posted)
    assert calls[0][-2:]==["--out",str(tmp_path/job)]
    assert "--model" not in calls[0] and "--development-only" in calls[0]
    folder=tmp_path/job
    folder.mkdir()
    registered=autoresearch_web.catalog()
    assert registered["cohorts"]==[job] and registered["active"]==job and job not in registered["ids"]
    assert not autoresearch_web.detail(job)["verified"]
    with pytest.raises(ValueError,match="已有研究"):
        autoresearch_web.start(posted)
    assert autoresearch_web.cancel(job)=={"id":job} and (folder/"cancel.request").exists()
    assert autoresearch_web.detail(job)["state"]=="stopping"


def test_censored_event_audit_compares_missingness_and_identity(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from audit_cohort_event_clock import exact_prefix
    expected=pd.DataFrame({"A":[0.,1.,np.nan]})
    assert exact_prefix(expected.copy(),expected,"forecast")==3
    with pytest.raises(ValueError,match="future"):
        exact_prefix(expected.fillna(0.),expected,"forecast")
    with pytest.raises(ValueError,match="grid"):
        exact_prefix(expected.rename(columns={"A":"B"}),expected,"forecast")


@pytest.mark.parametrize("dev_only",[True,False])
def test_freeze_precedes_opening_and_tampering_is_detected(tmp_path,dev_only,monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from diagnose_cohort_validation import source_trials
    from run_cohort_research import histories
    from verify_cohort_research import reprice_development
    from certalpha.research_cohorts.trial import Market
    d=tmp_path/"study"
    opened=[]
    # Manufacture a known winner to force the independent code path.
    s=config(["v2.19"],[19],1,["volume"],development_only=dev_only)
    planned=Planner("v2.19",19,["volume"],FailureMemory("s")).next(lambda i:i.describe()["identity"])
    f=Idea(**planned["idea"]["spec"])
    def load(b,dates):
        if b in VALIDATION or dates==LATER:
            assert (d/"freeze.json").exists() and (d/"memory.json").exists()
            assert (d/"validation_open.json").exists()
        opened.append((b,dates))
        m=sample(b,dates)
        score=signal(m,f)[0]
        m.period.labels[H]=.15*(score-.5)
        return m
    out=run(d,s,dict(inputs={},scorer={}),load)
    assert out["slots"]==1 and out["arms"]["v2.19-19"]["selected"]
    assert opened[:3]==[(b,SEARCH) for b in DEVELOPMENT]
    assert opened[3:]==([] if dev_only else [(15,SEARCH),(16,SEARCH),(1,LATER)])
    protocol,by_arm,proof,_=verify(d)
    assert proof==out
    if dev_only:
        with pytest.raises(ValueError,match="refusing"):
            source_trials(by_arm,proof)
    else:
        assert len(source_trials(by_arm,proof))==1
    rows=by_arm["v2.19-19"]
    markets=[Market(load(b,SEARCH)) for b in DEVELOPMENT]
    fingerprint=Development(markets,["volume"]).fingerprint
    assert reprice_development(markets,["volume"],by_arm,fingerprint)["development_rows"]==3
    with pytest.raises(ValueError,match="replay mismatch"):
        reprice_development(markets,["volume"],by_arm,lambda _:"changed")
    initial=rows[0]["rows"][0]["costs"]["blocked"]
    rows[0]["rows"][0]["costs"]["blocked"]=initial+1
    with pytest.raises(ValueError,match="replay mismatch"):
        reprice_development(markets,["volume"],by_arm,fingerprint)
    rows[0]["rows"][0]["costs"]["blocked"]=initial
    screen=view(d)
    assert screen["verified"] and "v2.19" in screen["comparison"]["versions"]
    detail=screen["trials"]["v2.19-19"][0]
    assert set(detail["checks"])==(set() if dev_only else {"15","16","later"})
    if dev_only:
        assert screen["comparison"]["versions"]["v2.19"]["counts"] is None
    else:
        assert "flags" in detail["checks"]["15"] and not detail["checks"]["15"]["structure"]
    if not dev_only:
        (d/"validation.jsonl").write_text("corrupt\n","utf8")
        assert verify_development(d)[2]["selected"]
        # A failed independent validation cannot leak into reuse of development evidence.
        assert histories(tmp_path/"next",protocol["binding"],[d],False)==[verify_development(d)[3]]
        with pytest.raises(ValueError):
            verify(d)
    (d/"memory.json").write_text("{}","utf8")
    with pytest.raises(ValueError):
        verify_development(d)


def test_paired_productivity_requires_each_seed_and_preserves_closed_validation():
    settings=dict(versions=["v2.19","v2.23"],seeds=[1,2],development_only=False)
    by_arm,arms,checks={},{},{"15":{},"16":{}}
    for version in settings["versions"]:
        for seed in settings["seeds"]:
            arm=f"{version}-{seed}"
            trial=dict(idea=Idea("lottery",5).describe(),family="reversal",candidate_id=arm+"-1",
                       route="explore",rejected=[])
            by_arm[arm]=[trial]
            ids=[trial["candidate_id"]]
            hits=ids if version=="v2.23" or seed==1 else []
            arms[arm]=dict(selected=ids,passed=hits,all_checks=[])
            for label in checks:
                checks[label][ids[0]]=dict(stress=dict(status="keep" if label=="15" else "insufficient"))
    output=compare(dict(settings=settings,arms=arms),by_arm,checks)
    diff=output["comparisons"][0]
    assert [r["delta"] for r in diff["pairs"]]==[0,1] and diff["improved"] is False
    new=output["versions"]["v2.23"]
    assert new["counts"]==[1,1] and new["mechanisms"]==["lottery/plain"]
    assert new["joint"]==new["pressure"]==[]
    arms["v2.19-1"]["passed"]=[]
    assert compare(dict(settings=settings,arms=arms),by_arm,checks)["comparisons"][0]["improved"]
    closed={k:dict(v,passed=None,all_checks=None) for k,v in arms.items()}
    off=compare(dict(settings=dict(settings,development_only=True),arms=closed),by_arm,{})
    assert off["comparisons"][0]["improved"] is None
    assert off["versions"]["v2.23"]["mechanisms"] is None
    by_arm["v2.23-2"][0]["family"]="trend"
    with pytest.raises(ValueError,match="budgets"):
        compare(dict(settings=settings,arms=arms),by_arm,checks)


def test_deferred_controls_do_not_inflate_event_counts():
    def pending(locked):
        return dict(status="insufficient",scenarios=[dict(extra_bp=10,locked=locked,low_bp=-1)])
    def group(*flags):
        return dict(gate=dict(status="keep"),event_support=dict(exposures=200,names=30,dates=30),
                    decision=dict(status="insufficient",reason="support_or_control"),
                    controls={k:pending(x) for k,x in enumerate(flags)})
    event=dict(idea=Idea("lottery",20,"revision").describe(),route="event",consensus="insufficient",
               trigger=None,rows=[group(1,1,1),group(1,0),group(0,0)])
    metrics=route_metrics([event])["revision"]
    assert metrics["deferred"]==dict(both=1,uncertain=1,unresolved_exit=1)
    assert metrics["groups"]==metrics["supported"]==metrics["ordinary"]==3
    assert metrics["slots"]==1 and metrics["passed"]==metrics["consensus"]==0
