"""Offline synthetic-panel regression. Requires no provider, archive or live account."""
from dataclasses import asdict
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import pandas as pd
import pytest

from certalpha.autonomous_research import Search, Task, judge
from certalpha.autoresearch_benchmark import run, verify
from certalpha.factor_diagnostics import Period, simulate
from certalpha.factor_repair import Formula, execute
from certalpha.hypothesis_engine import propose


def panel(seed=711):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-09-01", periods=590)
    def frame(values):
        return pd.DataFrame(values, index=dates, columns=[str(i) for i in range(30)])
    r = rng.normal(0, .012, (len(dates), 30))
    c = frame(20 * (1 + r).cumprod(axis=0))
    return dict(close=c, open=c * .999, volume=frame(rng.uniform(5, 100, r.shape)),
                universe_member=frame(1), is_tradable=frame(1),
                flag_limit_up=frame(0), flag_limit_down=frame(0))


@pytest.fixture(scope="module")
def periods():
    data = panel()
    ix = data["close"].index
    return Period(data, ix[80], ix[329]), Period(data, ix[330], ix[-1])


def test_clipping_and_calendar_safety(periods):
    dev, audit = periods
    assert dev.end < audit.start
    for h, y in dev.labels.items():
        assert y.iloc[-h:].isna().all().all()
        pd.testing.assert_series_equal(y.iloc[0], dev.test["close"].iloc[h] /
                                       dev.test["open"].iloc[1] - 1, check_names=False)
    data = panel()
    data["close"].loc[audit.start:] *= 20
    other = Period(data, dev.start, dev.end)
    formula = Formula("reversal", condition="quiet")
    assert other.evaluate(formula)["diagnostics"] == dev.evaluate(formula)["diagnostics"]
    with pytest.raises(ValueError):
        Period(data, dev.start, "2024-09-01")
    data["open"] = data["open"].iloc[::-1]
    with pytest.raises(ValueError):
        Period(data, dev.start, dev.end)


def test_real_compilation_single_edit_and_coverage(periods):
    dev, _ = periods
    root = Formula("reversal")
    assert all(sum(asdict(child)[k] != v for k, v in asdict(root).items()) == 1
               for edit, child in root.children())
    for invalid in (-2, 2.0, True, "5)", 100):
        with pytest.raises(ValueError):
            Formula("trend", invalid)
    with pytest.raises(ValueError):
        Formula("reversal", condition="delay(close,-1)")
    actual = execute(root, dev.panel, dev.eligible, dev.data)
    c = dev.data["close"]
    expected = (c.shift(5) / c).where(dev.eligible).rank(axis=1, pct=True)
    pd.testing.assert_frame_equal(actual, expected)
    assert dev.evaluate(root)["diagnostics"]["neutral_ic"] is None
    assert not actual.equals(execute(Formula("reversal", smooth=3), dev.panel, dev.eligible, dev.data))
    assert not actual.equals(execute(Formula("reversal", curve="tails"), dev.panel, dev.eligible, dev.data))


def test_exposure_controls_when_pit_columns_available(periods):
    dev, _ = periods
    data = panel()
    data["industry"] = data["close"].copy()
    data["industry"].iloc[:, :] = np.arange(30) % 4
    data["log_market_cap"] = np.log(data["volume"])
    p = Period(data, dev.start, dev.end)
    assert p.neutral
    result = p.evaluate(Formula("trend", condition="neutral"))
    assert result["diagnostics"]["neutral_ic"]["days"] == len(p.ix) - 5


def test_blocked_entry_cash_invalid_exit_and_fees():
    data = {k: v.iloc[:11].copy() for k, v in panel().items()}
    scores = data["close"]*0
    data["flag_limit_up"].iloc[1, 0] = 1
    data["flag_limit_down"].iloc[10, 0] = 1
    net, _, d = simulate(scores, data, scores + .01)
    assert len(net) == 1 and d["blocked_entries"] == d["missing_exits"] == 1
    assert net.iloc[0] == pytest.approx(19/20*(.01-.0003-1.01*.0013))
    assert d["one_way_turnover"] == .95


def test_same_parent_changed_diagnosis_changes_edit(periods):
    dev, _ = periods
    parent = Formula("reversal")
    d = dev.evaluate(parent)["diagnostics"]
    def choose(delta):
        report = dict(d, last_test=dict(ic_up_net_down=True, composite_parent_ic_delta=delta,
                                        parent_ic_delta=.005, parent_net_delta=-.001))
        return propose("E", parent, dict(parent.children()), [], report, random.Random(17))[0]
    assert choose(-.01) == "condition=orthogonal"
    assert choose(.01) == "curve=clip"


def test_decision_checks_composite_and_alignment(periods):
    dev, _ = periods
    r = dev.evaluate(Formula("reversal"))
    root = dict(r, ic=r["ic"]*0+.02, composite_ic=r["ic"]*0+.01)
    child = dict(root, net=r["net"]+.001)
    assert judge(root, root, child)["status"] == "keep"
    assert judge(root, root, dict(child, composite_ic=-root["composite_ic"]))["status"] == "discard"
    assert judge(root, root, dict(child, net=child["net"].iloc[:39]))["status"] == "insufficient"


def make_reply(p, why="Test delayed information diffusion"):
    edit = p["allowed_edits"][0]
    source, direction = p["bindings"][edit]
    return dict(edit=edit, hypothesis=why, evidence_id=source, direction=direction)


class Model:
    def __init__(self):
        self.prompts = []

    def chat(self, system, request):
        p = json.loads(request)
        self.prompts.append(p)
        return json.dumps(make_reply(p))


def test_six_arm_isolation_freeze_and_tamper(tmp_path, periods):
    dev, audit = periods
    m = Model()
    path = tmp_path / "events.jsonl"
    def load():
        assert json.loads(path.read_text("utf8").splitlines()[-1])["kind"] == "FREEZE"
        assert len(m.prompts) == 16
        return audit
    s = run(tmp_path, dev, load, families=["reversal", "trend"], benchmark=True,
            budget=2, binding={}, model=m)
    assert verify(tmp_path)["attempts"] == 24
    assert all(v["attempts"] == 4 for v in s["arms"].values())
    assert len(s["contrasts"]) == 5
    # 260 sessions, signal at index 0, 5, ..., 250. Index 255 cannot exit in sample.
    assert len(audit.ix) == 260
    assert s["contrasts"]["E-F"]["cycles"] == len(audit.schedule) == 51
    assert not m.prompts[8]["memory"] and m.prompts[9]["memory"]
    assert all(m.prompts[i]["diagnostics"] is None for i in [0, 1, 8, 9])
    assert m.prompts[3]["diagnostics"] == m.prompts[6]["diagnostics"]
    assert m.prompts[3]["diagnostics"] != m.prompts[2]["diagnostics"]
    assert "audit" not in json.dumps(m.prompts)
    with pytest.raises(FileExistsError):
        run(tmp_path, dev, load, binding={})
    path.write_text(path.read_text("utf8").replace('"kind": "FREEZE"', '"kind": "BAD"'), "utf8")
    with pytest.raises(ValueError):
        verify(tmp_path)


def test_failures_charged_no_fallback(tmp_path, periods):
    dev, audit = periods
    class Invalid:
        def chat(self, *args):
            return '{"edit":"window=-1","hypothesis":"invalid lookahead"}'
    s = run(tmp_path, dev, lambda: audit, binding={}, budget=2, model=Invalid())
    assert s["arms"]["E"]["failed"] == s["arms"]["E"]["model_requests"] == 2
    assert s["rows"][0]["formula"] == asdict(Formula("reversal"))
    assert s["rows"][0]["audit"]["status"] == "unchanged"
    assert verify(tmp_path)["verified"]


def test_repeated_or_overlapping_audit_and_failed_evaluation(periods, monkeypatch):
    dev, audit = periods
    class Log:
        def append(self, *args):
            pass
    search = Search(Task("reversal", 17), dev, 1, Log())
    with pytest.raises(ValueError):
        search.audit(audit)
    def crash(_):
        raise RuntimeError("failed evaluation")
    monkeypatch.setattr(dev, "evaluate", crash)
    search.step()
    assert search.history[0]["status"] == "failed"
    assert search.parent_id.endswith("/0")
    search.freeze()
    with pytest.raises(ValueError):
        search.step()
    with pytest.raises(ValueError):
        search.audit(dev)
    search.audit(audit)
    with pytest.raises(ValueError):
        search.audit(audit)


def test_rule_control_and_windows_exhaustion(periods):
    dev, _ = periods
    parent = Formula("reversal")
    menu = dict(parent.children())
    d = dev.evaluate(parent)["diagnostics"]
    windows = []
    for _ in range(30):
        key, _ = propose("B", parent, menu, [], d, random.Random(17))
        windows.append(menu.pop(key).window)
    assert windows[:2] == [8, 3]
    assert len(set(windows)) == 30


def test_negative_control_needs_multiple_families(tmp_path, periods):
    dev, audit = periods
    with pytest.raises(ValueError):
        run(tmp_path, dev, lambda: audit, binding={}, budget=1, benchmark=True)
    assert not (tmp_path / "events.jsonl").exists()


def test_protocol_mismatch_aborts_without_summary(tmp_path, periods):
    dev, audit = periods
    with pytest.raises(ValueError, match="audit dates"):
        run(tmp_path, dev, lambda: audit, binding={"audit": ["2020", "2021"]}, budget=1)
    assert not (tmp_path / "summary.json").exists()
    assert json.loads((tmp_path / "events.jsonl").read_text("utf8").splitlines()[-1])["kind"] == "ABORT"


def test_wrong_model_rejected(periods):
    dev, _ = periods
    root = Formula("reversal")
    model = Model()
    model.model, model.last_model = "requested", "different"
    with pytest.raises(ValueError, match="model identity"):
        propose("E", root, dict(root.children()), [], dev.evaluate(root)["diagnostics"],
                random.Random(17), model)


@pytest.fixture
def receipt_dir():
    # The sandbox temp prefix plus pytest's task name and two receipt UUIDs exceed MAX_PATH.
    with tempfile.TemporaryDirectory(prefix="ar-") as d:
        yield Path(d)


def test_v28_reserve_preserves_failed_slot_attribution(periods, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from stress_autoresearch_reserve import decide
    dev, _ = periods
    task = "trend-17-E"
    lost = {f"{task}/{n}": n%2==0 for n in range(1,6)}
    def exercise(rescue):
        log=[]
        row=decide(task,dev,lost,rescue,lambda event,r:log.append((event,r)))
        return row,[v for e,v in log if e=="PROPOSAL" and v.get("lost_slot")]
    strict,miss=exercise(False)
    full,used=exercise(True)
    assert len(strict["evaluated"])==3 and len(full["evaluated"])==len(set(full["evaluated"]))==5
    assert len(miss)==len(used)==2
    assert all(z["generator"]=="skipped" for z in miss)
    assert all(z["generator"]=="local_reserve" and z["edit"].startswith("window=") for z in used)


def test_v28_coverage_gate_per_contrast():
    from certalpha.research_comparison_view import reportable
    from certalpha.research_v28 import POLICY
    summary=dict(protocol=dict(contract_version="v2.8", generator="model", design=POLICY),
                 arms={k:dict(attempts=40) for k in "AEF"},
                 contrasts={k:dict(mean_bp=10, cycles=72) for k in ("E-F","E-A")})
    review=dict(arms={"E":dict(matched=36),"F":dict(matched=35)})
    shown=reportable(summary,review)
    assert shown["E-A"]["mean_bp"]==10
    assert shown["E-F"]==dict(status="insufficient",cycles=72,low_coverage=["F"])
    assert "mean_bp" in summary["contrasts"]["E-F"]


def test_v210_overlap_threshold_and_missing_calendar():
    from certalpha.research_v210 import Diversity, overlap
    from fractions import Fraction
    tasks=["trend-17-E","trend-29-E"]
    d=Diversity(tasks,10)
    def path(start):
        return {str(i):frozenset(range(start,start+20)) for i in range(50)}
    assert overlap(path(0),path(2),50)==Fraction(9,10)
    assert overlap(path(0),dict(list(path(0).items())[:39]),50) is None
    assert overlap(path(0),dict(list(path(0).items())[:40]),50)==1
    def add(task,index,start):
        d.observe(task,dict(edit="window=3"),dict(status="EVALUATED",candidate_id=f"{task}/{index}",
                  schedule=list(path(0)),targets=path(start),decision=dict(status="keep" if task==tasks[0] else "discard")))
    add(tasks[0],1,0)
    assert d.stats()["retained_separated"]==1
    add(tasks[1],1,2)
    assert d.stats()["retained_separated"]==0
    assert d.stats()["separated"]==0 and d.stats()["close"]==2
    add(tasks[1],2,50)
    assert d.stats()["separated"]==1 and d.stats()["nearest"][tasks[0]+"/1"]["peer"]==tasks[1]+"/1"


def test_v210_live_allocation_and_replay(periods,tmp_path,monkeypatch):
    from certalpha.autoresearch_web import plan, detail
    from certalpha import autoresearch_web as web
    from certalpha.research_v29 import replay
    from certalpha.research_v210 import validate
    args=dict(mode="diverse_v210",families=["trend"],seeds=[17,29],budget=10,provider=None)
    assert "--diverse-v210" in plan(args)
    with pytest.raises(ValueError):
        plan(dict(args,budget=8))
    with pytest.raises(ValueError):
        validate(["trend-17-E"],30)
    monkeypatch.setattr(web,"RUNS",tmp_path)
    d=tmp_path/"autoresearch_v2_v210_test"
    dev,audit=periods
    opened=[]
    def load_audit():
        last=json.loads((d/"events.jsonl").read_bytes().splitlines()[-1])
        opened.append(last["kind"])
        return audit
    s=run(d,dev,load_audit,binding={},families=["trend"],seeds=[17,29],budget=10,diverse=True)
    assert opened==["FREEZE"]
    y=verify(d)["productivity"]
    v=y["diversity"]
    assert y["assigned"]==sum(v["allocations"].values())==20
    assert all(5<=n<=15 and n%5==0 for n in v["allocations"].values())
    assert [z["after"] for z in v["blocks"]]==[10,15]
    assert v["separated"]+v["close"]+v["unknown"]==y["sufficient"]
    assert detail(d.name)["productivity"]==y
    events=list(map(json.loads,(d/"events.jsonl").read_bytes().splitlines()))
    att=[e["payload"] for e in events if e["kind"]=="ATTEMPT"]
    assert all(a["prior_separated"]<=a["branch_step"]-1 for a in att)
    att[-1]["prior_separated"]+=1
    with pytest.raises(ValueError,match="menu or reserve"):
        replay(events,s["protocol"])
    att[-1]["prior_separated"]-=1
    att[-1]["candidate_id"]="trend-29-E/55"
    with pytest.raises(ValueError,match="noncausal|allocation"):
        replay(events,s["protocol"])


def test_v210_budget_blocks_use_prior_behavior_only():
    from certalpha.research_v210 import Diversity
    tasks=["trend-17-E","volume-17-E"]
    state=Diversity(tasks,10)
    parents={t:Formula(t.split("-")[0]) for t in tasks}
    seen=set(parents.values())
    for n in range(10):
        owner=state.next_task(parents,seen,False)
        assert owner==tasks[n%2]
        start=0 if owner==tasks[0] else 100*n
        state.observe(owner,dict(edit="window=8"),dict(status="EVALUATED",candidate_id=f"{owner}/{n//2+1}",
            schedule=list(range(50)),targets={i:list(range(start,start+20)) for i in range(50)},
            decision=dict(status="discard")))
    assert state.next_task(parents,seen,False)==tasks[1]
    assert state.transfers[-1]["separated"]==5


def test_economic_registry_is_causal_and_serializable(periods):
    from certalpha.factor_repair import HYPOTHESES, MechanismFormula, restore_formula
    from certalpha.research_contract import change, Rejected
    from collections import Counter
    dev,_=periods
    assert Counter(h.family for h in HYPOTHESES.values())==dict.fromkeys(
        ("reversal","volume","trend","low_vol"),6)
    identities=set()
    cut=dev.ix[115]
    modified=dev.panel.copy()
    modified.loc[modified.index>cut,:]=1.
    for key,h in HYPOTHESES.items():
        root=Formula(h.family)
        candidate=MechanismFormula(h.family,mechanism=key)
        assert restore_formula(asdict(candidate))==candidate
        assert change(root,candidate,"mechanism="+key)["before"]=="base"
        assert "mechanism" not in asdict(root)
        with pytest.raises(Rejected):
            change(root,MechanismFormula(h.family,window=12,mechanism=key),"mechanism="+key)
        identities.add(candidate.identity)
        def signal(p):
            return execute(candidate,p,dev.eligible,dev.data).loc[:cut]
        original=signal(dev.panel)
        pd.testing.assert_frame_equal(original,signal(modified))
        assert original.iloc[-1].nunique()>1
    assert len(identities)==24
    with pytest.raises(ValueError):
        MechanismFormula("volume",mechanism="gap_fade")
    with pytest.raises(ValueError):
        MechanismFormula("trend",mechanism="unregistered")


def test_mechanism_budget_replay_and_web(periods,tmp_path,monkeypatch):
    from certalpha import autoresearch_web as web
    from certalpha.research_v29 import replay
    from certalpha.autoresearch_layers import build
    from certalpha.factor_repair import HYPOTHESES
    dev,audit=periods
    monkeypatch.setattr(web,"RUNS",tmp_path)
    d=tmp_path/"autoresearch_v2_v212_test"
    config=dict(mode="mechanisms_v212",families=["reversal"],seeds=[131,137],budget=10,provider=None)
    assert "--mechanisms-v212" in web.plan(config)
    with pytest.raises(ValueError):
        web.plan(dict(config,provider="no"))
    with pytest.raises(ValueError):
        run(d,dev,lambda:audit,binding={},mechanisms=True,quality=True,budget=10)
    def load_audit():
        assert json.loads((d/"events.jsonl").read_bytes().splitlines()[-1])["kind"]=="FREEZE"
        return audit
    s=run(d,dev,load_audit,binding={"universe":"synthetic"},mechanisms=True,budget=10,seeds=[131,137])
    proof=verify(d)
    stats=proof["productivity"]["diversity"]
    assert sum(stats["mechanism_counts"].values())==20
    assert len(set(stats["mechanism_counts"]) & HYPOTHESES.keys())==6
    assert web.detail(d.name)["productivity"]==proof["productivity"]
    assert len(build(d,s,lambda dates:dev if dates==s["protocol"]["search"] else audit)["rows"])==20
    events=[json.loads(l) for l in (d/"events.jsonl").read_bytes().splitlines()]
    attempt=next(e["payload"] for e in events if e["kind"]=="ATTEMPT" and e["payload"]["mechanism"])
    attempt["mechanism"]="tampered"
    with pytest.raises(ValueError,match="menu or reserve"):
        replay(events,s["protocol"])


def test_interactions_and_context_evidence(periods):
    from certalpha.research_v214 import Composer,contrasts
    from certalpha.factor_repair import MechanismFormula
    from certalpha.economic_hypotheses import hypothesis_for
    dev,_=periods
    task="trend-173-E"
    parent=Formula("trend")
    policy=Composer([task],10)
    diag=dev.evaluate(parent)["diagnostics"].copy()
    def groups(lo,hi):
        return dict(volatility=dict(low=dict(mean=lo,days=80),high=dict(mean=hi,days=80)))
    for side,lo,hi in [("low",.02,.01),("high",-.01,.02)]:
        diag["groups"]=groups(lo,hi)
        menu,plans,meta=policy.allocation(task,5,parent,{parent},diag,False,False)
        chosen=meta["reserve_edit"]
        assert chosen.endswith(":volatility:"+side) and len(plans)<=4
        assert plans[chosen]["evidence"]["groups.volatility.low"]["mean"]==lo
        formula=menu[chosen]
        raw=execute(formula,dev.panel,dev.eligible,dev.data)
        modified=dev.panel.copy()
        modified.loc[dev.ix[90]:,:]=999.
        pd.testing.assert_frame_equal(raw.loc[:dev.ix[89]],
            execute(formula,modified,dev.eligible,dev.data).loc[:dev.ix[89]])
    diag["groups"]=groups(.01,.01)
    assert not list(contrasts(diag))
    assert "generated_options" not in policy.allocation(task,5,parent,{parent},diag,False,False)[2]
    for k in ["interaction:volume_dryup:relative_volume:low","interaction:gap_fade:unknown:high",
              "interaction:gap_fade:volatility:high:extra"]:
        with pytest.raises(ValueError):
            hypothesis_for(k)


def test_composed_ledger_replays_prior_only(periods,tmp_path,monkeypatch):
    from certalpha import autoresearch_web as web
    from certalpha.research_v29 import replay
    from certalpha.autoresearch_layers import build
    dev,audit=periods
    monkeypatch.setattr(web,"RUNS",tmp_path)
    d=tmp_path/"autoresearch_v2_v214"
    config=dict(mode="compose_v214",families=["reversal"],seeds=[173,179],budget=10,provider=None)
    assert "--compose-v214" in web.plan(config)
    with pytest.raises(ValueError):
        web.plan(dict(config,provider="blocked"))
    with pytest.raises(ValueError):
        run(d,dev,lambda:audit,binding={},mechanisms=True,compose=True,budget=10)
    summary=run(d,dev,lambda:audit,binding={"universe":"synthetic"},compose=True,budget=10)
    stats=verify(d)["productivity"]["diversity"]
    assert 0<stats["interactions"]<=2
    assert sum(stats["mechanism_counts"].values())==10
    assert any(r.get("mechanism_name") and "×" in r["mechanism_name"] for r in web.detail(d.name)["rows"])
    assert len(build(d,summary,lambda dates:dev if dates==summary["protocol"]["search"] else audit)["rows"])==10
    events=list(map(json.loads,(d/"events.jsonl").read_bytes().splitlines()))
    a=next(e["payload"] for e in events if e["kind"]=="ATTEMPT" and "generated_options" in e["payload"])
    a["generated_options"]+=1
    with pytest.raises(ValueError,match="menu or reserve"):
        replay(events,summary["protocol"])


def test_locked_capital_and_no_trade_on_block():
    from certalpha.mechanism_stress import portfolio,Tape
    df=pd.DataFrame(1.,index=pd.bdate_range("2020-01-01",periods=11),columns=["A","B"])
    frames=dict(open=df.copy(),close=df.copy(),is_tradable=df.copy(),flag_limit_up=df*0,flag_limit_down=df*0)
    frames["flag_limit_down"].iloc[5,0]=1
    frames["close"].iloc[6,0]=.8
    frames["close"].iloc[10,1]=5.
    picks=[np.array([0]),np.array([1])]
    path=portfolio(Tape.from_panel(frames),picks)
    assert path.deferred.iloc[0]==path.locked.iloc[0]==1
    assert path.nav.iloc[-1]==pytest.approx(.8*(1-.0013)/(1+.0003))
    delayed=portfolio(Tape.from_panel(frames),picks,entry=2)
    assert delayed.nav.iloc[-1]>3
    frames["flag_limit_up"].iloc[1,0]=1
    frames["flag_limit_up"].iloc[6,1]=1
    cash=portfolio(Tape.from_panel(frames),picks)
    assert cash.nav.iloc[-1]==1 and cash.blocked.sum()==2
    with pytest.raises(ValueError):
        portfolio(Tape.from_panel(frames),picks,entry=0)


def test_quality_requires_incumbent_and_root():
    from certalpha.research_v211 import guarded,gap
    def measure(net):
        index=pd.Index(range(60))
        return dict(net=pd.Series(net,index=index),schedule=index,
                    ic=pd.Series(.01,index=index),composite_ic=pd.Series(.01,index=index))
    root,parent,incumbent=measure(.0),measure(.0002),measure(.001)
    assert gap(judge(root,root,parent))[0]=="net"
    near=measure(.0011)
    assert judge(root,parent,near)["status"]=="keep"
    result=guarded(judge,root,parent,incumbent,near)
    assert result["reason"]=="incumbent_net_gain_below_minimum"
    assert result["status"]=="discard"
    assert guarded(judge,root,parent,incumbent,measure(.002))["status"]=="keep"
    near["ic"]*= -1
    assert gap(judge(root,root,near))[0]=="ic"
    parent["ic"]*= -1
    assert gap(judge(root,root,parent)) is None
    assert gap({"status":"insufficient"}) is None


def test_quality_ledger_and_repair_budget(periods,tmp_path,monkeypatch):
    from certalpha import autoresearch_web as web
    from certalpha.research_v29 import replay
    dev,audit=periods
    monkeypatch.setattr(web,"RUNS",tmp_path)
    d=tmp_path/"autoresearch_v2_v211_test"
    config=dict(mode="quality_v211",families=["reversal"],seeds=[17,29],budget=10,provider=None)
    assert "--quality-v211" in web.plan(config)
    wide=dict(config,seeds=[101,103,107,109],families=["reversal","trend","volume","low_vol"])
    assert "109" in web.plan(wide)
    with pytest.raises(ValueError):
        web.plan(dict(wide,budget=15))
    with pytest.raises(ValueError):
        web.plan(dict(wide,mode="search"))
    with pytest.raises(ValueError):
        web.plan(dict(wide,seeds=[101,103,107,109.0]))
    with pytest.raises(ValueError):
        web.plan(dict(config,budget=12))
    with pytest.raises(ValueError):
        run(d,dev,lambda:audit,binding={},quality=True,budget=10,uniform=True)
    summary=run(d,dev,lambda:audit,binding={},quality=True,budget=10,seeds=[17,29])
    events=list(map(json.loads,(d/"events.jsonl").read_bytes().splitlines()))
    def indexed(kind):
        return {e["payload"]["candidate_id"]:e["payload"] for e in events if e["kind"]==kind}
    attempts,props,results=map(indexed,("ATTEMPT","PROPOSAL","RESULT"))
    repairs=[a for a in attempts.values() if a["repair"]]
    stats=web.detail(d.name)["productivity"]["diversity"]
    assert 0<len(repairs)==len({a["anchor"] for a in repairs})==stats["repairs"]<=8
    assert len(attempts)==20
    for a in repairs:
        cid,source=a["candidate_id"],a["anchor"]
        assert results[source]["decision"]["status"]=="discard"
        assert props[source]["parent_candidates"]==[a["incumbent"]]
        assert props[cid]["parent_candidates"]==[source]
        assert props[source]["edit"].split("=")[0]!=props[cid]["edit"].split("=")[0]
        assert "incumbent_check" in results[cid]["decision"]
    first=repairs[0]
    first["anchor"]=first["incumbent"]
    with pytest.raises(ValueError,match="menu or reserve"):
        replay(events,summary["protocol"])


@pytest.mark.parametrize("version", ["v29","v210","v211"])
def test_v29_hybrid_receipts_and_proof(periods, receipt_dir, monkeypatch, version):
    diverse=version!="v29"
    from certalpha.llm_adapter import OpenAICompatClient
    from certalpha.task_llm import client, freeze
    from certalpha.autoresearch_review import reconcile
    from certalpha.research_v29 import replay
    cfg = dict(provider="synthetic",model="test",api_key="dummy",endpoint="https://offline.invalid/v1")
    calls = []
    class Factory:
        task = freeze(cfg)
        def for_candidate(self, cid):
            return client(dict(cfg,_receipt=cid),"autoresearch_v2",task=self.task,
                          max_retries=1,audit_dir=receipt_dir/"llm_audit")

    def transport(self, payload, tid):
        data=json.loads(json.loads(payload)["messages"][1]["content"])
        assert set(data)=={"parent","options","history"} and len(data["options"])>1
        if diverse:
            assert len(data["options"]) <= 4
        calls.append(True)
        if len(calls)==1:
            raise TimeoutError()
        answer = '{"option_id":true}' if len(calls)==2 else '{"option_id":1}'
        return dict(model="test",_http_status=200,usage={"total_tokens":10},
                    choices=[dict(finish_reason="stop",message=dict(content=answer))])

    monkeypatch.setattr(OpenAICompatClient,"_call_racing",transport)
    dev,audit=periods
    budget = 10 if diverse else 5
    summary=run(receipt_dir,dev,lambda:audit,binding={},budget=budget,model=Factory(),
                efficient=not diverse, diverse=version=="v210", quality=version=="v211")
    proof=verify(receipt_dir)["productivity"]
    sent = 3 * (budget // 5)
    assert len(calls)==sent and proof["evaluated"]==proof["assigned"]==budget
    assert {k:v["evaluated"] for k,v in proof["sources"].items()}==dict(rule=budget-sent,reserve=2,model=sent-2)
    arm=reconcile(receipt_dir,summary)["arms"]["E"]
    assert (arm["sent"],arm["matched"],arm["recovered"])==(sent,sent-1,2)
    events=list(map(json.loads,(receipt_dir/"events.jsonl").read_bytes().splitlines()))
    with pytest.raises(ValueError,match="audit rows"):
        replay(events,summary["protocol"],[dict(summary["rows"][0],failed=4)])
    att=next(e["payload"] for e in events if e["kind"]=="ATTEMPT")
    old=att["reserve_edit"]
    att["reserve_edit"]="invalid"
    with pytest.raises(ValueError,match="menu or reserve"):
        replay(events,summary["protocol"])
    att["reserve_edit"]=old
    result=next(e["payload"] for e in events if e["kind"]=="RESULT" and "decision" in e["payload"])
    result["decision"]["root_net_delta"]+=.5
    result["test"]["root"]=result["decision"]["root_net_delta"]
    with pytest.raises(ValueError,match="decision replay"):
        replay(events,summary["protocol"])


def test_v29_distinct_behavior_and_full_denominator():
    from certalpha.research_v29 import metrics
    def row(key, names, status="discard"):
        return dict(origin="rule"),dict(ast_hash=key,targets={"a":names},status="EVALUATED",
                                        decision=dict(status=status))
    rows=[row("1",["A"]),row("1",["A"]),row("2",["A"]),row("3",["B"],"insufficient"),
          row("4",["C"],"keep"),({},dict(status="FAILED")),row("5",["ROOT"])]
    p=metrics(rows,[dict(ast_hash="root",targets={"a":["ROOT"]})])
    assert p["assigned"]==7 and p["unique"]==2 and p["per_100"]==pytest.approx(200/7)
    assert (p["duplicate_formula"],p["duplicate_targets"],p["insufficient"],p["failed"])==(1,2,1,1)


def test_v29_web_and_budget_limits(periods,tmp_path):
    from certalpha.autoresearch_web import plan
    body=dict(mode="efficient_v29",families=["reversal","trend","volume","low_vol"],
              seeds=[17,29],budget=20,provider=None)
    assert "--efficient-v29" in plan(body)
    with pytest.raises(ValueError):
        plan(dict(body,budget=21))
    dev,audit=periods
    with pytest.raises(ValueError):
        run(tmp_path,dev,lambda:audit,binding={},families=body["families"],seeds=[17,29],budget=21,efficient=True)
    assert not (tmp_path/"events.jsonl").exists()


def test_v28_pacing_cap_and_backoff(tmp_path):
    from certalpha.research_v28 import Governor
    now = [0.]
    def sleep(delay):
        now[0] += delay
    g = Governor(tmp_path, 3, clock=lambda: now[0], sleep=sleep)
    g.acquire("one")
    g.acquire("two")
    assert now[0] == pytest.approx(4.2)
    g.finish(429, 57)
    with pytest.raises(RuntimeError):
        g.acquire("two")
    g.acquire("three")
    assert now[0] == pytest.approx(61.2)
    with pytest.raises(RuntimeError):
        g.acquire("four")


@pytest.mark.parametrize("i", [True, 0, -1, 1.5, "1", 999])
def test_v28_option_binding(i):
    from certalpha.research_v28 import choose, plans_for, Rejected
    class Model:
        model = last_model = "test"
        def chat(self, system, user):
            return json.dumps(dict(option_id=i,hypothesis="反应不足形成价格延续"))
    parent = Formula("trend")
    menu = dict(parent.children())
    plans = plans_for("D", {}, parent, menu, ["window=12"])
    with pytest.raises(Rejected, match="invalid_option_id"):
        choose("D", parent, menu, plans, [], Model(), {})


def test_v28_paired_transport_and_replay(periods, receipt_dir, monkeypatch):
    from certalpha.llm_adapter import OpenAICompatClient
    from certalpha.task_llm import client, freeze
    from certalpha.research_v28 import Governor
    from certalpha.autoresearch_review import reconcile, verify_plans
    cfg = dict(provider="synthetic", model="test", api_key="never-share", endpoint="https://offline.invalid/v1")
    now = [0.]
    def sleep(delay):
        now[0] += delay
    g = Governor(receipt_dir,40,clock=lambda:now[0],sleep=sleep)
    class Factory:
        task = freeze(cfg)
        def for_candidate(self, cid):
            return client(dict(cfg,_receipt=cid),"autoresearch_v2",task=self.task,
                          max_retries=1,audit_dir=receipt_dir/"llm_audit",request_governor=g)
    def transport(self, payload, tid):
        system,user = json.loads(payload)["messages"]
        data = json.loads(user["content"])
        assert "audit" not in user["content"] and "rolling60" not in user["content"]
        answer = dict(hypothesis="价格反应不足可能产生趋势延续")
        if "Copy edit" in system["content"]:
            answer.update({k:v for k,v in data["options"][0].items() if k!="option_id"})
        else:
            answer["option_id"] = 1
        return dict(model="test",usage={"total_tokens":10},_http_status=200,
                    choices=[dict(finish_reason="stop",message=dict(content=json.dumps(answer)))])
    monkeypatch.setattr(OpenAICompatClient,"_call_racing",transport)
    dev,audit = periods
    s = run(receipt_dir,dev,lambda:audit,binding={},families=["trend","volume"],
            budget=5,benchmark=True,paired=True,workers=2,model=Factory())
    r = reconcile(receipt_dir,s)
    assert len(g.seen)==40 and not r["issues"] and r["diagnosis_checks"]==20
    events = list(map(json.loads,(receipt_dir/"events.jsonl").read_bytes().splitlines()))
    att = {e["payload"]["candidate_id"]:e["payload"] for e in events if e["kind"]=="ATTEMPT"}
    for n in range(1,6):
        for a,b in ("CD","EF"):
            keys = att[f"trend-17-{a}/{n}"]["ordered_edits"]
            assert keys == att[f"trend-17-{b}/{n}"]["ordered_edits"]
            if n in (2,4):
                assert keys and all(k.startswith("window=") for k in keys)
    att["trend-17-F/1"]["ordered_edits"].reverse()
    with pytest.raises(ValueError,match="paired menu"):
        verify_plans(events,s["protocol"])


def test_workspace_client_transport_and_receipt(receipt_dir, periods, monkeypatch):
    """Use the actual frozen-model adapter. Intercept transport before any network I/O."""
    from certalpha.llm_adapter import OpenAICompatClient
    from certalpha.task_llm import client

    def transport(self, payload, tid):
        request = json.loads(payload)
        p = json.loads(request["messages"][1]["content"])
        assert request["model"] == "offline-model" and p["allowed_edits"]
        assert p["diagnostics"] and all(v["evidence"] for v in p["diagnostics"].values())
        answer = json.dumps(make_reply(p, "Slower diffusion may help"))
        return dict(model=request["model"], usage={"total_tokens": 77},
                    choices=[dict(finish_reason="stop", message=dict(content=answer))])

    monkeypatch.setattr(OpenAICompatClient, "_call_racing", transport)
    dev, audit = periods
    model = client(dict(provider="synthetic", model="offline-model", api_key="synthetic-only",
                        endpoint="https://offline.invalid/v1"), "autoresearch_v2",
                   max_retries=1, audit_dir=receipt_dir / "llm_audit")
    summary = run(receipt_dir, dev, lambda: audit, binding={}, budget=1, model=model)
    assert summary["arms"]["E"]["failed"] == 0
    assert "synthetic-only" not in (receipt_dir / "events.jsonl").read_text("utf8")
    receipts = [json.loads(p.read_text("utf8")) for p in (receipt_dir / "llm_audit").rglob("*.json")]
    assert [r["provider_usage"]["total_tokens"] for r in receipts
            if r.get("returned_model_status") == "matches"] == [77]


def test_web_contract_and_local_only(monkeypatch):
    from certalpha import autoresearch_web as web
    body = dict(mode="benchmark", families=["trend","volume"], budget=5, seeds=[17,29], provider=None)
    assert "--model" not in web.plan(body)
    monkeypatch.setattr(web, "provider", lambda: {"fingerprint":"bound"})
    assert "--model" in web.plan(dict(body, provider="bound"))
    paired = dict(body, mode="paired_v28", provider="bound")
    args = web.plan(paired)
    assert args[0]=="benchmark" and "--paired-v28" in args and args[-2:]==["--workers","2"]
    with pytest.raises(ValueError):
        web.plan(dict(paired, budget=6))
    for bad in (dict(out="x"), dict(provider="changed"), dict(seeds=[17,17]),
                dict(budget=True), dict(families=["trend"]), dict(budget=31)):
        with pytest.raises(ValueError):
            web.plan(dict(body, **bad))
    for bad in ("../other", "autoresearch_v2_../tmp", "task"):
        with pytest.raises(ValueError):
            web.detail(bad)


def test_worker_lock_cancellation_and_recovery(monkeypatch, receipt_dir):
    from certalpha import autoresearch_web as web
    from types import SimpleNamespace
    monkeypatch.setattr(web, "RUNS", receipt_dir)
    monkeypatch.setattr(web, "_jobs", {})
    monkeypatch.setattr(web, "_pid_alive", lambda pid: pid == 3333)
    proc = SimpleNamespace(pid=3333, poll=lambda:None)
    monkeypatch.setattr(web.subprocess, "Popen", lambda *a, **kw:proc)
    spec = dict(mode="search", families=["trend"], budget=1, seeds=[17], provider=None)
    name = web.start(spec)["id"]
    web.folder(name).mkdir()
    web._jobs.clear()
    assert web.catalog()["active"] == name
    with pytest.raises(ValueError):
        web.start(spec)
    web.cancel(name)
    assert web.detail(name)["state"] == "stopping"
    (web.folder(name) / "report.md").write_text("complete")
    assert web.catalog()["active"] is None


def test_cancel_never_opens_audit(periods, tmp_path):
    dev, _ = periods
    (tmp_path / "cancel.request").touch()
    with pytest.raises(InterruptedError):
        run(tmp_path, dev, lambda: pytest.fail("audit opened"), binding={}, budget=1)
    events = [json.loads(l)["kind"] for l in (tmp_path / "events.jsonl").read_text("utf8").splitlines()]
    assert events == ["RUN","ABORT"]


def test_four_workers_reconcile_real_adapter_and_shuffled_feedback(periods, receipt_dir, monkeypatch):
    from certalpha import autoresearch_web as web
    from certalpha.llm_adapter import OpenAICompatClient
    from certalpha.task_llm import client, freeze
    monkeypatch.setattr(web, "RUNS", receipt_dir)
    d = receipt_dir / "autoresearch_v2_test"
    cfg = dict(provider="synthetic", model="test", api_key="never-share",
               endpoint="https://offline.invalid/v1")
    class Factory:
        task = freeze(cfg)
        def for_candidate(self, cid):
            return client(dict(cfg, _receipt=cid), "autoresearch_v2", task=self.task,
                          max_retries=1, audit_dir=d / "llm_audit")

    def transport(self, payload, tid):
        p = json.loads(json.loads(payload)["messages"][1]["content"])
        answer = json.dumps(make_reply(p, "testable cause"))
        return dict(model="test", usage={"total_tokens":10},
                    choices=[dict(finish_reason="stop", message=dict(content=answer))])
    monkeypatch.setattr(OpenAICompatClient, "_call_racing", transport)
    dev, audit = periods
    run(d, dev, lambda: audit, binding={}, families=["reversal","trend"], benchmark=True,
        model=Factory(), workers=4, budget=2)
    view = web.detail(d.name)
    assert view["usage"] == dict(sent=16, matched=16, failed=0, known=16, tokens=160)
    assert view["verified"] and view["review"]["diagnosis_checks"] == 8
    assert view["review"]["first_pairs"] == 2
    assert "never-share" not in json.dumps(view) and "offline.invalid" not in json.dumps(view)
    receipt = next(path for path in (d / "llm_audit").glob("*/*.json")
                   if "started" not in path.name and path.name != "task.json")
    forged = dict(json.loads(receipt.read_bytes()), request_id="unrelated")
    receipt.write_text(json.dumps(forged), "utf8")
    from certalpha.autoresearch_review import reconcile
    with pytest.raises(ValueError):
        reconcile(d, json.loads((d / "summary.json").read_bytes()))
    with pytest.raises(ValueError, match="未通过核验"):
        web.detail(d.name)


@pytest.mark.parametrize(("field","value","reason"), [
    ("hypothesis","缩短回看窗口到十日，抑制噪声","direction_conflict"),
    ("hypothesis","延长至30日，抑制噪声","mechanism_contains_instruction"),
    ("hypothesis","Shorten the lookback window to ten days","direction_conflict"),
    ("direction","decrease","direction_conflict"),
    ("evidence_id","made_up","evidence_mismatch"),
    ("edit","condition=quiet","unsupported_edit"),
    ("expected_return",.5,"invalid_schema"),
])
def test_preflight_stops_before_any_evaluation(periods, monkeypatch, field, value, reason):
    from types import SimpleNamespace
    dev, _ = periods
    log = []
    class Invalid:
        def chat(self, system, payload):
            p = json.loads(payload)
            assert "window=8" in p["allowed_edits"]
            response = dict(edit="window=8", evidence_id="horizon_10", direction="increase",
                            hypothesis="信号可能存在延迟扩散")
            response[field] = value
            return json.dumps(response)
    search = Search(Task("reversal",17), dev, 1,
                    SimpleNamespace(append=lambda k,v:log.append((k,v))), Invalid())
    monkeypatch.setattr(search, "feedback", lambda: {
        "horizons":{"10":dict(days=60,mean=.07)}, "standalone":dict(days=60,mean=.03)})
    monkeypatch.setattr(dev, "evaluate", lambda _:pytest.fail("preflight reached evaluator"))
    search.step()
    search.freeze()
    assert log[-2][1]["error"] == reason
    assert log[-1][1]["spent"] == log[-1][1]["model_requests"] == 1
    assert search.parent_id.endswith("/0")


def test_directed_group_change_and_missing_evidence(periods, monkeypatch):
    from certalpha.research_contract import options
    from types import SimpleNamespace
    parent = Formula("volume")
    menu = dict(parent.children())
    def choose(a,b,n=60):
        diag = {"groups":{"relative_volume":{"low":dict(mean=a, days=n),"high":dict(mean=b, days=n)}}}
        return list(options("E",diag,parent,menu))
    assert choose(.07,.01) == ["condition=quiet"]
    assert choose(.01,.07) == ["condition=active"]
    assert choose(.07,.01,19) == choose(float("nan"),.01) == choose(.03,.03) == []
    dev, _ = periods
    model = Model()
    search = Search(Task("volume",17), dev, 1, SimpleNamespace(append=lambda *args:None), model)
    monkeypatch.setattr(search, "feedback", lambda:{})
    search.step()
    assert not model.prompts and not search.calls
    assert len(search.history)==1 and search.history[0]["status"]=="failed"


def test_direction_check_distinguishes_window_from_noise():
    from certalpha.research_contract import change, check_words, Rejected
    a,b = Formula("trend"), Formula("trend",34)
    check_words("延长回看窗口至34期，减少短期噪声干扰", change(a,b,"window=34"))
    check_words("将窗口从34日缩短至5日，增加对近期行情的敏感度", change(b,a,"window=5"))
    with pytest.raises(Rejected, match="direction_conflict"):
        check_words("将窗口从5日缩短至34日", change(a,b,"window=34"))


def test_evidence_replay_detects_modified_value_and_does_not_treat_failure_as_evidence(periods,tmp_path):
    from certalpha.autoresearch_review import verify_plans
    from certalpha.research_contract import verdict
    dev, audit = periods
    result = run(tmp_path,dev,lambda:audit,binding={},budget=1)
    assert verify(tmp_path)["contracts"] == 1
    events = [json.loads(line) for line in (tmp_path/"events.jsonl").read_text("utf8").splitlines()]
    proposal = next(r["payload"] for r in events if r["kind"]=="PROPOSAL" and "contract" in r["payload"])
    claim = proposal["contract"]
    assert claim["expected"]["minimum"] == .0005 and claim["source"] == "reversal-17-E/1"
    observation = next(iter(claim["evidence"].values()))
    observation["mean"] += .05
    with pytest.raises(ValueError,match="inconsistent research contract"):
        verify_plans(events,result["protocol"])
    assert verdict({"status":"insufficient","reason":"too_few_common_observations"})["status"]=="inconclusive"
