"""Regression cases for statement, sample, observation and memory identity."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from certalpha.intent_probe import inspect_factor


@pytest.mark.parametrize("goal,good,bad", [
    ("20日收盘价累计收益率动量，高分优先", "rank(close/delay(close,20)-1)",
     ["rank(ts_delta(close,20))", "rank(delay(close/delay(close,20)-1,20))",
      "rank(open/delay(open,20)-1)", "rank(close/delay(close,10)-1)"]),
    ("过去20日按日收益率的标准差计算低波动，越低分越高", "rank(-ts_std(close/delay(close,1)-1,20))",
     ["rank(-ts_max(abs(close/delay(close,1)-1),20))"]),
])
def test_definition(goal,good,bad):
    def check(expr):
        return inspect_factor(dict(research_intent=goal,expression=expr))
    assert check(good)["allowed"]
    for expr in bad:
        assert not check(expr)["allowed"], expr
    assert check(good)["reference"]["contract"]["first_valid_offset"] == 20


@pytest.mark.parametrize("goal,good,field", [
    ("20日开盘价累计收益率动量，高分优先", "rank(open/delay(open,20)-1)", "open"),
    ("二十个交易日按日收益率的标准差计算低波动", "rank(-ts_std(close/delay(close,1)-1,20))", "close"),
    ("20日按日收益率的标准差计算低波动，越低分越高", "rank(-ts_std(close/delay(close,1)-1,20))", "close"),
    ("过去 20 日按开盘价的累计收益率计算动量", "rank(open/delay(open,20)-1)", "open"),
])
def test_price_and_window_are_bound(goal,good,field):
    def check(expression):
        return inspect_factor(dict(research_intent=goal,expression=expression))
    result=check(good)
    assert result["allowed"] and result["expected_windows"]==[20]
    assert result["reference"]["contract"]["price_field"]==field
    assert not check(good.replace("20","10"))["allowed"]
    assert not check(good.replace(field,"open" if field=="close" else "close"))["allowed"]


def test_conflicting_price_request_is_unverified():
    result=inspect_factor(dict(research_intent="20日开盘价与收盘价累计收益率动量",
                               expression="rank(close/delay(close,20)-1)"))
    assert not result["allowed"] and result["direction"]=="unverified"


def test_identical_common_sample(tmp_path):
    from certalpha.paired_evidence import save_panel, compare
    rng=np.random.default_rng(53)
    ix=pd.bdate_range("2020-03-02",periods=21)
    p=pd.DataFrame(rng.normal(size=(21,30)),index=ix)
    c=p.copy()
    c.iloc[8]=np.nan
    c.iloc[5,0]=np.nan
    y=pd.DataFrame(rng.normal(size=(21,30)),index=ix)
    y.iloc[8]=-p.iloc[8]
    rows=[]
    for name,x in [("parent",p),("child",c)]:
        d=tmp_path/name
        d.mkdir()
        rows.append(dict(run_id=name,panel=save_panel(d,x,y,None)))
    result=compare(tmp_path,*rows)
    assert result["dates"]==20 and result["cells"]==599
    assert result["rankic"][0]==result["rankic"][1]
    assert result["icir"][0]==result["icir"][1]
    rows[1]["panel"]["sha256"]="0"*64
    with pytest.raises(ValueError):
        compare(tmp_path,*rows)


@pytest.mark.parametrize("prev,now", [([],["B"]),(["A"],["B"]),(["A"],[])])
def test_turn_binding(prev,now):
    from scripts.workspace_server import bind_main_evidence
    def refs(ids):return [{"taskId":k} for k in ids]
    tools=SimpleNamespace()
    previous=[dict(role="assistant",observationRefs=refs(prev))]
    current=dict(role="user",observationRefs=refs(now))
    bind_main_evidence(tools,{},previous,current)
    assert tools.observation_refs==refs(now)
    assert set(tools.available_observations)==set(prev+now)
    bind_main_evidence(tools,{"pit_as_of":"2020-01-01"},previous,current)
    assert not tools.observation_refs and not tools.available_observations


@pytest.mark.parametrize("label", ["",None,"2020-06-05","2020-02-31"])
def test_label_maturity(label):
    from certalpha.kb_indexer import _feedback_eligible
    ctx=dict(phase="exploration",metric_end="2020-05-01",label_available=label,
             exploration_cutoff="2020-06-01",holdout_touched=False,feedback_allowed=True)
    assert not _feedback_eligible(ctx,[])


@pytest.mark.parametrize("case",["valid","demo","unevaluated","evaluation_only","source","pool","scope","missing"])
def test_same_eligibility_for_feedback_index_and_retrieval(tmp_path,case):
    from copy import deepcopy
    import json
    from test_branch_feedback import experiment
    from certalpha.branch_feedback import evidence
    from certalpha.branch_memory import scope_key, select_cases
    from certalpha.kb_indexer import build_profile, render_profile_text
    row=experiment("probe_"+case,20)
    snap=deepcopy(row)
    snap["data"]["source"]="CSMAR data_csmar/TRD_Dalyr(hs300, PIT)"
    if case=="demo": snap["demo"]=True
    if case=="unevaluated": row["evaluated"]=False
    if case=="evaluation_only": row["evaluation_only"]=True
    if case=="source": snap["data"]["source"]="static"
    if case=="pool": snap["data"]["universe"]="zz1000"
    if case=="scope": snap["research_memory"]["holdout_touched"]=True
    if case=="missing":
        for item in (row,snap): item.pop("evaluated")
    folder=tmp_path/row["runId"]
    folder.mkdir()
    (folder/"report_snapshot.json").write_text(json.dumps(snap))
    history=tmp_path/"history.jsonl"
    history.write_text(json.dumps(row))
    profile=build_profile(history_path=str(history))
    ok=case=="valid"
    assert bool(evidence(row,snap))==ok
    assert bool(profile["experiment_observations"])==ok
    assert (row["runId"] in render_profile_text(profile))==ok
    key=scope_key("csmar","hs300")
    assert bool(select_cases(profile,key,"2020-06-01"))==ok
    if ok:
        assert not select_cases(dict(profile,schema_version=2),key,"2020-06-01")
        profile["experiment_observations"][0]["context"]["data_source"]="static"
        assert not select_cases(profile,key,"2020-06-01")
        assert row["runId"] not in render_profile_text(profile)


def test_scoped_repair_memory(tmp_path):
    from certalpha.repair_memory import assess, remember
    seen=set()
    bad=assess({"ok":False,"reason":"窗口不符"},"rank(close)",seen)
    assert bad["failure_type"]=="window"
    assert assess({"ok":False},"rank( close )",seen)["stop"]=="duplicate"
    fixed=dict(accepted=True,expression="rank(delay(close,2))",
               attempts=[dict(expression="rank(close)",**bad),{"ok":True}])
    intent={"research_intent":"2日"}
    remember(tmp_path,"static",intent,fixed)
    assert remember(tmp_path,"static",intent)[0]["issue"]=="window"
    assert remember(tmp_path,"csmar",intent)==[]
    assert remember(tmp_path,"static",{})==[]


def test_duplicate_stops_real_worker(monkeypatch,tmp_path):
    from certalpha import _paths
    from certalpha.costeer_development import develop
    from unittest.mock import Mock
    monkeypatch.setattr(_paths,"RUNS_DIR",tmp_path)
    client=Mock()
    client.chat.return_value='{"expression":"rank( ts_delta(close,20) )"}'
    result=develop(client,"20日累计收益率动量","rank(ts_delta(close,20))","static")
    assert client.chat.call_count==1 and not result["accepted"]
    assert result["stop_reason"]=="duplicate"


def test_campaign_budget_across_hypotheses(tmp_path):
    from certalpha import dual_track as dt
    registry=str(tmp_path/"reg.jsonl")
    def submit(i,window,limit):
        hyp=str(i)
        dt.register_hypothesis({"title":"test","hypothesis":"test","exploration_budget":limit,
            "viewed_windows":["synthetic"]},track="exploratory",hyp_id=hyp,registry_path=registry)
        return dt.consume_exploration_trial(hyp,"test"+hyp,registry_path=registry,
            factor={"expression":f"rank(delay(close,{window}))"})["campaign"]
    assert submit(1,20,dict(max_trials=1,family_max_trials=2))["remaining"]==1
    result=submit(2,10,dict(max_trials=1))
    assert result["remaining"]==0 and result["unique_formulas"]==2
    with pytest.raises(dt.GateBlocked,match="family_budget_exhausted"):
        submit(3,5,dict(max_trials=1))
    assert dt.validate_registry(registry)["ok"]


@pytest.mark.parametrize("source,pool",[("csmar","zz1000"),("static","hs300_snapshot")])
def test_exhausted_family_blocks_both_paths_and_old_aliases(tmp_path,monkeypatch,source,pool):
    from certalpha import _paths, dual_track as dt, research_campaign as rc
    from certalpha.research_chat import _Tools
    from scripts import workspace_server as ws
    from unittest.mock import Mock
    registry = tmp_path/"hyp_registry.jsonl"
    monkeypatch.setattr(_paths,"RUNS_DIR",tmp_path)
    monkeypatch.setattr(ws,"WORKDIR",tmp_path/"workspace")
    monkeypatch.setattr(ws,"HISTORY_FILE",tmp_path/"workspace/history.jsonl")
    monkeypatch.setattr(dt,"resolve_registry",lambda *a,**kw:registry)
    thread = Mock()
    monkeypatch.setattr(ws.threading,"Thread",thread)
    runner = ws.ResearchRunner()
    runner.mode="python_script"
    f=dict(name="test",hypothesis="test",data_source=source,expression="rank(delay(close,20))")
    first=runner.start("prescreen",dict(f,exploration_budget=dict(max_trials=1,family_max_trials=1)))
    assert first["factor"]["universe"]==pool
    assert thread.call_count==1
    before=registry.read_bytes()
    f.update(universe=pool,expression="rank(delay(close,10))")
    with pytest.raises(dt.GateBlocked,match="family_budget_exhausted"):
        runner.start("prescreen",f)
    assert thread.call_count==1
    worker=Mock()
    monkeypatch.setattr("subprocess.run",worker)
    tools=_Tools.__new__(_Tools)
    tools.demo_fallback=False
    tools.sources=[]
    receipt=tools.mine_factor(**f)
    assert "family_budget_exhausted" in receipt.message and receipt.execution_status=="not_executed"
    worker.assert_not_called()
    assert registry.read_bytes()==before
    old=dict(first["exploration_trial"]["campaign"])
    old["family_hash"]=rc.content_hash([source,"",rc.formula_keys(f["expression"])[1]])
    with pytest.raises(dt.GateBlocked,match="family_budget_exhausted"):
        rc.reserve([dict(kind="exploration_trial",campaign=old)],{},f,dt.GateBlocked)


def test_chat_receipt_preserves_evidence_and_debits_once(tmp_path,monkeypatch):
    import json
    from unittest.mock import Mock
    from certalpha import _paths, dual_track as dt
    from certalpha.research_chat import _Tools
    from scripts import workspace_server as ws
    from test_branch_feedback import experiment
    monkeypatch.setattr(_paths,"RUNS_DIR",tmp_path)
    root=tmp_path/"workspace"
    history=root/"history.jsonl"
    monkeypatch.setattr(ws,"WORKDIR",root)
    monkeypatch.setattr(ws,"HISTORY_FILE",history)
    monkeypatch.setattr("certalpha.experiment_protocol.save_state",lambda *args,**kw: None)
    sample=experiment("original",20)
    result=dict(status="rejected",execution_state="succeeded",evaluated=True,
                statistical_report={"ic":{"p_one_sided":.03}},research_memory=sample["research_memory"],
                data=sample["data"],fingerprints=sample["fingerprints"],
                metrics={"rankic":.03,"sharpe":99})
    def run_worker(cmd, **kwargs):
        ref = json.loads(kwargs["env"]["CERTALPHA_EXPERIMENT_REF"])
        result["fingerprints"]["code"] = ref["code_sha256"]
        result["evaluation_protocol"] = {"runtime": {"code_hash": ref["code_sha256"],
                                                      "data_hash": result["fingerprints"]["data"]}}
        return SimpleNamespace(returncode=0, stderr="", stdout="##WS_RESULT## "+json.dumps(result))
    worker = Mock(side_effect=run_worker)
    monkeypatch.setattr("subprocess.run",worker)
    tools=_Tools.__new__(_Tools)
    tools.sources=[]
    tools.demo_fallback=False
    tools.observation_refs=[{"taskId":"B"}]
    receipt=tools.mine_factor(name="test",hypothesis="test",expression="rank(delay(close,20))",
                              data_source="csmar",universe="hs300")
    worker.assert_called_once()
    assert receipt.execution_status=="completed"
    trial,=[e for e in dt._load_events(tmp_path/"hyp_registry.jsonl") if e["kind"]=="exploration_trial"]
    assert trial["run_id"]==receipt.run_id
    snap=json.loads((root/receipt.run_id/"report_snapshot.json").read_bytes())
    entry=json.loads(history.read_bytes())
    assert snap["experiment_snapshot"] == entry["experiment_snapshot"]
    assert snap["experiment_snapshot"]["code_sha256"] == snap["fingerprints"]["code"]
    assert snap["factor"]["observationRefs"]==tools.observation_refs
    assert snap["campaign"]["reservations"]==1 and snap["intent_probe"]["allowed"]
    assert entry["metrics"]["sharpe"] is None
    assert snap["statistical_report"]==result["statistical_report"]
    assert snap["research_memory"]==result["research_memory"]
    runner=ws.ResearchRunner()
    rec=dict(runId="ui",kind="prescreen",status="rejected",evaluated=True,
        factor=snap["factor"],result=result,executionMode="test",stdout="",stderr="",exitCode=0,
        startedAt="2020-06-01",finishedAt="2020-06-02",intent_probe=snap["intent_probe"],
        exploration_trial=trial)
    ui=root/"ui"
    ui.mkdir()
    runner._snapshot_report(rec,ui)
    runner._append_history(rec)
    ui_snap=json.loads((ui/"report_snapshot.json").read_bytes())
    ui_row=json.loads(history.read_text("utf8").splitlines()[-1])
    for key in ("research_memory","statistical_report","intent_probe","campaign","exploration_trial"):
        assert entry[key]==snap[key] and ui_row[key]==ui_snap[key]
        if key!="campaign":
            assert ui_snap[key]==snap[key]
    assert ui_snap["campaign"]["family_hash"]==snap["campaign"]["family_hash"]


def test_pool_guidance_is_advisory():
    from certalpha.research_campaign import paired_navigation
    x=pd.DataFrame(np.tile(np.arange(6),(60,1)))
    ctx=dict(phase="exploration",metric_end="2020-05-01",label_available="2020-05-03",
             exploration_cutoff="2020-06-01",holdout_touched=False,feedback_allowed=True)
    r=paired_navigation(x,-x,dict(ci95=[-.02,-.01]),"pool",ctx)
    assert r["mean_abs_rank_corr"]==1 and not r["automatic_promotion"] and "暂停" in r["action"]
    with pytest.raises(ValueError):
        paired_navigation(x,-x,{},"pool",dict(ctx,holdout_touched=True))


def test_review_is_read_only_and_does_not_trust_tool_requests():
    import json
    from unittest.mock import Mock
    from certalpha.independent_review import review
    model=Mock(task={"task_id":"test"},current_model="offline")
    factory=Mock(return_value=model)
    settings={"api_key":"fixture"}
    factor={"expression":"rank(close)","private":"do not send","hypothesis":"test"}
    model.chat.return_value=json.dumps({"findings":[dict(evidence="formula",risk="risk",test="test")]})
    assert review(factor,settings,make_client=factory)["authority"]=="advisory_only"
    assert "do not send" not in model.chat.call_args.args[1]
    model.chat.return_value='{"action":"costeer_factor"}'
    with pytest.raises(ValueError):
        review(factor,settings,make_client=factory)
    model.reset_mock()
    with pytest.raises(ValueError):
        review(dict(factor,expression="rank("),settings,make_client=factory)
    model.chat.assert_not_called()


def test_real_turn_sends_only_current_evidence(monkeypatch):
    import threading
    from unittest.mock import Mock
    from scripts import workspace_server as ws
    client=Mock(current_model="offline")
    monkeypatch.setattr(ws,"task_client",lambda *a,**k:client)
    manager=Mock(lock=threading.RLock())
    manager._prepare_context.return_value=[]
    sent=[]
    tools=SimpleNamespace()
    def send(*a,**kw):
        sent.append(tools.observation_refs)
        return "done"
    cs=SimpleNamespace(tools=tools, send=send)
    messages=[dict(role="assistant",text="old",observationRefs=[dict(taskId="A")]),
              dict(role="user",text="new",observationRefs=[dict(taskId="B")])]
    sess=dict(id="example",messages=messages,chat_session=cs,events=[])
    ws.ChatManager._run_turn(manager,sess,"new",{})
    assert sent==[[dict(taskId="B")]]
    assert sess["status"]=="done"
    assert manager._prepare_context.call_args.args[1]==messages[:-1]
