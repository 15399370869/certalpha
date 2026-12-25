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
