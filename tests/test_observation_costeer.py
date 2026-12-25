import json
from unittest.mock import MagicMock

import pytest

from certalpha import observation_refs as refs
from certalpha.research_subagents import unpack, observe_stock
from scripts import workspace_server as ws


def observation(root,parent="draft_123", evidence=None):
    task=dict(stocks=["600519"],as_of="2021-06-29T16:00:00+08:00",signal_date="2021-06-29",
              horizon_sessions=5,strategies=["reversal_20"])
    child,_=unpack("stock-inquiry", {"parentRef":parent,"task":task})
    response={"subagent":child,"answer":"原始回答", "result":{"parameters":task,"evidence":evidence or {}}}
    ref=refs.archive(root,response,"原始问题",task)["observationRef"]
    return ref,{k:ref[k] for k in ("taskId","snapshotSha256")}


def test_archive_rejects_changes_and_cross_parent(tmp_path):
    ref,wire=observation(tmp_path,evidence={"data_version":"v1","panel_sha256":"a"*64})
    assert refs.resolve(tmp_path,[wire,wire],"draft_123")==[ref]
    assert refs.summaries(tmp_path,[ref])[0]["observation"]=="原始回答"
    for bad,parent in [(wire,"other"),(dict(wire,snapshotSha256="0"*64),"draft_123"),(ref,"draft_123")]:
        with pytest.raises(ValueError):
            refs.resolve(tmp_path,[bad],parent)
    path=refs.location(tmp_path,ref["taskId"])
    data=json.loads(path.read_bytes())
    data["ref"]["dataVersion"]="updated"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        refs.read(tmp_path,ref["taskId"])


def test_chat_persists_reference_and_blocks_pit(tmp_path, monkeypatch):
    monkeypatch.setattr(ws,'WORKDIR',tmp_path)
    monkeypatch.setattr(ws,'CHAT_SESSIONS_FILE',tmp_path/'chats.json')
    # Isolate unrelated offline demo and its worker from this persistence test.
    monkeypatch.setattr('certalpha.chat_experiment_evidence.handle_turn',lambda *args: True)
    m=ws.ChatManager()
    ref,wire=observation(tmp_path)
    assert ref["evidenceFingerprint"] is None and ref["dataVersion"]=="UNKNOWN"
    sid,err=m.start_turn("编辑后的结论",{},observation_refs=[wire],observation_parent="draft_123")
    assert not err
    reloaded=ws.ChatManager()
    user=reloaded.snapshot(sid)["messages"][0]
    assert user["text"]=="编辑后的结论" and user["observationRefs"]==[ref]
    assert refs.read(tmp_path,ref["taskId"])["snapshot"]["answer"]=="原始回答"
    _,err=reloaded.start_turn("x",{},as_of="2020-01-01",sid=sid,observation_refs=[wire],observation_parent=sid)
    assert err["code"]=="OBSERVATION_REF_REJECTED"
    _,err=reloaded.start_turn("x",{},observation_refs=[wire],observation_parent="draft_123")
    assert err["code"]=="OBSERVATION_REF_REJECTED"


def test_mining_agent_calls_real_upstream_and_repairs():
    from certalpha.research_chat import ChatSession
    client=MagicMock()
    client.chat.return_value=json.dumps({"expression":"rank(close)"})
    events=[]
    cs=ChatSession(client,bridge=MagicMock(),verbose=False,on_event=events.append)
    result=json.loads(cs._exec_once(dict(action="costeer_factor",hypothesis="截面价格排序",
                                          expression="rank(unknown_field)",data_source="static")))
    assert result["version"]=="0.3.0" and result["accepted"] and result["loops"]==3
    assert [r["ok"] for r in result["attempts"]]==[False,True]
    assert "unknown_field" in client.chat.call_args.args[1]
    assert any(e.get("type")=="costeer_development" for e in events)


def test_plan_freezes_observation_and_run_record_retains_it(tmp_path):
    from certalpha.chat_workflow import ChatWorkflow
    from certalpha.research_chat import _Tools
    from test_chat_workflow import plan
    ref,_=observation(tmp_path,evidence={"data_version":"batch-A"})
    wf=ChatWorkflow(tmp_path/"flows","stock-test",strategies_dir=tmp_path/"strategies")
    wf.propose(plan(),[ref])
    state=wf.snapshot()
    wf.human_action("approve",state["plan_hash"],state["version"])
    frozen=wf.snapshot()["plan"]["observationRefs"]
    assert frozen==[ref]
    run=tmp_path/"run_test"
    run.mkdir()
    # Exercise the report writer on a fixture. This does not execute a backtest.
    _Tools._record_chat_run(run,mode="prescreen",status="rejected",result={},expr="rank(close)",
        name="fixture",hypothesis="fixture",family="price_volume",started_at="2026-12-10",stdout_tail="",
        stderr_tail="",paper_context={"observationRefs":frozen})
    report=json.loads((run/"report_snapshot.json").read_bytes())
    assert report["factor"]["observationRefs"]==[ref]
    assert json.loads((tmp_path/"history.jsonl").read_bytes())["factor"]["observationRefs"]==[ref]


def test_strategy_http_archives_only_completed_inquiry(monkeypatch,tmp_path):
    monkeypatch.setattr(ws,"WORKDIR",tmp_path)
    monkeypatch.delenv("CERTALPHA_AGENT_DATA_BUNDLE",raising=False)
    h=MagicMock()
    h.path="/api/workspace/subagents/stock-inquiry"
    h._csrf_check.return_value=True
    task=dict(stocks=["600519"],as_of="2021-06-29T16:00:00+08:00",signal_date="2021-06-29",
              horizon_sessions=5,strategies=["reversal_20"])
    h._body.return_value={"parentRef":"draft_a","task":task,"question":"查看策略条件"}
    ws.Handler.do_POST(h)
    response,status=h._json.call_args.args
    assert status==200 and response["subagent"]["taskId"]==response["observationRef"]["taskId"]
    ws.Handler._api_get(h,"/api/workspace/observations/"+response["subagent"]["taskId"],"")
    row,status=h._json.call_args.args
    assert status==200 and row["ref"]==response["observationRef"] and row["snapshot"]["requestedParameters"]==task
    ws.Handler._api_get(h,"/api/workspace/observations/"+response["subagent"]["taskId"],"sha256="+"0"*64)
    assert h._json.call_args.args[-1]==409


def test_iteration_builds_spec_with_coster_result_before_contract_gates():
    from certalpha.llm_adapter import HypothesisAgent
    from test_generation_guard import payload
    client=MagicMock()
    expression="rank(-ts_mean(volume, 5))"
    client.chat.return_value=json.dumps({"expression":expression})
    agent=HypothesisAgent(client)
    agent.costeer_enabled=True
    agent.costeer_cancelled=lambda:False
    agent._prompt_ds="static"
    spec=agent._spec_from_dict(payload(),1,"20261210")
    assert spec.expression==expression
    assert spec.params["costeer"]["attempts"]==[{"expression":expression,"ok":True,"reason":"数据合同与 AST 编译通过，未运行回测"}]
