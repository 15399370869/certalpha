import time
from types import SimpleNamespace

import pytest

from certalpha import chat_subagents as service
from scripts import workspace_server as ws


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(ws, "WORKDIR", tmp_path)
    monkeypatch.setattr(ws, "CHAT_SESSIONS_FILE", tmp_path / "chats.json")
    return ws.ChatManager()


def turn(manager, role, text, sid=""):
    sid, err = manager.start_turn(text, {}, sid=sid, child_role=role)
    assert err is None
    for _ in range(300):
        snap = manager.snapshot(sid)
        if snap["status"] != "running":
            assert snap["status"] == "done", snap["messages"][-1]
            return sid, snap["messages"][-1]
        time.sleep(.02)
    pytest.fail("subagent timed out")


def test_chat_routes_and_persists_roles(manager, monkeypatch):
    monkeypatch.setattr(service, "_symbol", lambda question, history: "600519")
    report = dict(summary="本地快照", code="600519.SH", date="2026-01-05", run="test",
                  sections=[{"title":"风险与数据边界","source":"本地归档","rows":[("回撤","-2%")]}])
    monkeypatch.setattr(service.research_subagents,"observe_stock",lambda child, payload: {"subagent":child,"report":report})
    sid, stock = turn(manager, "stock-inquiry", "600519 的风险")
    assert stock["childRole"] == "stock-inquiry" and "-2%" in stock["text"]
    ref = stock["observationRefs"][0]
    assert service.observation_refs.read(ws.WORKDIR, ref["taskId"])["ref"]["parentRef"] == sid
    monkeypatch.setattr(service.branch_memory,"iteration_references",lambda *a:([],[],{"cutoff":"2021-01-01","cases":[]}))
    _, factor = turn(manager, "factor-iteration", "生成反转因子", sid)
    assert factor["childRole"] == "factor-iteration" and "未生成表达式" in factor["text"]
    restored = ws.ChatManager().snapshot(sid)["messages"]
    assert [m["childRole"] for m in restored] == ["stock-inquiry"]*2 + ["factor-iteration"]*2
    assert restored[1]["observationRefs"] == [ref]


@pytest.mark.parametrize("kwargs", [{"child_role":"bad"}, {"child_role":"stock-inquiry","as_of":"2022-01-01"},
                                     {"child_role":"factor-iteration","attachments":[{"text":"data"}]}])
def test_invalid_scope(manager, kwargs):
    sid, err = manager.start_turn("test", {}, **kwargs)
    assert err["code"] == "CHILD_SCOPE_CONFLICT"
    assert not manager.sessions[sid]["messages"]


def test_stock_followup_and_ambiguity(monkeypatch):
    from certalpha import stock_daily_review as daily
    monkeypatch.setattr(daily,"load",lambda *_:{"run_id":"run"})
    monkeypatch.setattr(daily,"archive",lambda *_:[{"code":"600519.SH","name":"贵州茅台"},{"code":"000858.SZ","name":"五粮液"}])
    history = [{"role":"assistant","childRole":"stock-inquiry","observationRefs":[{"stocks":["000858.SZ"]}]}]
    assert service._symbol("看看贵州茅台",history) == "600519"
    assert service._symbol("那风险呢？",history) == "000858.SZ"
    with pytest.raises(ValueError): service._symbol("贵州茅台和五粮液",history)
    with pytest.raises(ValueError): service._symbol("换个标的",history)


def test_factor_iteration_uses_seed_and_returns_receipt(tmp_path,monkeypatch):
    monkeypatch.setattr(service.branch_memory,"iteration_references",lambda *a:([],[],{"cutoff":"2020-01-01","cases":[]}))
    client = SimpleNamespace(last_model="test-model",model="test-model",chat=lambda *a:'{"action":"reply","items":[{"type":"hypothesis","mechanism":"test_signal","refs":[]}]}')
    monkeypatch.setattr(service.task_llm,"client",lambda *a,**k:client)
    def develop(cl,goal,seed,source,**kw):
        assert cl is client and seed=="" and "rank(close)" in kw["context"] and source=="csmar" and "修改" in goal
        return {"accepted":True,"expression":"ts_mean(close,10)"}
    monkeypatch.setattr(service.costeer_development,"develop",develop)
    history = [{"childRole":"factor-iteration","role":"assistant","text":"上一版","costeer":{"expression":"rank(close)"}}]
    def run(q, operation):
        bound = service.bind_factor_turn(history, {"operation":operation}, q)
        return service.run("factor-iteration",tmp_path,tmp_path/"history","chat_test",q,history+[{"role":"user","text":q,"factorTurn":bound}],{"api_key":"test"},lambda:False)
    assert run("修改为十日均线","revise")["costeer"]["expression"]=="ts_mean(close,10)"
    assert "研究假设" in run("解释这个因子，不要修改","explain")["text"]


@pytest.mark.parametrize("question", ["解释这个因子，不要修改", "不用生成，只说风险", "不必调整它", "仅解释修改的原因"])
def test_negation_never_authorizes_development(tmp_path, monkeypatch, question):
    monkeypatch.setattr(service.costeer_development, "develop", lambda *a, **kw: pytest.fail("unexpected development"))
    monkeypatch.setattr(service.branch_memory,"iteration_references",lambda *a:([],[],{"cutoff":"2020-01-01","cases":[]}))
    monkeypatch.setattr(service.task_llm,"client",lambda *a,**k:SimpleNamespace(chat=lambda *a:'{"action":"reply","items":[{"type":"hypothesis","mechanism":"test_signal","refs":[]}]}',last_model="test"))
    for request in (None, {"operation":"explain"}):
        turn = service.bind_factor_turn([],request,question)
        answer=service.run("factor-iteration",tmp_path,tmp_path/"history","sid",question,
                           [{"text":question,"factorTurn":turn}],{"api_key":"dummy"},lambda:False)
        assert answer["factorTurn"]["operation"]=="explain" and "costeer" not in answer
    with pytest.raises(ValueError, match="冲突"):
        service.bind_factor_turn([],{"operation":"revise"},question)


def test_restored_turn_uses_only_matching_role_scope_and_original_seed(manager, monkeypatch):
    monkeypatch.setattr(service.branch_memory,"iteration_references",lambda *a:([],[],{"cutoff":"2020-01-01","cases":[]}))
    q="解释这个因子，不要修改"
    sid, _ = turn(manager,"factor-iteration","解释含义")
    session=manager.sessions[sid]
    def add(role, expression, **extra):
        manager._append_message(session, dict(role="assistant",text=expression,childRole=role,
                                costeer=dict(expression=expression,accepted=True),**extra))
    add("factor-iteration","old_legacy")  # old session without factorTurn
    add("factor-iteration","correct",factorTurn=dict(operation="revise",dataSource="csmar",universe="zz1000",previousExpression=""))
    add("stock-inquiry","wrong_stock")
    add(None,"wrong_main")
    add("factor-iteration","wrong_scope",factorTurn=dict(operation="revise",dataSource="static",universe="hs300",previousExpression=""))
    manager._persist_locked()
    restored=ws.ChatManager()
    options=dict(operation="explain",dataSource="csmar",universe="zz1000")
    _,err=restored.start_turn(q,{},sid=sid,child_role="factor-iteration",factor_turn=options)
    assert not err
    for _ in range(300):
        if restored.snapshot(sid)["status"]!="running": break
        time.sleep(.02)
    last=ws.ChatManager().snapshot(sid)["messages"]
    assert last[-2]["factorTurn"]==last[-1]["factorTurn"]==dict(**options,previousExpression="correct")
    changed=last+[dict(role="assistant",childRole="factor-iteration",text="later",
        factorTurn=last[-1]["factorTurn"],costeer=dict(expression="later",accepted=True))]
    assert service.bind_factor_turn(changed,{"replayMessageId":last[-2]["id"]},q)==last[-2]["factorTurn"]
    assert service.bind_factor_turn(last,None,"继续")["previousExpression"]=="old_legacy"
    assert service.bind_factor_turn(last,dict(operation="revise",dataSource="csmar",universe="all"),"修改")["previousExpression"]==""
    for role,request in [("stock-inquiry",options),("factor-iteration",dict(options,previousExpression="spoof")),
                         ("factor-iteration",dict(options,operation="guess")),("factor-iteration",dict(options,dataSource="static"))]:
        _,err=restored.start_turn(q,{},sid=sid,child_role=role,factor_turn=request)
        assert err["code"]=="FACTOR_TURN_INVALID"

def _offline_factor_workspace(root, phase):
    """Start a fresh workspace backend against the same chat store for each phase."""
    import json
    from unittest.mock import patch

    ws.WORKDIR = root
    ws.CHAT_SESSIONS_FILE = root / "chats.json"
    ws.HISTORY_FILE = root / "experiment-fixture.json"
    manager = ws.ChatManager()
    role = "factor-iteration"
    question = "解释原公式"
    sid = "chat_replay_test"

    def select(path, source, universe):
        assert phase != "replay", "重试查询了现有实验库"
        return [], [], {"cutoff":"2020-01-01", "cases":json.loads(path.read_text())}

    def chat(system, user):
        (root / (phase + ".json")).write_text(json.dumps([system,user]), encoding="utf8")
        return '{"action":"reply","items":[{"type":"hypothesis","mechanism":"test_signal","refs":[]}]}'

    if phase == "original":
        session = manager._session(sid)
        manager._append_message(session, dict(role="assistant",childRole=role,text="原研究消息",
            costeer={"expression":"rank(-close)","accepted":True}))
        manager._persist_locked(session)
        obs = service.observation_refs.archive(root, {"subagent":{"taskId":"a"*32,"parentRef":sid},
            "report":{"code":"600000.SH","date":"2020-01-01","run":"old","summary":"原观察"}})["observationRef"]
        extra = {"observation_refs":[{k:obs[k] for k in ("taskId","snapshotSha256")}],"observation_parent":sid}
    else:
        extra = {}
    if phase == "replay":
        original = next(m for m in manager.snapshot(sid)["messages"] if m["role"]=="user")
        extra["factor_turn"] = {"replayMessageId":original["id"]}
    model = SimpleNamespace(chat=chat, model="mock",last_model="mock")
    settings = dict(provider="mock",model="mock",endpoint="http://localhost:1/v1",api_key="unused")
    with patch.object(service.branch_memory,"iteration_references",select), patch.object(service.task_llm,"client",return_value=model):
        _, err = manager.start_turn(question,settings,sid=sid,child_role=role,**extra)
        assert err is None, err
        for _ in range(500):
            snap = manager.snapshot(sid)
            if snap["status"] != "running":
                break
            time.sleep(.01)
        assert snap["status"]=="done", snap["messages"][-1]
    if phase=="original":
        record = snap["messages"][-2]["factorMaterials"]["record"]
        assert record["messageIds"]==[snap["messages"][0]["id"]]
        assert record["observations"]==extra["observation_refs"]
        assert record["experiments"]==[{"runId":"old-run","version":service.content_hash({"run_id":"old-run"})}]
        session = manager.sessions[sid]
        manager._append_message(session,dict(role="assistant",childRole=role,text="后来追加的回答"))
        manager._persist_locked(session)


def test_factor_input_survives_process_restart_and_new_materials(tmp_path):
    import json
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    history = tmp_path / "experiment-fixture.json"
    history.write_text('[{"run_id":"old-run"}]')
    for phase in ("original","replay","latest"):
        if phase=="replay":
            history.write_text('[{"run_id":"old-run"},{"run_id":"new-run"}]')
            service.observation_refs.location(tmp_path,"a"*32).unlink()
        proc = ctx.Process(target=_offline_factor_workspace, args=(tmp_path,phase))
        proc.start()
        proc.join(40)
        if proc.is_alive():
            proc.terminate()
            proc.join()
            pytest.fail("offline workspace did not finish")
        assert proc.exitcode==0
    original = (tmp_path/"original.json").read_bytes()
    assert original==(tmp_path/"replay.json").read_bytes()
    payload = json.loads(json.loads(original)[1])
    assert payload["候选表达式"]=="rank(-close)"
    assert payload["材料"]["问股观察"][0]["observation"]=="原观察"
    latest = json.loads(json.loads((tmp_path/"latest.json").read_text())[1])["材料"]
    assert "后来追加的回答" in latest["对话"]
    assert "new-run" in [r["run_id"] for r in latest["历史实验"]]


def test_legacy_or_damaged_replay_cannot_reselect():
    user=dict(role="user",childRole="factor-iteration",id="u1",text="解释")
    for snapshot in ({}, {"factorMaterials":{"version":1,"sha256":"bad","record":{}}}):
        with pytest.raises(ValueError, match="按最新材料重新分析"):
            service.bind_factor_turn([{**user,**snapshot}], {"replayMessageId":"u1"},"解释")


def test_explanation_rejects_model_requested_developer(monkeypatch, tmp_path):
    from unittest.mock import Mock
    client = Mock()
    client.chat.return_value = '{"action":"costeer_factor","answer":"已经完成开发"}'
    developer = Mock()
    monkeypatch.setattr(service.task_llm, "client", lambda *args, **kw: client)
    monkeypatch.setattr(service.costeer_development, "develop", developer)
    monkeypatch.setattr(service.branch_memory, "iteration_references",
                        lambda *args:([],[],{"cutoff":"2020-01-01","cases":[]}))
    turn = service.bind_factor_turn([], {"operation":"explain"}, "解释，不要修改")
    record = service.freeze_materials(tmp_path,tmp_path/"history",[],{
        "role":"user","text":"解释，不要修改","factorTurn":turn})["record"]
    with pytest.raises(ValueError, match="禁止使用 costeer_factor"):
        service.factor_turn("解释，不要修改", {"api_key":"test"}, lambda:False,
                            {"operation":"explain"}, record)
    assert "本步骤可调用的 action 仅限 reply" in client.chat.call_args.args[0]
    developer.assert_not_called()
