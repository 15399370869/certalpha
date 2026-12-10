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
    client = SimpleNamespace(last_model="test-model",model="test-model",chat=lambda *a:'{"answer":"研究假设有待验证"}')
    monkeypatch.setattr(service.task_llm,"client",lambda *a,**k:client)
    def develop(cl,goal,seed,source,**kw):
        assert cl is client and seed=="" and "rank(close)" in kw["context"] and source=="csmar" and "修改" in goal
        return {"accepted":True,"expression":"ts_mean(close,10)"}
    monkeypatch.setattr(service.costeer_development,"develop",develop)
    history = [{"childRole":"factor-iteration","role":"assistant","text":"上一版","costeer":{"expression":"rank(close)"}}]
    def run(q):
        return service.run("factor-iteration",tmp_path,tmp_path/"history","chat_test",q,history+[{"role":"user","text":q}],{"api_key":"test"},lambda:False)
    assert run("修改为十日均线")["costeer"]["expression"]=="ts_mean(close,10)"
    assert "研究假设有待验证" in run("解释上个公式")["text"]
