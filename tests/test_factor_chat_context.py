"""Exercise evidence selection at the factor-chat provider boundary."""
import json
import time
from types import SimpleNamespace

import pytest

from certalpha import chat_subagents, observation_refs
from certalpha.evaluation_protocol import content_hash
from certalpha.factor_chat_context import assemble
from scripts import workspace_server as ws


def test_explain_saved_input_with_oversize_observation(tmp_path, monkeypatch):
    monkeypatch.setattr(ws, "WORKDIR", tmp_path)
    monkeypatch.setattr(ws, "CHAT_SESSIONS_FILE", tmp_path / "sessions.json")
    cm = ws.ChatManager()
    sid = cm._session("context_test")["id"]
    history = cm.sessions[sid]
    last = cm._append_message(history, dict(childRole="factor-iteration", role="assistant",
            text="过去的一条讨论", ts=123, costeer={"expression": "rank(close)"}))
    refs = []
    for number, summary in enumerate(["超长观察" * 5000, '短观察："已核对"\n下一行'], 1):
        response = dict(subagent=dict(taskId=f"{number:032x}", parentRef=sid),
                        report=dict(summary=summary, run="archive", code="600519.SH", date="2021-01-04"))
        refs.append(observation_refs.archive(tmp_path, response)["observationRef"])
    cases = [{"run_id": "big", "expression": "X" * 17000},
             {"run_id": "small", "expression": "rank(close)", "rankic": -.021}]
    preview = {"cutoff": "2021-01-05", "scope": {"source": "csmar"}, "cases": cases}
    monkeypatch.setattr(chat_subagents.branch_memory, "iteration_references", lambda *args: ([], [], preview))
    calls = []
    def chat(system, payload):
        calls.append((system, payload))
        included = json.loads(payload)["材料"]["证据索引"]["历史实验"][0]["id"]
        return json.dumps({"action":"reply","items":[{"type":"experiment","metric":"rankic",
                           "direction":"negative","scope":"single_run","refs":[included]}]})
    monkeypatch.setattr(chat_subagents.task_llm, "client", lambda *a, **kw:
                        SimpleNamespace(chat=chat, last_model="capture"))
    def send(manager, **kwargs):
        _, error = manager.start_turn("解释当前公式", {"api_key": "test", "model":"capture",
                                      "provider":"test", "endpoint":"http://localhost"},
                                      sid=sid, child_role="factor-iteration", **kwargs)
        assert not error
        for _ in range(500):
            view = manager.snapshot(sid)
            if view["status"] != "running":
                assert view["status"] == "done", view["messages"][-1]
                return
            time.sleep(.01)
        pytest.fail("factor explanation timed out")
    wire = [{k:r[k] for k in ("taskId","snapshotSha256")} for r in refs]
    send(cm, observation_refs=wire, observation_parent=sid)
    restored = ws.ChatManager()
    user = restored.sessions[sid]["messages"][-2]
    response = restored.snapshot(sid)["messages"][-1]
    receipt, = response["factorEvidence"]
    assert receipt["row"] == cases[1] and receipt["sha256"] == content_hash(cases[1])
    assert "-0.021" in response["text"] and receipt["universe"] == "沪深300"
    record = chat_subagents.replay_materials(user)["record"]
    payload = calls[0][1]
    assert record["payload"] == payload and len(payload) <= 16000
    context = json.loads(payload)["材料"]
    assert context["本轮操作与范围"]["previousExpression"] == "rank(close)"
    entries = [context["证据索引"][k][0] for k in ("问股观察","历史实验","对话")]
    assert [entry["source"]["key"] for entry in entries] == [refs[1]["taskId"], "small", last["id"]]
    assert [entry["asOf"] for entry in entries] == [refs[1]["asOf"], preview["cutoff"], last["ts"]]
    archived = observation_refs.read(tmp_path, refs[1]["taskId"])
    originals = [{"ref": archived["ref"], "observation": archived["snapshot"]["report"]["summary"]},
                 cases[1], {"role":last["role"], "text":last["text"]}]
    assert [context[k][0] for k in ("问股观察","历史实验","对话")] == [*originals[:2], last["text"]]
    for entry, original in zip(entries, originals):
        assert entry["sha256"] == content_hash(original)
        assert entry["id"] == entry["source"]["kind"] + ":" + content_hash(
            [entry["source"]["key"], entry["asOf"], content_hash(original)])
    assert {(e["source"]["key"], e["reason"]) for e in record["omitted"]} == {
        (refs[0]["taskId"], "length"), ("big", "length")}
    monkeypatch.setattr(chat_subagents.branch_memory, "iteration_references",
                        lambda *a: pytest.fail("replayed live experiment history"))
    send(restored, factor_turn={"replayMessageId":user["id"]})
    assert calls == [calls[0], calls[0]]


def test_multiple_observations_cannot_displace_experiment():
    msg = {"text":"解释", "factorTurn":{"operation":"explain","previousExpression":"rank(close)"}}
    obs = [{"ref":{"taskId":str(i),"asOf":"2020-01-01"}, "observation":"甲"*2700} for i in range(8)]
    run = {"run_id":"decisive","expression":"乙"*4600}
    encoded, context, skipped = assemble(msg, [], obs, {"cases":[run],"cutoff":"2020-02-01"})
    assert json.loads(encoded)["材料"] == context and len(encoded) <= 16000
    assert context["历史实验"][0] == run
    assert context["问股观察"] and skipped and all(e["section"] == "问股观察" for e in skipped)
    with pytest.raises(ValueError, match="上限"):
        assemble(dict(msg, text="问"*16000), [], [], {"cases":[], "cutoff":"2020-02-01"})


@pytest.mark.parametrize("operation,limit", [("explain", 16000), ("revise", 4000)])
def test_exact_serialized_boundary(operation, limit):
    message = {"text": "问题", "factorTurn": {"operation":operation, "previousExpression":"公式"}}
    preview = {"cutoff":"2020-01-01", "cases":[{"run_id":"r", "expression":'换行\n和"引号"'}]}
    # Padding the mandatory formula is serialized twice in explanation mode.
    # Pad a shared scope value instead so each character adds exactly one.
    preview["scope"] = {"padding":""}
    initial, _, _ = assemble(message, [], [], preview)
    preview["scope"]["padding"] = "x" * (limit - len(initial))
    exact, context, omitted = assemble(message, [], [], preview)
    assert len(exact) == limit and context["历史实验"] and not omitted
    preview["scope"]["padding"] += "x"
    shorter, context, omitted = assemble(message, [], [], preview)
    assert len(shorter) <= limit and not context["历史实验"] and len(omitted) == 1
