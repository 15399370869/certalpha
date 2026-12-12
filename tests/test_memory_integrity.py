"""Evidence must stay eligible, consistent and bound to the original experiment."""
import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from certalpha import branch_feedback as feedback, chat_subagents as chat, kb_indexer as kb
from certalpha.branch_memory import iteration_references
from test_memory_exclusions import CASES, invalidate, pair, write_history


@pytest.mark.parametrize("issue", [
    "wrong_protocol", "different_code", "sealed", "other_formula", "different_direction",
    "different_metric", "bad_date", "missing_version", "string_metric", "nonfinite", "bool_metric",
    "bad_params", "bad_metrics", "bad_metric_keys", "bad_scope", "bad_execution", "bad_design",
])
def test_one_invalid_experiment_cannot_hide_or_poison_its_neighbours(tmp_path, issue):
    history = tmp_path / "history.jsonl"
    row, snap = pair("unsafe", 10)
    if issue == "wrong_protocol":
        row["protocol_hash"] = "different"
    elif issue == "different_code":
        snap["fingerprints"]["code"] = "other"
    elif issue == "sealed":
        snap["evidence_state"] = "sealed"
    elif issue == "other_formula":
        snap["factor"]["expression"] = "rank(open)"
    elif issue == "different_direction":
        snap["factor"]["params"]["direction"] *= -1
    elif issue == "different_metric":
        snap["metrics"]["rankic"] = -.5
    elif issue == "bad_date":
        for item in row, snap:
            item["research_memory"]["metric_interval"]["start"] = "2020-02-31"
    elif issue == "missing_version":
        for item in row, snap:
            item["fingerprints"]["code"] = "UNKNOWN"
    elif issue in {"string_metric", "nonfinite", "bool_metric"}:
        for item in row, snap:
            item["metrics"]["rankic"] = {"string_metric":"pretend", "nonfinite":float("nan"), "bool_metric":True}[issue]
    elif issue == "bad_params":
        row["factor"]["params"] = ["invalid"]
    elif issue == "bad_metrics":
        row["metrics"] = [1]
    elif issue == "bad_metric_keys":
        for item in row, snap:
            item["research_memory"]["metric_keys"] = None
    elif issue == "bad_scope":
        row["dateRange"] = ["invalid"]
    elif issue == "bad_execution":
        snap["portfolio_execution"] = ["invalid"]
    elif issue == "bad_design":
        for item in row, snap:
            item["factor"]["params"]["direction"] = True
    write_history(history, [(row, snap), pair("control", 20)])
    profile = kb.build_profile(history_path=history)
    assert [item["run_id"] for item in profile["experiment_observations"]] == ["control"]
    assert profile["quarantined_observations"][0]["reason"]
    assert feedback.evidence(row, snap) is None
    assert [r["run_id"] for r in iteration_references(history, "csmar", "hs300")[0]] == ["control"]


def make_branch(history):
    parent, child = pair("baseline", 20), pair("result", 10)
    for item in child:
        item["factor"]["params"]["branch"] = dict(parent_run_id="baseline", criteria=[
            dict(metric="turnover", op="ge", threshold=.01)])
    write_history(history, [parent, child])
    plan = feedback.prepare(history, child[0]["factor"])
    receipt = feedback.receipt(plan, child[1], history.parent)
    for item in child:
        item["branch_feedback"] = deepcopy(receipt)
    write_history(history, [parent, child])
    assert feedback.read_receipt(history.parent, "result", "csmar", "hs300")["rows"][0]["status"] == "成立"
    return parent, child


@pytest.mark.parametrize("issue", ["stale_parent", "stale_child", "edited_delta", "wrong_child",
                                   "corrupt_feedback", "different_receipts", "stale_expectation"])
def test_stale_comparison_does_not_poison_valid_experiments(tmp_path, issue):
    history = tmp_path / "history.jsonl"
    parent, child = make_branch(history)
    if issue in ("stale_parent", "stale_child"):
        for item in (parent if issue == "stale_parent" else child):
            item["research_memory"]["branch_turnover"]["value"] = .8
    elif issue == "different_receipts":
        child[0]["branch_feedback"]["note"] = "edited"
    else:
        for item in child:
            branch = item["branch_feedback"]
            if issue == "edited_delta":
                branch["rows"][0]["delta"] = 15
            elif issue == "wrong_child":
                branch["child_expression"] = "rank(open)"
            elif issue == "corrupt_feedback":
                branch.pop("rows")
            elif issue == "stale_expectation":
                item["factor"]["params"]["branch"]["criteria"][0]["threshold"] = 1
    write_history(history, [parent, child])
    preview = iteration_references(history, "csmar", "hs300")[2]
    assert {item["run_id"] for item in preview["cases"]} == {"baseline", "result"}
    assert "branch_feedback" not in json.dumps(preview)
    with pytest.raises(ValueError):
        feedback.read_receipt(tmp_path, "result", "csmar", "hs300")


def question(history, request=None):
    user = dict(id="q1", role="user", childRole="factor-iteration", text="解释反转")
    user["factorTurn"] = chat.bind_factor_turn([], request, user["text"], root=history.parent)
    user["factorMaterials"] = chat.freeze_materials(history.parent, history, [], user)
    return user


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("mode", ["explain", "revise"])
def test_revoked_frozen_inputs_never_reach_model_or_developer(tmp_path, monkeypatch, case, mode):
    history = tmp_path / "history.jsonl"
    original = pair("frozen", 20)
    write_history(history, [original])
    message = question(history, {"operation": mode})
    assert message["factorMaterials"]["record"]["experiments"]
    invalidate(case, *original)
    write_history(history, [original])
    dispatch = Mock(return_value={})
    monkeypatch.setattr(chat, "factor_turn", dispatch)
    with pytest.raises(ValueError, match="最新材料"):
        chat.run("factor-iteration", tmp_path, history, "s", message["text"], [message], {}, lambda:False)
    dispatch.assert_not_called()


def test_new_runs_do_not_evict_frozen_inputs_and_fingerprint_drift_blocks_dispatch(tmp_path, monkeypatch):
    history = tmp_path / "history.jsonl"
    original = pair("a", 20)
    write_history(history, [original])
    message = question(history)
    dispatch = Mock(return_value={})
    monkeypatch.setattr(chat, "factor_turn", dispatch)
    extra = [pair("z"+str(i), i+2) for i in range(12)]
    write_history(history, [original] + extra)
    assert "a" not in [r["run_id"] for r in iteration_references(history, "csmar", "hs300")[0]]
    def run():
        return chat.run("factor-iteration", tmp_path, history, "s", message["text"], [message], {}, lambda:False)
    run()
    assert dispatch.call_args.args[-1] == message["factorMaterials"]["record"]
    for item in original:
        item["fingerprints"]["data"] = "corrected"
    write_history(history, [original] + extra)
    with pytest.raises(ValueError, match="最新材料"):
        run()
    dispatch.assert_called_once()


def test_changed_operations_cannot_turn_explanation_into_revision(tmp_path, monkeypatch):
    history = tmp_path / "history.jsonl"
    message = question(history)
    message["factorTurn"]["operation"] = "revise"
    dispatch = Mock(return_value={})
    monkeypatch.setattr(chat, "factor_turn", dispatch)
    with pytest.raises(ValueError, match="最新材料"):
        chat.run("factor-iteration", tmp_path, history, "s", message["text"], [message], {}, lambda:False)
    dispatch.assert_not_called()


def test_stale_experiment_claim_removed_from_followups_even_when_not_in_top_k(tmp_path):
    history = tmp_path / "history.jsonl"
    original = pair("original", 20)
    write_history(history, [original])
    refs = iteration_references(history, "csmar", "hs300")[2]
    msg = dict(role="assistant", id="a1", childRole="factor-iteration", text="旧实验结论",
               factorEvidence=[dict(scope=refs["scope"], row=refs["cases"][0])])
    user = question(history)
    def freeze():
        return chat.freeze_materials(tmp_path, history, [msg], user)
    extra = [pair("z"+str(i), i+2) for i in range(12)]
    write_history(history, [original] + extra)
    user["factorMaterials"] = freeze()
    assert "旧实验结论" in user["factorMaterials"]["record"]["payload"]
    invalidate("snapshot_demo", *original)
    write_history(history, [original] + extra)
    assert "旧实验结论" not in freeze()["record"]["payload"]
    with pytest.raises(ValueError, match="最新材料"):
        chat.run("factor-iteration", tmp_path, history, "s", user["text"], [user], {}, lambda:False)


def test_saved_local_comparison_rechecks_both_experiments(tmp_path):
    history = tmp_path / "history.jsonl"
    parent, child = make_branch(history)
    q = "相对父版本，这次修改验证了什么？"
    turn = chat.bind_factor_turn([], dict(feedbackRunId="result"), q, root=tmp_path)
    user = dict(role="user", id="q1", text=q, factorTurn=turn)
    user["factorMaterials"] = chat.freeze_materials(tmp_path, history, [], user)
    def run():
        return chat.run("factor-iteration", tmp_path, history, "s", q, [user], {}, lambda:False)
    assert "成立" in run()["text"]
    invalidate("unfinished", *parent)
    write_history(history, [parent, child])
    with pytest.raises(ValueError, match="最新材料"):
        run()


def test_old_comparison_must_reproduce_the_original_decision(tmp_path):
    history = tmp_path / "history.jsonl"
    parent, child = make_branch(history)
    for item in child:
        del item["branch_feedback"]["binding"]
    write_history(history, [parent, child])
    assert feedback.read_receipt(tmp_path, "result", "csmar", "hs300")["rows"][0]["status"] == "成立"
    for item in child:
        item["branch_feedback"]["rows"][0]["status"] = "被否证"
    write_history(history, [parent, child])
    with pytest.raises(ValueError):
        feedback.read_receipt(tmp_path, "result", "csmar", "hs300")


def test_main_followup_omits_revoked_claim_note_and_summary(tmp_path, monkeypatch):
    from scripts import workspace_server as ws
    history = tmp_path / "history.jsonl"
    monkeypatch.setattr(ws, "HISTORY_FILE", history)
    monkeypatch.setattr(ws, "WORKDIR", tmp_path)
    monkeypatch.setattr(ws, "CHAT_SESSIONS_FILE", tmp_path / "sessions.json")
    cm = ws.ChatManager()
    session = cm._session("memory_guard")
    valid, revoked = pair("valid", 20), pair("revoked", 10)
    write_history(history, [valid, revoked])
    preview = iteration_references(history, "csmar", "hs300")[2]
    for row in preview["cases"]:
        cm._append_message(session, dict(role="assistant", text="claim_"+row["run_id"], ts=ws._now_ms(),
                           childRole="factor-iteration", factorTurn=chat.bind_factor_turn([], None, "解释"),
                           factorEvidence=[dict(row=row, scope=preview["scope"], sha256=chat.content_hash(row))]))
    record = next(m for m in session["messages"] if m["text"]=="claim_revoked")
    record["notes"] = [dict(id="saved", ts=ws._now_ms(), quote="claim", question="why", answer="unsafe_annotation")]
    cm._append_message(session, dict(role="user", text="保留问题", ts=ws._now_ms()))
    transcript = deepcopy(session["messages"])
    def ask():
        return json.dumps(cm._prepare_context(session, session["messages"], "继续", None), ensure_ascii=False)
    assert "claim_revoked" in ask()
    invalidate("evaluation_only", *revoked)
    write_history(history, [valid, revoked])
    summary = Mock(return_value={"version":1, "sections":{"任务目标":"unsafe_summary"}})
    monkeypatch.setattr(cm.summaries, "latest", summary)
    text = ask()
    assert "claim_revoked" not in text and "unsafe_annotation" not in text
    assert "claim_valid" in text and "保留问题" in text
    assert session["messages"] == transcript
    summary.assert_not_called()
    monkeypatch.setattr(cm.memory, "relevant", Mock(side_effect=ValueError("offline")))
    assert "claim_revoked" not in ask()
    model = Mock()
    monkeypatch.setattr(ws, "task_client", model)
    settings = dict(provider="test", model="test", endpoint="http://localhost:8999/v1", api_key="test")
    with pytest.raises(ValueError, match="实验"):
        cm.ask_note(dict(id="fresh", view="plain", quote="claim", start=0,
                    question="为什么", sessionId=session["id"], messageId=record["id"]), settings)
    model.assert_not_called()


def test_revoked_comparison_does_not_seed_or_block_a_new_draft(tmp_path):
    history = tmp_path / "history.jsonl"
    parent, child = make_branch(history)
    old = chat.bind_factor_turn([], {"feedbackRunId":"result"}, "核对父实验", root=tmp_path)
    prior = [dict(id="u1", role="user", text="核对父实验", childRole="factor-iteration", factorTurn=old),
             dict(id="a1", role="assistant", text="历史比较", childRole="factor-iteration", factorTurn=old)]
    request = {"operation":"revise"}
    assert chat.bind_factor_turn(prior, request, "修改草稿", root=tmp_path)["previousExpression"]
    invalidate("unfinished", *child)
    write_history(history, [parent, child])
    turn = chat.bind_factor_turn(prior, request, "修改草稿", root=tmp_path)
    assert turn["previousExpression"] == ""
    new = dict(id="u2", role="user", text="修改草稿", childRole="factor-iteration", factorTurn=turn)
    new["factorMaterials"] = chat.freeze_materials(tmp_path, history, prior, new)
    record = new["factorMaterials"]["record"]
    assert "历史比较" not in record["payload"] and "核对父实验" in record["payload"]
    assert not record["conversationFeedback"]
    result = chat.run("factor-iteration", tmp_path, history, "s", new["text"], [*prior,new], {}, lambda:False)
    assert "未配置模型" in result["text"]
