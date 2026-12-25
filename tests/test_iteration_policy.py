"""Offline regression for archived experiment leakage into new research."""
import json
import pytest

from certalpha import chat_subagents as chat
from certalpha.branch_memory import iteration_references, scope_key
from certalpha.kb_indexer import build_profile, render_profile_text
from certalpha.parent_selection import choose


def write(root, *snaps):
    history = root / "history.jsonl"
    for snap in snaps:
        folder = root / snap["runId"]
        folder.mkdir(exist_ok=True)
        (folder / "report_snapshot.json").write_text(json.dumps(snap), encoding="utf8")
    history.write_text("\n".join(map(json.dumps, snaps)), encoding="utf8")
    return history


def test_legacy_never_reaches_new_turn_or_selection(tmp_path, monkeypatch):
    row = dict(runId="legacy_A", status="rejected", kind="prescreen", evaluated=True,
        factor=dict(expression="rank(delay(close,20)/close)", family="reversal",
                    params=dict(direction=1,trading_design={"horizon":5})),
        data=dict(source="csmar",universe="hs300",start="2020-01-01",end="2020-06-30"),
        fingerprints=dict(code="abc",data="def",protocol="ghi",protocol_name="test",protocol_version="v2.4"),
        metrics=dict(rankic=-.01036,icir=-.2),
        research_memory=dict(metric_interval=dict(start="2020-02-01",end="2020-06-01"),
            label_available="2020-06-10", exploration_cutoff="2020-06-30", phase="exploration",
            feedback_allowed=True, holdout_touched=False, comparison=scope_key("csmar","hs300"),
            metric_keys=["rankic","icir"]))
    history = write(tmp_path, row)
    rows, parents, preview = iteration_references(history, "csmar", "hs300")
    assert rows == parents == preview["cases"] == []
    assert "v2.4" in preview["notice"]
    assert "legacy_A" not in render_profile_text(build_profile(history_path=history))
    monkeypatch.setattr("certalpha.task_llm.client", lambda *a,**k: pytest.fail("empty pool called model"))
    with pytest.raises(ValueError, match="v2.4"):
        choose(history, tmp_path, dict(source="csmar", universe="hs300", version=preview["version"]), {})
    previous = [dict(role="user",childRole="factor-iteration",text="旧问题",
                     factorMaterials={"record":{"experiments":[{"runId":"legacy_A"}]}}),
                dict(role="assistant",childRole="factor-iteration",text="legacy_A -0.01036",
                     costeer=dict(accepted=True,expression="rank(close)"))]
    message = dict(text="解释",factorTurn=chat.bind_factor_turn(previous,{}, "解释"))
    assert message["factorTurn"]["previousExpression"] == ""
    record = chat.freeze_materials(tmp_path,history,previous,message)["record"]
    assert not record["experiments"] and "v2.4" in record["header"]
    assert "legacy_A" not in record["payload"] and "-0.01036" not in record["payload"]


def test_mixed_pool_costeer_and_chat(tmp_path, monkeypatch):
    from iteration_fixture import snapshot
    from types import SimpleNamespace
    active, old, partial = (snapshot(i) for i in ("current", "archived_24", "partial"))
    old["fingerprints"]["protocol_version"] = "v2.4"
    partial["style_attribution"] = {"status":"unavailable", "reason":"no data"}
    partial["factor"]["expression"] = "rank(delay(close,5)/close)"
    history = write(tmp_path, old, active, partial)
    rows, parents, preview = iteration_references(history, "csmar", "hs300")
    assert [r["run_id"] for r in parents] == ["current"], preview
    assert {r["run_id"] for r in rows} == {"partial","current"}
    assert "归因不完整" in preview["notice"]
    def worker(llm, request, source):
        assert [p["run_id"] for p in request["parents"]] == ["current"]
        return dict(decision=dict(selected_factor=[0]),engine="fixture",version="fixture",wheelSha256="")
    monkeypatch.setattr("certalpha.costeer_development.run_worker", worker)
    monkeypatch.setattr("certalpha.task_llm.client", lambda *a,**k: SimpleNamespace(
        task=dict(task_id="fixture",identity=dict(requested_model="offline"))))
    query = dict(source="csmar",universe="hs300",version=preview["version"])
    assert choose(history,tmp_path,query,dict(api_key="fixture"))["selected_parent"] == "current"
    for op in ("explain","revise"):
        message = dict(text="分析", factorTurn=chat.bind_factor_turn([],dict(operation=op),"分析"))
        record = chat.freeze_materials(tmp_path,history,[],message)["record"]
        assert "current" in record["payload"] and "archived_24" not in record["payload"]
    active["style_attribution"] = partial["style_attribution"]
    write(tmp_path, old, active, partial)
    with pytest.raises(ValueError,match="已变化"):
        choose(history,tmp_path,query,{})


@pytest.mark.parametrize("field", ["version", "window", "sign", "score", "raw", "cost", "impact", "journal", "status"])
def test_partial_upgrade_is_not_current(tmp_path, field):
    from iteration_fixture import snapshot
    from certalpha.evaluation_protocol import content_hash
    row = snapshot()
    book = row["portfolio_execution"]["trade_journal"]
    if field == "version": row["fingerprints"]["protocol_version"] = "v2.6"
    if field == "window": row["data"]["signal_window"]["version"] = "legacy"
    if field == "sign": row["metrics"]["selection_sign"] = -1
    if field == "score": row["metrics"].pop("score_basis")
    if field == "raw": row["metrics"]["raw_icir"] *= -1
    if field == "status": row["evaluation_only"] = True
    if field == "journal": book["sha256"] = "f"*64
    if field in ("cost","impact"):
        book["identity"]["cost_hash" if field == "cost" else "impact_input_version"] = "old"
        book["sha256"] = content_hash({k:v for k,v in book.items() if k != "sha256"})
    history = write(tmp_path,row)
    assert not iteration_references(history,"csmar","hs300")[0]


def test_old_parent_cannot_enter_through_new_child(tmp_path):
    from iteration_fixture import snapshot
    child, parent = snapshot("child"), snapshot("archived")
    parent["fingerprints"]["protocol_version"] = "v2.4"
    child["branch_feedback"] = dict(schema="branch-feedback/v1", paired=None, prompt_allowed=True,
        parent_id="archived", child_id="child", parent_expression=parent["factor"]["expression"],
        child_expression=child["factor"]["expression"], expected="legacy_delta", falsifier="x", edit={},
        rows=[], note="")
    history = write(tmp_path,parent,child)
    rows,_,preview = iteration_references(history,"csmar","hs300")
    assert len(rows) == 1 and "branch_feedback" not in rows[0]
    assert "legacy_delta" not in str(preview)
    question = "根据此回执改成十日"
    turn = chat.bind_factor_turn([],dict(operation="revise",feedbackRunId="child"),question,root=tmp_path)
    with pytest.raises(ValueError,match="归档"):
        chat.freeze_materials(tmp_path,history,[],dict(text=question,factorTurn=turn))


def test_current_worker_to_workspace_history(tmp_path,monkeypatch,capsys):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock
    from certalpha import style_attribution, experiment_protocol, _paths
    from certalpha.prescreen_options import resolve_options
    from certalpha.trading_design import chat_parameters
    from certalpha.reference_policy import WS_PROTOCOL_VERSION
    from scripts import _ws_run_factor as worker, workspace_server as ws
    from test_portfolio_execution_layer import _panel

    scores, panel = _panel(95,32)
    for field in ("open","close","volume","amount","high","low"):
        for code in scores.columns:
            panel[field,code] = panel[field,code].astype(float)
    bundle = SimpleNamespace(panel=panel, open_=panel["open"], close=panel["close"],
                             codes=list(scores.columns), corporate_actions=[], universe_type="point_in_time")
    info = dict(universe="hs300", universe_type="point_in_time", source="synthetic",
                days=len(panel), stocks=len(scores.columns))
    monkeypatch.setattr(worker, "_real_panel", lambda **kw: (bundle, panel, info.copy()))
    monkeypatch.setattr(worker, "_fingerprints", lambda cfg: dict(code="a"*64,data="b"*64,
        protocol="c"*64, protocol_name="workspace_prescreen_csmar",real_byte_verified=True,
        protocol_version=WS_PROTOCOL_VERSION))
    for k in ("_live","_record_prescreen_trial","_record_prescreen_observation","_append_pending",
              "_trial_count","_check_duplicate"):
        monkeypatch.setattr(worker,k,Mock(return_value=1 if k=="_record_prescreen_trial" else None))
    monkeypatch.setattr(style_attribution,"exposures",lambda dates,*a:(scores.loc[dates]**2,scores.loc[dates]%3,[]))
    folder = tmp_path / "isolated"
    folder.mkdir()
    expr = "rank(close/delay(close,20)-1)"
    params = chat_parameters(-1)
    monkeypatch.setattr(sys,"argv",["worker","--mode","prescreen","--workdir",str(folder),
        "--name","20日反转","--factor-id","offline","--expression",expr,
        "--data-source","csmar","--universe","hs300","--start-date",str(panel.index[0])[:10],
        "--end-date",str(panel.index[-1])[:10],"--factor-params-json",json.dumps(params)])
    monkeypatch.setattr(_paths,"RUNS_DIR",tmp_path/"runs")
    monkeypatch.setattr(ws,"WORKDIR",tmp_path)
    monkeypatch.setattr(ws,"HISTORY_FILE",tmp_path/"history.jsonl")
    monkeypatch.setattr(experiment_protocol,"save_state",lambda *a,**kw:None)
    worker.main()
    result = json.loads(capsys.readouterr().out.split("##WS_RESULT## ")[-1])
    assert result["status"] == "rejected", result.get("reason")
    rec = dict(runId="isolated", kind="prescreen", status=result["status"], evaluated=True,
        factor=dict(data_source="csmar",universe="hs300",expression=expr,params=params),
        prescreen_selection=resolve_options(),result=result,executionMode="test",stdout="",stderr="",
        exitCode=0,startedAt="2026-01-01",finishedAt="2026-01-02")
    runner = ws.ResearchRunner()
    runner._snapshot_report(rec,folder)
    runner._append_history(rec)
    rows, parents, preview = iteration_references(ws.HISTORY_FILE,"csmar","hs300")
    assert len(rows) == len(parents) == 1, preview
    assert preview["cases"][0]["rankic"] == -result["metrics"]["raw_rankic"]
