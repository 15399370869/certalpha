import json

import pytest

from certalpha.branch_feedback import criteria, prepare, receipt, read_receipt
from certalpha.branch_memory import scope_key
from certalpha import chat_subagents
from scripts import workspace_server as ws


def experiment(ident, window):
    start,end = "2020-03-01","2020-05-01"
    definition = dict(method="prescreen_top_n_daily_one_way_v1", unit="fraction", top_n=30,
                      start="2020-01-01",end="2020-05-12",dates_hash="date-hash")
    return dict(runId=ident,kind="prescreen",status="rejected",evaluated=True,
        data=dict(universe="hs300",source="csmar",start=definition["start"],end=definition["end"]),
        fingerprints=dict(code="abc",data="def",protocol="ghi",protocol_version="1",protocol_name="test"),
        factor=dict(name="反转",universe="hs300",data_source="csmar",family="reversal",
            expression=f"rank(1-close/ts_mean(close,{window}))",
            params=dict(direction=1,trading_design={"horizon":5})),
        metrics=dict(rankic=.03 if window==20 else .04,icir=.5),
        research_memory=dict(phase="exploration",feedback_allowed=True,holdout_touched=False,
            exploration_cutoff="2020-06-01",label_available="2020-05-12",metric_interval=dict(start=start,end=end),
            sample=dict(version=1,dates=40,cells=1200,dates_hash="a"*64,securities_hash="b"*64,sha256="c"*64),
            comparison=scope_key("csmar","hs300"),metric_keys=["rankic","icir"],
            cost_assumption={"cost_hash":"same","journal_sha256":ident},
            branch_turnover=dict(value=.10 if window==20 else .13,definition=definition)))


@pytest.fixture
def inputs(tmp_path):
    parent,child = experiment("original",20),experiment("changed",10)
    child["factor"]["params"]["branch"] = dict(parent_run_id="original",expected_metric="RankIC 提高，换手增幅不超过2个百分点",
        falsifier="RankIC 差值不大于零，或换手差值大于 0.02",criteria=[
            dict(metric="rankic",op="gt",threshold=0),dict(metric="turnover",op="le",threshold=.02)])
    import pandas as pd
    from certalpha.paired_evidence import save_panel
    # 19 opposite pairs plus a perfect day and a rank correlation of .2 or .6.
    # The true panel means are .03 and .04, independent of the summary metrics.
    days=pd.date_range("2020-03-01","2020-05-01",periods=40)
    order=list(range(15))
    y=pd.DataFrame([order]*40,index=days)
    for row,last in [(parent,[6,13,0,8,1,5,9,3,12,4,10,14,7,2,11]),
                     (child,[0,8,6,3,2,4,5,11,1,12,14,13,7,10,9])]:
        folder=tmp_path/row["runId"]
        folder.mkdir()
        x=pd.DataFrame([order,order[::-1]]*19+[order,last],index=days)
        row["research_memory"]["sample"]=save_panel(folder,x,y,None)
    folder=tmp_path/"original"
    (folder/"report_snapshot.json").write_text(json.dumps(parent))
    history=tmp_path/"history.jsonl"
    history.write_text(json.dumps(parent)+"\n")
    plan=prepare(history,child["factor"])
    return plan,child


def test_delta_decisions_and_equal_threshold(inputs,tmp_path):
    plan,child=inputs
    result=receipt(plan,child,tmp_path)
    a,b=result["rows"]
    assert a["status"]=="成立" and (a["parent"],a["child"],a["delta"])==pytest.approx((.03,.04,.01))
    assert (b["status"],b["delta"])==("被否证",.03)
    child["research_memory"]["branch_turnover"]["value"]=.12
    plan["criteria"][0]["threshold"]=a["delta"]
    assert [r["status"] for r in receipt(plan,child,tmp_path)["rows"]]==["被否证","成立"]


@pytest.mark.parametrize("change,reason", [("universe","股票池"),("start","指标起日"),("cost","成本口径"),("window","仅修改一个窗口")])
def test_incomparable(inputs,change,reason):
    plan,child=inputs
    if change=="universe":child["data"]["universe"]="all"
    if change=="start":child["research_memory"]["metric_interval"]["start"]="2020-04-01"
    if change=="cost":child["research_memory"]["cost_assumption"]["cost_hash"]="different"
    if change=="window":child["factor"]["expression"]="rank(close)"
    for r in receipt(plan,child)["rows"]:
        assert r["status"]=="证据不足" and r["delta"] is None and reason in r["reason"]


def test_missing_or_unverified_turnover_only_affects_turnover(inputs,tmp_path):
    plan,child=inputs
    plan["baseline"]["turnover"]=None
    a,b=receipt(plan,child,tmp_path)["rows"]
    assert a["status"]=="成立" and b["status"]=="证据不足" and b["parent"] is None
    plan["criteria"]=[]
    assert "没有登记" in receipt(plan,child)["note"]


def test_snapshot_history_and_continuation(inputs,tmp_path,monkeypatch):
    plan,child=inputs
    run_dir=tmp_path/child["runId"]
    monkeypatch.setattr(ws,"WORKDIR",tmp_path)
    monkeypatch.setattr(ws,"HISTORY_FILE",tmp_path/"history.jsonl")
    # Invoke the normal report writer on a completed worker result.
    runner=ws.ResearchRunner()
    rec=dict(runId=child["runId"],status="rejected",kind="prescreen",evaluated=True,branch_plan=plan,
        factor=child["factor"],result=child,executionMode="test",stdout="",stderr="",exitCode=0,
        startedAt="2020-06-01",finishedAt="2020-06-02")
    runner._snapshot_report(rec,run_dir)
    import certalpha.experiment_protocol as ep
    monkeypatch.setattr(ep,"save_state",lambda *a,**kw:None)
    runner._append_history(rec)
    row=json.loads(ws.HISTORY_FILE.read_text(encoding="utf8").splitlines()[-1])
    assert row["branch_feedback"]==rec["branch_feedback"]
    assert read_receipt(tmp_path,"changed","csmar","hs300")["rows"]==rec["branch_feedback"]["rows"]
    with pytest.raises(ValueError):read_receipt(tmp_path,"changed","csmar","all")
    q="相对父版本，这次修改验证了什么？"
    turn=chat_subagents.bind_factor_turn([],dict(feedbackRunId="changed",dataSource="csmar",universe="hs300"),q,root=tmp_path)
    assert turn["previousExpression"]==child["factor"]["expression"]
    outcome=chat_subagents.run("factor-iteration",tmp_path,ws.HISTORY_FILE,"test",q,[dict(text=q,factorTurn=turn)],{},lambda:False)
    assert "成立" in outcome["text"] and "被否证" in outcome["text"] and "0.03" in outcome["text"]


def test_sealed_and_nonfinite(inputs,tmp_path):
    plan,child=inputs
    child["research_memory"]["holdout_touched"]=True
    r=receipt(plan,child)
    assert not r["prompt_allowed"] and all(x["child"] is None for x in r["rows"])
    with pytest.raises(ValueError):criteria({"criteria":[dict(metric="rankic",op="gt",threshold=float("nan"))]})

def test_start_freezes_parent_before_worker_and_survives_history_change(inputs,tmp_path,monkeypatch):
    from certalpha import dual_track, _paths
    from scripts import workspace_server as server
    _,child=inputs
    monkeypatch.setattr(server,"WORKDIR",tmp_path)
    monkeypatch.setattr(server,"HISTORY_FILE",tmp_path/"history.jsonl")
    monkeypatch.setattr(_paths,"RUNS_DIR",tmp_path/"runs")
    monkeypatch.setattr(dual_track,"resolve_registry",lambda *a,**kw:tmp_path/"registry.jsonl")
    runner=server.ResearchRunner()
    runner.mode="python_script"
    monkeypatch.setattr(server.threading.Thread,"start",lambda self:None)
    run=runner.start("prescreen",child["factor"])
    frozen=json.loads((tmp_path/run["runId"]/"branch_plan.json").read_text(encoding="utf8"))
    assert frozen["edit"]==dict(operator="ts_mean", **{"from":20,"to":10})
    assert frozen["criteria"]==child["factor"]["params"]["branch"]["criteria"]
    server.HISTORY_FILE.write_text("")
    assert receipt(frozen,child,tmp_path)["rows"][0]["delta"]==pytest.approx(.01)


@pytest.mark.parametrize("broken", ["missing","start","checksum","counts","summary_only","both"])
def test_matching_metadata_never_substitutes_for_panels(inputs,tmp_path,broken):
    plan,child=inputs
    for sample in (plan["baseline"]["panel"],child["research_memory"]["sample"]):
        if broken in ("start","both"):
            sample.pop("start")
        if broken in ("checksum","both"):
            sample["sha256"]="0"*64
        if broken=="counts":
            sample["cells"]+=1
    root=tmp_path/"missing" if broken=="missing" else None if broken=="summary_only" else tmp_path
    row=receipt(plan,child,root)["rows"][0]
    assert row["status"]=="证据不足" and row["delta"] is None
    assert row["original"]==[.03,.04]


def test_legacy_sample_cannot_be_declared_improved(inputs):
    plan,child=inputs
    child["research_memory"].pop("sample")
    row=receipt(plan,child)["rows"][0]
    assert row["status"]=="证据不足" and row["delta"] is None and "证券" in row["reason"]


def test_saved_pair_cannot_be_reused_after_panel_replacement(inputs, tmp_path):
    from certalpha.paired_evidence import FILE
    from certalpha.branch_memory import iteration_references
    plan, child = inputs
    history = tmp_path / "history.jsonl"
    child["branch_feedback"] = receipt(plan, child, tmp_path)
    (tmp_path / "changed" / "report_snapshot.json").write_text(json.dumps(child), encoding="utf8")
    with history.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(child) + "\n")
    assert read_receipt(tmp_path, "changed", "csmar", "hs300")["paired"]["dates"] == 40
    panel = tmp_path / "original" / FILE
    original = panel.read_bytes()
    panel.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError):
        read_receipt(tmp_path, "changed", "csmar", "hs300")
    preview = iteration_references(history, "csmar", "hs300")[2]
    assert len(preview["cases"]) == 2 and "branch_feedback" not in json.dumps(preview)
