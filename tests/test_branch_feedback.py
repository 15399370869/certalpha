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
    folder=tmp_path/"original"
    folder.mkdir()
    (folder/"report_snapshot.json").write_text(json.dumps(parent))
    history=tmp_path/"history.jsonl"
    history.write_text(json.dumps(parent)+"\n")
    plan=prepare(history,child["factor"])
    return plan,child


def test_delta_decisions_and_equal_threshold(inputs):
    plan,child=inputs
    result=receipt(plan,child)
    a,b=result["rows"]
    assert (a["status"],a["parent"],a["child"],a["delta"])==("成立",.03,.04,.01)
    assert (b["status"],b["delta"])==("被否证",.03)
    child["research_memory"]["branch_turnover"]["value"]=.12
    child["metrics"]["rankic"]=.03
    assert [r["status"] for r in receipt(plan,child)["rows"]]==["被否证","成立"]


@pytest.mark.parametrize("change,reason", [("universe","股票池"),("start","指标起日"),("cost","成本口径"),("window","仅修改一个窗口")])
def test_incomparable(inputs,change,reason):
    plan,child=inputs
    if change=="universe":child["data"]["universe"]="all"
    if change=="start":child["research_memory"]["metric_interval"]["start"]="2020-04-01"
    if change=="cost":child["research_memory"]["cost_assumption"]["cost_hash"]="different"
    if change=="window":child["factor"]["expression"]="rank(close)"
    for r in receipt(plan,child)["rows"]:
        assert r["status"]=="证据不足" and r["delta"] is None and reason in r["reason"]


def test_missing_or_unverified_turnover_only_affects_turnover(inputs):
    plan,child=inputs
    plan["baseline"]["turnover"]=None
    a,b=receipt(plan,child)["rows"]
    assert a["status"]=="成立" and b["status"]=="证据不足" and b["parent"] is None
    plan["criteria"]=[]
    assert "没有登记" in receipt(plan,child)["note"]


def test_snapshot_history_and_continuation(inputs,tmp_path,monkeypatch):
    plan,child=inputs
    run_dir=tmp_path/child["runId"];run_dir.mkdir()
    archive_panels(tmp_path, plan, child)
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
    assert receipt(frozen,child)["rows"][0]["delta"]==.01


def test_legacy_sample_cannot_be_declared_improved(inputs):
    plan,child=inputs
    child["research_memory"].pop("sample")
    row=receipt(plan,child)["rows"][0]
    assert row["status"]=="证据不足" and row["delta"] is None and "证券" in row["reason"]


def archive_panels(root, plan, child, *, wrong_label=False):
    import numpy as np
    import pandas as pd
    from certalpha.paired_evidence import save_panel
    dates = pd.bdate_range("2020-03-02", periods=42)
    rng = np.random.default_rng(42)
    labels = pd.DataFrame(rng.normal(size=(42,25)),index=dates)
    parent = -labels.copy()
    parent.iloc[:,0] = np.nan
    score = labels.iloc[4:].copy()
    score.iloc[:,1] = np.nan
    y = labels.iloc[4:].copy()
    if wrong_label:
        y.iloc[3,5] += .001
    a = save_panel(root/"original",parent,labels,None)
    b = save_panel(root/"changed",score,y,None)
    plan["baseline"]["panel"] = a
    plan["baseline"]["scope"].update(metric_start=a["start"], metric_end=a["end"])
    child["research_memory"].update(sample=b, metric_interval=dict(start=b["start"],end=b["end"]))


def test_pair_uses_only_common_dates_and_stocks_and_checks_hash(tmp_path, inputs):
    from certalpha.paired_evidence import FILE
    plan,child = inputs
    (tmp_path/"changed").mkdir()
    archive_panels(tmp_path,plan,child)
    result = receipt(plan,child,tmp_path)
    pair = result["paired"]
    assert pair["dates"] == 38 and pair["cells"] == 38*23
    assert pair["original_dates"] == [42,38]
    assert pair["rankic"] == [-1,1]
    assert result["rows"][0]["original"] == [.03,.04]
    assert result["rows"][0]["delta"] == 2
    (tmp_path/"original"/FILE).write_bytes(b"changed")
    row = receipt(plan,child,tmp_path)["rows"][0]
    assert row["delta"] is None and "指纹" in row["reason"]


def test_mismatched_labels_and_incomplete_replay_are_blocked(tmp_path, inputs):
    from certalpha.evaluation_protocol import content_hash
    plan,child = inputs
    (tmp_path/"changed").mkdir()
    archive_panels(tmp_path,plan,child,wrong_label=True)
    row = receipt(plan,child,tmp_path)["rows"][0]
    assert row["delta"] is None and "标签" in row["reason"]
    fake = dict(mode="replay",plan_hash=content_hash(plan))
    result = receipt(plan,child,tmp_path,replay=fake)
    assert not result["paired"] and all(r["delta"] is None for r in result["rows"])


def test_replay_needs_both_unchanged_archives_across_protocol_versions(tmp_path, inputs):
    from certalpha.evaluation_protocol import content_hash
    from certalpha.factor_window import SIGNAL_VERSION
    from certalpha.paired_evidence import FILE, paired_metrics, paired_turnover, _load
    from certalpha.branch_feedback import evidence
    plan,child = inputs
    folder = tmp_path/"changed"
    folder.mkdir()
    archive_panels(tmp_path,plan,child)
    child["fingerprints"].update(code="new",protocol="new")
    a,b = plan["baseline"],evidence(child,child)
    x,y,calendar = _load(tmp_path,a)
    z,t,_ = _load(tmp_path,b)
    pair = paired_metrics(x,y,z,t,calendar,5,folder=folder)
    pair.update(mode="replay",signal_version=SIGNAL_VERSION,plan_hash=content_hash(plan),
                child_panel_sha256=b["panel"]["sha256"],net_reason="无可用成交数据")
    def delta():
        return receipt(plan,child,tmp_path,replay=pair)["rows"][0]["delta"]
    assert receipt(plan,child,tmp_path)["rows"][0]["delta"] is None
    assert delta() == 2
    assert receipt(plan,child,tmp_path,replay=pair)["rows"][1]["delta"] is None
    pair["turnover"] = paired_turnover(x.loc[z.index], z, 30, folder)
    turn = receipt(plan,child,tmp_path,replay=pair)["rows"][1]
    assert turn["delta"] == 0 and turn["status"] == "成立"
    for name in (FILE,pair["daily"]["file"],pair["turnover"]["file"]):
        path = folder/name
        original = path.read_bytes()
        path.write_bytes(b"altered")
        assert delta() is None
        path.write_bytes(original)
    assert delta() == 2
