from certalpha import dual_track as dt
from certalpha.iteration_path import project


def trial(rid, window, parent=None, **extra):
    factor = dict(name=rid, expression=f"rank(delay(close,{window})/close)", params={})
    if parent:
        factor["params"]["branch"] = dict(parent_run_id=parent)
    return dict(kind="prescreen", status="rejected", runId=rid, factor=factor, **extra)


def test_graph_uses_explicit_edges_only_and_verified_debits(tmp_path):
    registry = tmp_path / "events.jsonl"
    dt.register_hypothesis(dict(title="testing",hypothesis="testing",viewed_windows=["test"],
                               exploration_budget={"max_trials":1}), track="exploratory",
                           registry_path=str(registry),hyp_id="h")
    dt.consume_exploration_trial("h","second",registry_path=str(registry))
    before = registry.read_bytes()
    one = trial("first",10)
    two = trial("second",15,"first",hyp_id="h",branch_feedback=dict(parent_id="first",
                child_id="second", rows=[dict(metric="rankic",status="成立",delta=.01,op="gt",threshold=0)]))
    three = trial("third",8,"first")
    four = trial("fourth",8,lineage=dict(parent_run_id="third",stage="source_migration_replay"))
    rows = [two, four, three, one, two, trial("unrelated",10), trial("fake",16,"first",demo=True),
            trial("hidden",16,"first",evaluation_only=True),dict(trial("confirm",16,"first"),kind="confirm")]
    graph = project(rows,"second",registry)
    nodes = {n["id"]:n for n in graph["nodes"]}
    assert set(nodes) == {"first","second","third","fourth"}
    assert nodes["second"]["edit"] == "delay 窗口 10 → 15 日"
    assert nodes["second"]["criteria"][0]["delta"] == .01
    assert nodes["fourth"]["edit"] == "数据源迁移重放"
    assert graph["reserved"] == 1 and graph["unknown"] == 3
    assert len(graph["notices"]) == 1 and registry.read_bytes() == before
    assert project(rows,"confirm",registry) is None
    conflict = project([*rows, dict(two, hyp_id="other")], "second", registry)
    assert conflict["reserved"] == 0 and conflict["unknown"] == 4
    assert any("假设编号" in text for text in conflict["notices"])
    registry.write_bytes(before.replace(b"testing", b"changed"))
    graph = project(rows,"first",registry)
    assert graph["reserved"] == 0 and graph["unknown"] == 4
    assert any("登记链" in item for item in graph["notices"])


def test_revision_proposals_are_visible_but_not_trial_debits(tmp_path):
    root = trial("first", 10)
    proposal = dict(trial("draft", 20, lineage={"parent_run_id":"first"}),
                    kind="revise", status="proposed")
    child = trial("actual", 20, lineage={"parent_run_id":"draft"})
    graph = project([child, root, proposal], "draft", tmp_path/"absent")
    assert [node["id"] for node in graph["nodes"]] == ["first", "draft", "actual"]
    assert graph["unknown"] == 2 and graph["reserved"] == 0
    assert graph["nodes"][1]["edit"] == "修订提案"


def test_cycle_orphan_and_conflicting_parent(tmp_path):
    reg = tmp_path/"no-registry"
    rows = [trial("a",5,"b"),trial("b",7,"a"),trial("orphan",6,"unknown"),
            trial("bad",12,"a",lineage={"parent_run_id":"b"})]
    graph = project(rows,"a",reg)
    assert len(graph["nodes"])==2 and graph["nodes"][0]["parent"] is None
    assert "成环" in graph["notices"][0]
    for rid in ("bad","orphan"):
        graph = project(rows,rid,reg)
        assert len(graph["nodes"])==1 and graph["notices"]
    assert not reg.exists()


def test_missing_snapshot_still_links_back_to_history(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from scripts import workspace_server as ws
    history = tmp_path/"history.jsonl"
    rows = [trial("first", 10), trial("second", 20, "first")]
    history.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    monkeypatch.setattr(ws, "WORKDIR", tmp_path)
    monkeypatch.setattr(ws, "PKG_ROOT", tmp_path)
    monkeypatch.setattr(ws, "HISTORY_FILE", history)
    handler = ws.Handler.__new__(ws.Handler)
    handler.runner = SimpleNamespace(runs={})
    got = []
    handler._json = got.append
    handler._api_get("/api/workspace/runs/first/report", "")
    assert "快照未生成" in got[0]["note"]
    assert [n["id"] for n in got[0]["iteration_path"]["nodes"]] == ["first", "second"]
    assert list(tmp_path.iterdir()) == [history]
