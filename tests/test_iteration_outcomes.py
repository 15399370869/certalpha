import json
import pytest
from certalpha.branch_feedback import assess, compact, explain
from certalpha.research_campaign import classify
from certalpha.run_recovery import annotate_report
from certalpha import dual_track as dt


def paired(ic=.006, net=-.1):
    return dict(mode="replay", rankic_delta=ic, net_return=[.03,.03+net], net_delta=net,
                dates=94, cells=28200, start="2023-01-17", end="2023-06-08",
                net_start="2023-01-17", net_end="2023-06-15", journal_hashes=["a"*64,"b"*64],
                segments=[{"rankic_delta":x} for x in (.02,-.01,.003)],
                inference=dict(ci_lower=-.011,ci_upper=.023))


def test_tradeoff_reaches_explanation_and_action_without_changing_rules():
    rows = [dict(metric="rankic", op="gt", threshold=0, status="成立",
                 parent=0, child=.006, delta=.006, reason="")]
    r = dict(parent_id="old", child_id="new", parent_expression="x", child_expression="y",
             expected="RankIC 提高", falsifier="差值不为正", edit={}, note="", paired=paired(), rows=rows)
    r["assessment"] = assess(r["paired"], rows, "rejected")
    assert classify(dict(branch_feedback=r,status="rejected"))[0] == "tradeoff"
    assert compact(r)["assessment"]["category"] == "tradeoff"
    text = explain(r)
    for phrase in ("模拟净收益下降","由盈利转为亏损","包含零","有正有负","未通过预筛","成立"):
        assert phrase in text
    assert rows[0]["status"] == "成立"


@pytest.mark.parametrize("ic,net,category", [(-.01,.1,"tradeoff"),(.01,.1,"both_up"),
                         (.01,0,"not_both_up"),(-.01,-.1,"not_both_up")])
def test_joint_direction(ic,net,category):
    assert assess(paired(ic,net),[])["category"] == category


@pytest.mark.parametrize("changes", [dict(journal_hashes=[]),dict(net_reason="缺失"),
                         dict(net_delta=.1),dict(net_return=[None,None]),dict(mode="archive")])
def test_incomplete_net_is_not_a_comparison(changes):
    assert assess(dict(paired(),**changes),[])["category"] == "missing_net"
    assert assess(None,[])["category"] == "incomplete"


def test_legacy_failure_uses_verified_debit_only(tmp_path):
    registry = tmp_path/"reg.jsonl"
    dt.register_hypothesis(dict(title="audit",hypothesis="audit",viewed_windows=["test"],
                          exploration_budget={"max_trials":1}), track="exploratory",
                          registry_path=str(registry),hyp_id="h")
    dt.consume_exploration_trial("h","one",registry_path=str(registry))
    folder=tmp_path/"one"
    folder.mkdir()
    for name in ("child_stdout.log","child_stderr.log"):
        (folder/name).touch()
    path=folder/"report_snapshot.json"
    path.write_text(json.dumps(dict(kind="prescreen",runId="one",hyp_id="h",status="failed",
                                   exitCode=1,error_class="WORKER_NONZERO_EXIT")))
    before=path.read_bytes()
    snap=json.loads(before)
    annotate_report(snap,folder,registry)
    assert snap["failure_trace"]["budget"]=="reserved"
    assert "无法确认根因" in snap["reason"]
    registry.write_bytes(registry.read_bytes().replace(b"audit",b"other"))
    annotate_report(snap,folder,registry)
    assert snap["failure_trace"]["budget"]=="unknown"
    assert path.read_bytes()==before
