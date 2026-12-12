"""Exercise each exclusion through the actual offline prompt and case selector."""
from copy import deepcopy
import json

import pytest

from certalpha import _paths, kb_indexer as kb
from certalpha.branch_memory import iteration_references, scope_key, select_cases
from certalpha.llm_adapter import HypothesisAgent, ScriptedClient
from test_branch_feedback import experiment


CASES = ("unfinished", "evaluation_only", "snapshot_demo", "source_conflict",
         "unknown_label", "invalid_label")


def invalidate(case, row, snap):
    if case == "unfinished":
        row["evaluated"] = False
    elif case == "evaluation_only":
        row["evaluation_only"] = True
    elif case == "snapshot_demo":
        snap["demo"] = True
    elif case == "source_conflict":
        snap["data"]["source"] = "static"
    elif case == "unknown_label":
        for item in (row, snap):
            item["research_memory"].pop("label_available")
    elif case == "invalid_label":
        for item in (row, snap):
            item["research_memory"]["label_available"] = "2020-02-31"
    else:
        raise AssertionError(case)


def write_history(history, pairs):
    for row, snap in pairs:
        folder = history.parent / row["runId"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "report_snapshot.json").write_text(json.dumps(snap), encoding="utf8")
    history.write_text("".join(json.dumps(row) + "\n" for row, _ in pairs), encoding="utf8")


@pytest.fixture
def context(tmp_path, monkeypatch):
    monkeypatch.setattr(_paths, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(_paths, "RUNS_DIR", str(tmp_path))
    (tmp_path / "kb_corpus.json").write_text('{"dirs":[]}', encoding="utf8")
    history = tmp_path / "workspace" / "history.jsonl"
    agent = HypothesisAgent(client=ScriptedClient([]), notes_dir=str(tmp_path))
    monkeypatch.setattr(agent, "_fetch_web_evidence", lambda query: [])
    return history, agent


def pair(run_id, window):
    row = experiment(run_id, window)
    row["reason"] = "marker_" + run_id
    return row, deepcopy(row)


def verify_channels(history, agent, profile):
    key = scope_key("csmar", "hs300")
    prompt = agent.build_context([], query="反转")
    assert "知识库检索失败" not in prompt
    assert [x["run_id"] for x in profile["experiment_observations"]] == ["allowed_run"]
    assert [x["run_id"] for x in select_cases(profile, key, "2020-06-01")] == ["allowed_run"]
    assert [x["run_id"] for x in iteration_references(history, "csmar", "hs300")[0]] == ["allowed_run"]
    for text in (kb.render_profile_text(profile), prompt):
        assert "marker_allowed_run" in text
        assert "excluded_run" not in text


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("cached_first", [False, True], ids=["ingest", "after_cache"])
def test_excluded_at_all_three_boundaries(context, case, cached_first):
    history, agent = context
    good, bad = pair("allowed_run", 20), pair("excluded_run", 10)
    if cached_first:
        write_history(history, [good, bad])
        kb.save_profile(kb.build_profile(history_path=str(history)))
        assert "marker_excluded_run" in agent.build_context([], query="反转")
    invalidate(case, *bad)
    write_history(history, [good, bad])
    fresh = kb.build_profile(history_path=str(history))
    denial = dict(unfinished="NOT_EVALUATED", evaluation_only="EVALUATION_ONLY", snapshot_demo="DEMO",
                  source_conflict="INCONSISTENT_DATA_SCOPE", unknown_label="MISSING_LABEL_DATE",
                  invalid_label="INVALID_LABEL_DATE")
    assert [(x["run_id"], x["reason"]) for x in fresh["quarantined_observations"]] == [
        ("excluded_run", denial[case])]
    if not cached_first:
        kb.save_profile(fresh)
    verify_channels(history, agent, fresh)
    verify_channels(history, agent, kb.load_profile())


@pytest.mark.parametrize("where", ["top_level", "version", "duplicate", "failed", "date_type"])
def test_inconsistent_receipts_do_not_override_a_rejection(context, where):
    history, agent = context
    row, snap = pair("excluded_run", 10)
    pairs = [pair("allowed_run", 20), (row, snap)]
    if where == "top_level":
        row["data_source"] = "static"
    elif where == "version":
        row["data_hash"] = "different-from-snapshot"
    elif where == "duplicate":
        pairs.append((dict(row, evaluation_only=True), snap))
    elif where == "failed":
        snap["execution_state"] = "failed"
    elif where == "date_type":
        for item in (row, snap):
            item["research_memory"]["label_available"] = " 2020-05-12 "
    write_history(history, pairs)
    profile = kb.build_profile(history_path=str(history))
    kb.save_profile(profile)
    verify_channels(history, agent, profile)


@pytest.mark.parametrize("label", [None, "", "UNKNOWN", 20200512, "2020-05-00", "2020-04-30",
                                   "2020-05-13", "2020-06-05", "2020-05-12T09:00:00"])
def test_missing_or_impossible_maturity(context, label):
    history, agent = context
    bad = pair("excluded_run", 10)
    for item in bad:
        item["research_memory"]["label_available"] = label
    write_history(history, [pair("allowed_run", 20), bad])
    profile = kb.build_profile(history_path=history)
    kb.save_profile(profile)
    verify_channels(history, agent, profile)


def test_foreign_cache_and_missing_snapshot_are_not_authority(context, tmp_path):
    history, agent = context
    good = pair("allowed_run", 20)
    write_history(history, [good])
    profile = kb.build_profile(history_path=history)
    kb.save_profile(profile)
    assert "marker_allowed_run" in agent.build_context([], query="反转")
    other = tmp_path / "foreign" / "history.jsonl"
    write_history(other, [good])
    assert kb.load_profile(history_path=other) is None
    assert kb.load_profile(history_path=history)["experiment_observations"]
    (history.parent / "allowed_run" / "report_snapshot.json").write_text("{}", encoding="utf8")
    assert not kb.load_profile()["experiment_observations"]
    assert "marker_allowed_run" not in agent.build_context([], query="反转")
    kb.save_profile(dict(profile, schema_version=3))
    assert kb.load_profile() is None


@pytest.mark.parametrize("case", CASES)
def test_revoked_parent_cannot_reenter_via_child_receipt(context, case):
    from certalpha.branch_feedback import prepare, read_receipt, receipt
    history, _ = context
    parent = pair("excluded_run", 20)
    child = pair("allowed_run", 10)
    for item in child:
        item["factor"]["params"]["branch"] = dict(parent_run_id="excluded_run", criteria=[])
    write_history(history, [parent, child])
    plan = prepare(history, child[0]["factor"])
    child[1]["branch_feedback"] = receipt(plan, child[1], history.parent)
    write_history(history, [parent, child])
    assert read_receipt(history.parent, "allowed_run", "csmar", "hs300")["parent_id"] == "excluded_run"
    assert "branch_feedback" in json.dumps(iteration_references(history, "csmar", "hs300")[2])
    invalidate(case, *parent)
    write_history(history, [parent, child])
    _, _, preview = iteration_references(history, "csmar", "hs300")
    assert [item["run_id"] for item in preview["cases"]] == ["allowed_run"]
    assert "excluded_run" not in json.dumps(preview)
    assert prepare(history, child[0]["factor"])["baseline"] is None
    with pytest.raises(ValueError):
        read_receipt(history.parent, "allowed_run", "csmar", "hs300")



def test_parent_comparison_waits_for_both_labels(context):
    from certalpha.branch_feedback import prepare, receipt
    history, _ = context
    parent = pair("later_run", 20)
    child = pair("earlier_run", 10)
    for item in child:
        item["research_memory"]["label_available"] = "2020-05-08"
        item["factor"]["params"]["branch"] = dict(parent_run_id="later_run", criteria=[])
    write_history(history, [parent, child])
    plan = prepare(history, child[0]["factor"])
    child[1]["branch_feedback"] = receipt(plan, child[1], history.parent)
    write_history(history, [parent, child])
    early = iteration_references(history, "csmar", "hs300", asof="2020-05-08")[2]
    assert "earlier_run" in json.dumps(early) and "later_run" not in json.dumps(early)
    mature = iteration_references(history, "csmar", "hs300", asof="2020-05-12")[2]
    assert "branch_feedback" in json.dumps(mature)
