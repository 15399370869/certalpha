"""研究记忆隔离：实验条件齐全且明确属于探索段才可回流搜索。"""
import json
from pathlib import Path

from certalpha import _paths
from certalpha.kb_indexer import (build_profile, filter_profile_by_query,
                                  load_profile, render_profile_text, save_profile)
from certalpha.llm_adapter import HypothesisAgent, ScriptedClient


def _row(run_id, kind="prescreen", research_memory=None, reason="explore only"):
    row = {
        "runId": run_id, "kind": kind, "status": "rejected", "demo": False,
        "finishedAt": "2026-10-15 10:00:00",
        "factor": {"family": "reversal", "expression": "rank(close)"},
        "metrics": {"rankic": 0.01, "icir": 0.02, "turnover": 0.3,
                    "plat_total_ret": 0.25},
        "reason": reason, "protocol_name": "workspace_prescreen",
        "protocol_version": "v2.4", "protocol_hash": "protocol-hash",
    }
    if research_memory is not None:
        row["research_memory"] = research_memory
    return row


def _scope(metric_end="2022-12-30", **overrides):
    value = {"phase": "exploration", "metric_interval":
             {"start": "2020-01-02", "end": metric_end},
             "exploration_cutoff": "2023-08-31", "label_available": metric_end,
             "holdout_touched": False, "feedback_allowed": True}
    value.update(overrides)
    return value


def _snapshot(workspace: Path, run_id: str):
    run_dir = workspace / run_id
    run_dir.mkdir()
    (run_dir / "report_snapshot.json").write_text(json.dumps({
        "runId": run_id,
        "data": {"start": "2018-01-02", "end": "2026-08-24",
                 "universe": "hs300_snapshot", "source": "static"},
        "fingerprints": {"protocol": "protocol-hash", "code": "code-hash",
                         "data": "data-hash"},
    }), encoding="utf-8")


def test_only_scoped_exploration_observations_reach_generation(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    from iteration_fixture import snapshot
    current = snapshot("explore_ok")
    current["metrics"]["plat_total_ret"] = .25
    rows = [
        _row("final_secret", kind="confirm", research_memory=_scope(),
             reason="FINAL_TEST_FAILED"),
        _row("legacy_unknown"),
        _row("past_cutoff", research_memory=_scope(metric_end="2024-01-02")),
        _row("touched_holdout", research_memory=_scope(holdout_touched=True)),
    ]
    for row in rows:
        _snapshot(workspace, row["runId"])
    folder = workspace / current["runId"]
    folder.mkdir()
    (folder / "report_snapshot.json").write_text(json.dumps(current),encoding="utf8")
    rows.append(current)
    history = workspace / "history.jsonl"
    history.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    profile = build_profile(notes_dir=str(tmp_path), history_path=str(history))
    assert profile["schema_version"] == 3
    assert len(profile["general_rules"]) >= 4
    assert len(profile["experiment_observations"]) == 1
    assert len(profile["quarantined_observations"]) == 4
    observation = profile["experiment_observations"][0]
    assert observation["run_id"] == "explore_ok"
    assert observation["context"]["metric_end"] == "2022-02-04"
    assert "plat_total_ret" not in observation["metrics"]  # IC 区间不授权收益指标
    rendered = render_profile_text(filter_profile_by_query(profile, "反转"))
    assert "explore_ok" in rendered and "2022-01-03~2022-02-04" in rendered
    assert "hs300" in rendered and "workspace_prescreen_csmar v2.7" in rendered
    assert "final_secret" not in rendered and "FINAL_TEST_FAILED" not in rendered
    assert "legacy_unknown" not in rendered and "past_cutoff" not in rendered

    monkeypatch.setattr(_paths, "DATA_DIR", str(tmp_path))
    save_profile(profile)
    (tmp_path / "learning_final.md").write_text(
        "# 反转终审记录\nHOLDOUT_MAGIC 最终检验失败。\n" * 20,
        encoding="utf-8")
    (tmp_path / "reading_notes_paper.md").write_text(
        "# 反转文献笔记\n外部论文讨论了反转因子的行为解释。\n" * 20,
        encoding="utf-8")
    agent = HypothesisAgent(client=ScriptedClient([]), notes_dir=str(tmp_path))
    monkeypatch.setattr(agent, "_fetch_web_evidence", lambda query: [])
    prompt = agent.build_context([{"factor_id": "LEAKED_FINAL_ID",
                                   "reason_code": "FINAL_SECRET"}], query="反转")
    assert "explore_ok" in prompt
    assert "final_secret" not in prompt and "FINAL_TEST_FAILED" not in prompt
    assert "LEAKED_FINAL_ID" not in prompt and "FINAL_SECRET" not in prompt
    assert "HOLDOUT_MAGIC" not in prompt


def test_old_profile_cache_is_rejected(tmp_path):
    (tmp_path / "knowledge_profile.json").write_text(json.dumps({
        "families": {"reversal": {"pass_rate": 0.9}},
        "lessons": ["这个家族以后优先生成"],
    }), encoding="utf-8")
    assert load_profile(cache_dir=str(tmp_path)) is None


def test_archived_explicit_cost_is_preserved_but_cannot_authorize_new_feedback(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    row = _row("costed_explore", research_memory=_scope(
        cost_assumption={"buy_bps": 2.5, "sell_bps": 12.5}))
    _snapshot(workspace, row["runId"])
    history = workspace / "history.jsonl"
    history.write_text(json.dumps(row), encoding="utf-8")
    profile = build_profile(notes_dir=str(tmp_path), history_path=str(history))
    from certalpha.kb_indexer import _scope as read_scope, _snapshot as read_snapshot
    context, missing = read_scope(row,read_snapshot(row,history))
    assert not missing and context["cost_assumption"]["sell_bps"] == 12.5
    assert json.loads(history.read_text())["metrics"]["plat_total_ret"] == 0.25
    assert not profile["experiment_observations"]
    assert "版本未知" in profile["quarantined_observations"][0]["reason"]

if __name__ == "__main__":
    # run_all 直跑入口: pytest 执行 + 末行 JSON 汇总 {passed,total,status}
    import json as _json
    import sys as _sys

    import pytest as _pytest

    class _Counter:
        def __init__(self):
            self.total = 0
            self.passed = 0

        def pytest_collection_finish(self, session):
            self.total = len(session.items)

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed:
                self.passed += 1

    _c = _Counter()
    _rc = _pytest.main(
        [__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
        plugins=[_c],
    )
    _ok = int(_rc) == 0 and _c.total > 0 and _c.passed == _c.total
    print(_json.dumps({"passed": _c.passed, "total": _c.total,
                       "status": "pass" if _ok else "fail"}))
    _sys.exit(0 if _ok else 1)

