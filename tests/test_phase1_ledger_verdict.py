"""阶段1 落账判定回归(方案 §2.2 三类状态 / §3.1 生成端判定优先)。

- 生成端预置 needs_revision 不得被 kind=status 派生降回草稿;
- 执行 success 只给研究草稿/预筛通过, 永不等于"正式有效"(验收4);
- 历史行同时携带 research_verdict / direction_check 两类字段。
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import workspace_server as ws  # noqa: E402
from certalpha import _paths  # noqa: E402


def _append_isolated(rec, td):
    """在临时 HISTORY/RUNS 上调用真实 _append_history, 返回最后一行。"""
    old_h, old_runs = ws.HISTORY_FILE, _paths.RUNS_DIR
    try:
        ws.HISTORY_FILE = Path(td) / "history.jsonl"
        _paths.RUNS_DIR = Path(td) / "runs"
        _paths.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        ws.ResearchRunner._append_history(None, rec)
        lines = ws.HISTORY_FILE.read_text(encoding="utf-8").splitlines()
        return json.loads(lines[-1])
    finally:
        ws.HISTORY_FILE, _paths.RUNS_DIR = old_h, old_runs


def _rec(kind, status, **extra):
    r = {"runId": "t_001", "kind": kind, "status": status,
         "startedAt": "2026-10-15 10:00:00", "finishedAt": "2026-10-15 10:00:01",
         "factor": {"id": "f1", "name": "T", "family": "reversal",
                    "expression": "rank(-((close/delay(close,1)-1)*volume))",
                    "mechanism": "overreaction", "hypothesis": "反转"}}
    r.update(extra)
    return r


def test_ai_generate_success_is_draft_not_verified():
    with tempfile.TemporaryDirectory() as td:
        row = _append_isolated(_rec("ai_generate", "success"), td)
    assert row["research_verdict"] == "draft"
    assert row["research_verdict_zh"] and "已核验" not in row["research_verdict_zh"]


def test_preset_conflict_never_downgraded_by_derivation():
    # 生成端(带经济机制上下文)判 conflict → 落账必须保持 needs_revision
    rec = _rec("ai_generate", "success",
               direction_check="conflict",
               research_verdict="needs_revision", research_verdict_zh="需修订",
               research_note="假设与公式方向冲突: ts_delta 正向 vs 反转声明")
    with tempfile.TemporaryDirectory() as td:
        row = _append_isolated(rec, td)
    assert row["research_verdict"] == "needs_revision"
    assert row["direction_check"] == "conflict"
    assert "方向冲突" in row.get("research_note", "")


def test_prescreen_success_not_formal_valid():
    # 验收4: 预筛通过不得显示为正式有效
    with tempfile.TemporaryDirectory() as td:
        row = _append_isolated(_rec("prescreen", "success"), td)
    assert row["research_verdict"] == "prescreen_passed"
    assert "未构成正式有效" in (row.get("research_note") or "")


def test_confirm_success_marks_oos_untested():
    with tempfile.TemporaryDirectory() as td:
        row = _append_isolated(_rec("confirm", "success"), td)
    assert row["research_verdict"] == "confirm_passed"


def test_execution_failure_has_no_research_verdict():
    with tempfile.TemporaryDirectory() as td:
        row = _append_isolated(_rec("prescreen", "failed"), td)
    assert row["research_verdict"] == "not_evaluated"


def test_stamp_respects_generation_preset():
    rec = _rec("ai_generate", "success",
               direction_check="conflict", research_verdict="needs_revision",
               research_verdict_zh="需修订", research_note="x")
    ws._stamp_research(rec)
    assert rec["research_verdict"] == "needs_revision"  # 不降回草稿


def test_stamp_derives_draft_for_ai_success():
    rec = _rec("ai_generate", "success")
    ws._stamp_research(rec)
    assert rec["research_verdict"] == "draft"
    assert rec.get("direction_check") in ("pass", "needs_human", "conflict")


def test_report_snapshot_carries_verdict_and_identity():
    # §2.2/§2.1: 导出报告与历史行同口径(判定 + AST 身份指纹)
    rec = _rec("prescreen", "success")
    rec.update(executionMode="离线内置演示", stdout="", stderr="", exitCode=0)
    ws._stamp_research(rec)
    with tempfile.TemporaryDirectory() as td:
        ws.ResearchRunner._snapshot_report(None, rec, Path(td))
        snap = json.loads((Path(td) / "report_snapshot.json")
                          .read_text(encoding="utf-8"))
    assert snap["research_verdict"] == "prescreen_passed"
    assert "未构成正式有效" in snap.get("research_note", "")
    assert snap.get("ast_hash") and len(snap["ast_hash"]) >= 16


def test_history_row_keeps_legacy_fields():
    # 三类状态是附加, 不得破坏旧行消费方(评估页/历史页读 reason/status)
    with tempfile.TemporaryDirectory() as td:
        row = _append_isolated(_rec("prescreen", "success"), td)
    for k in ("runId", "kind", "status", "reason", "factor", "metrics"):
        assert k in row, k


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

