"""严格状态机：执行失败不得与研究拒绝混同。"""
import pytest

from certalpha.status_model import (
    RESEARCH_VERDICTS,
    InvalidStateTransition,
    assemble_status,
    classify_execution_outcome,
    derive_research_verdict,
    initialize_run_state,
    transition_run_state,
)


def test_ai_generate_success_is_draft_not_research_pass():
    rv = derive_research_verdict({"kind": "ai_generate", "status": "success"})
    assert rv["verdict"] == "draft"
    assert "已生成" in rv["zh"] or "探索" in rv["zh"]


def test_prescreen_pass_is_not_formal_valid():
    rv = derive_research_verdict({"kind": "prescreen", "status": "success"})
    assert rv["verdict"] == "prescreen_passed"
    assert "未构成正式有效" in rv["note"]


def test_confirm_pass_marks_oos_untested():
    rv = derive_research_verdict({"kind": "confirm", "status": "success"})
    assert rv["verdict"] == "confirm_passed"
    assert "外样本" in rv["zh"] or "外样本" in rv["note"]


def test_execution_failure_has_no_research_verdict():
    rv = derive_research_verdict({"kind": "prescreen", "status": "failed"})
    assert rv["verdict"] == "not_evaluated"


def test_rejected_prescreen_verdict():
    rv = derive_research_verdict({"kind": "prescreen", "status": "rejected"})
    assert rv["verdict"] == "prescreen_rejected"


def test_all_verdicts_have_zh_labels():
    for v in RESEARCH_VERDICTS:
        rv = derive_research_verdict({"kind": "prescreen",
                                       "status": {"draft": "success",
                                                  "needs_revision": "needs_revision",
                                                  "not_evaluated": "queued"}.get(v, "zzz")})
        assert isinstance(rv["zh"], str) and rv["zh"]


def test_assemble_three_classes_coexist():
    s = assemble_status({"kind": "prescreen", "status": "success"},
                        evidence_state="locatable")
    assert s["execution"]["ok"] is True          # 执行成功
    assert s["research"]["verdict"] == "prescreen_passed"  # 研究判定另算
    assert s["evidence"]["state"] == "locatable"  # 证据状态第三类


def test_strict_happy_path_has_append_only_history():
    rec = {"kind": "prescreen", "status": "queued"}
    initialize_run_state(rec, at="2026-10-18T00:00:00Z")
    transition_run_state(rec, "running", event="worker_started",
                         at="2026-10-18T00:00:01Z")
    rec["status"] = "rejected"  # 经济拒绝，执行本身成功
    transition_run_state(rec, "succeeded", event="worker_finished",
                         evaluated=True, at="2026-10-18T00:00:02Z")
    assert rec["execution_state"] == "succeeded"
    assert rec["evaluated"] is True
    assert [e["seq"] for e in rec["state_history"]] == [0, 1, 2]
    assert [e["to"] for e in rec["state_history"]] == [
        "queued", "running", "succeeded"]
    assert derive_research_verdict(rec)["verdict"] == "prescreen_rejected"


def test_terminal_state_cannot_restart_or_be_overwritten():
    rec = {}
    initialize_run_state(rec)
    transition_run_state(rec, "running", event="start")
    transition_run_state(rec, "data_error", event="empty_data",
                         error_class="DATE_RANGE_EMPTY")
    with pytest.raises(InvalidStateTransition):
        transition_run_state(rec, "running", event="retry_in_place")
    with pytest.raises(InvalidStateTransition):
        transition_run_state(rec, "infra_error", event="second_finisher",
                             error_class="WORKER_EXCEPTION")


def test_illegal_skip_from_queued_to_terminal_is_rejected():
    rec = {}
    initialize_run_state(rec)
    with pytest.raises(InvalidStateTransition):
        transition_run_state(rec, "succeeded", event="skip_worker")


def test_error_terminal_requires_machine_readable_error_class():
    rec = {}
    initialize_run_state(rec)
    transition_run_state(rec, "running", event="start")
    with pytest.raises(ValueError, match="requires error_class"):
        transition_run_state(rec, "data_error", event="bad_data")


def test_economic_rejection_is_execution_success():
    out = classify_execution_outcome(
        legacy_status="rejected",
        result={"reason": "ICIR below threshold"})
    assert out.state == "succeeded"
    assert out.evaluated is True
    assert out.error_class == ""


@pytest.mark.parametrize(
    ("result", "state", "error_class"),
    [
        ({"execution_state": "data_error",
          "error_class": "DATE_RANGE_EMPTY", "evaluated": False},
         "data_error", "DATE_RANGE_EMPTY"),
        ({"execution_state": "static_check_failed",
          "error_class": "EXPRESSION_COMPILE_FAILED", "evaluated": False},
         "static_check_failed", "EXPRESSION_COMPILE_FAILED"),
    ],
)
def test_non_evaluated_failures_keep_search_labels_clean(result, state, error_class):
    out = classify_execution_outcome(legacy_status="not_evaluated", result=result)
    assert (out.state, out.error_class, out.evaluated) == (
        state, error_class, False)
    rv = derive_research_verdict({
        "kind": "prescreen", "status": "not_evaluated",
        "execution_state": state, "error_class": error_class,
        "evaluated": False,
    })
    assert rv["verdict"] == "not_evaluated"


def test_text_fallback_classifies_alignment_as_data_error():
    out = classify_execution_outcome(
        legacy_status="failed",
        result={"reason": "ValueError: 因子输出与面板日期无法对齐"})
    assert out.state == "data_error"
    assert out.error_class == "OUTPUT_ALIGNMENT_FAILED"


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

