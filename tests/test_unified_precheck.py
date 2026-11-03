"""候选级唯一前置检查(方案 §5) — 单条/批量/聊天同规则, 批量不得绕过证据门。"""
from certalpha.unified_precheck import (_canonical_ast_hash, precheck,
                                        precheck_many)

EXPR = "rank(close)"
GATE_OK = {"allowed": True, "n_expired": 0}
GATE_STALE = {"allowed": False, "n_expired": 3, "reason": "证据过期, 须重新核验"}
AUTH = {"via": "test"}


def _hist(expr=EXPR, kind="prescreen", status="success", runid="r1"):
    return [{"kind": kind, "status": status, "runId": runid,
             "factor": {"expression": expr}}]


def test_confirm_without_authorization_rejected():
    r = precheck({"expression": EXPR}, "confirm", evidence_gate=GATE_OK)
    assert not r["allowed"] and r["status"] == "missing_authorization"


def test_stale_evidence_blocks_confirm():
    r = precheck({"expression": EXPR}, "confirm",
                 evidence_gate=GATE_STALE, authorization=AUTH)
    assert r["status"] == "evidence_stale"


def test_gate_error_fail_closed():
    r = precheck({"expression": EXPR}, "confirm",
                 evidence_gate={"n_expired": -1, "status": "gate_error"},
                 authorization=AUTH)
    assert r["status"] == "gate_error" and not r["allowed"]


def test_modified_candidate_loses_authorization():
    # §5.3: 修改候选后原授权作废(ast_hash 与当前公式指纹不一致)
    r = precheck({"expression": EXPR, "ast_hash": "deadbeef00000000"}, "confirm",
                 evidence_gate=GATE_OK, authorization=AUTH)
    assert r["status"] == "missing_authorization"
    assert "重新授权" in r["reason"]


def test_bound_identity_passes_when_hash_correct():
    h = _canonical_ast_hash(EXPR)
    r = precheck({"expression": EXPR, "ast_hash": h}, "confirm",
                 evidence_gate=GATE_OK, authorization=AUTH)
    assert r["allowed"], r


def test_duplicate_prior_success_blocks():
    r = precheck({"expression": EXPR}, "prescreen", history_rows=_hist())
    assert r["status"] == "duplicate" and not r["allowed"]


def test_prior_rejection_not_duplicate():
    # 先前拒绝的同表达式可以再跑(修订/重试), 只拦"已成功"的重复计算
    r = precheck({"expression": EXPR}, "prescreen",
                 history_rows=_hist(status="rejected"))
    assert r["allowed"], r


def test_direction_conflict_blocks_promotion():
    r = precheck({"expression": "rank(ts_delta(close,20))",
                  "mechanism": "反转效应", "hypothesis": "超跌反弹"},
                 "prescreen")
    assert r["status"] == "needs_revision" and not r["allowed"]


def test_direction_needs_human_allows_with_note():
    r = precheck({"expression": "rank(volume/ts_mean(volume,20))"}, "prescreen")
    assert r["allowed"]
    assert r["checks"]["direction"]["verdict"] == "needs_human"


def test_empty_expression_invalid_params():
    r = precheck({"expression": "   "}, "prescreen")
    assert r["status"] == "invalid_params"


def test_budget_exhausted_when_wired():
    r = precheck({"expression": EXPR}, "prescreen", budget_remaining=0)
    assert r["status"] == "budget_exhausted"
    r2 = precheck({"expression": EXPR}, "prescreen", budget_remaining=5)
    assert r2["allowed"]


def test_batch_parity_with_single():
    # §5 验收: 同一候选经单条与批量入口, 结果一致
    entries = [
        {"expression": EXPR},
        {"expression": "rank(ts_delta(close,20))",
         "mechanism": "反转效应", "hypothesis": "超跌反弹"},
        {"expression": EXPR, "ast_hash": "mismatch00000000"},
    ]
    many = precheck_many(entries, "prescreen")
    for i, e in enumerate(entries):
        single = precheck(e, "prescreen")
        assert many[i]["status"] == single["status"], (i, many[i], single)


def test_batch_intra_dedup():
    h = _canonical_ast_hash(EXPR)
    e1 = {"expression": EXPR, "ast_hash": h}
    e2 = {"expression": EXPR, "ast_hash": h}
    many = precheck_many([e1, e2], "prescreen")
    assert many[0]["allowed"] and many[0]["status"] == "queued"
    assert not many[1]["allowed"] and many[1]["status"] == "duplicate"


def test_batch_skipped_entry_has_status_and_reason():
    many = precheck_many([{"expression": ""}], "confirm", evidence_gate=GATE_OK,
                         authorization=AUTH)
    assert many[0]["status"] == "invalid_params" and many[0]["reason"]
    assert "expression" in many[0]["entry"]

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

