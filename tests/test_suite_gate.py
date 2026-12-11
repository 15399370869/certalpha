"""Regression for release accounting. Import the runner without changing pytest cwd."""
from run_all import parse_summary


def test_partial_pytest_summaries_are_not_green():
    for line in ("2 passed, 1 skipped", "1 failed, 2 passed", "2 passed, 3 deselected",
                 "2 passed, 1 xfailed", "2 passed, 1 xpassed"):
        result = parse_summary(line + " in 0.01s")
        assert result["status"] != "pass" and result["total"] > result["passed"]
    assert parse_summary("2 passed, 1 warning in 0.1s")["total"] == 2
    assert parse_summary("no tests ran in 0.1s") is None


def test_legacy_partial_summary_preserved():
    assert parse_summary('{"passed":2,"total":3,"status":"partial","skipped":1}')["skipped"] == 1

def test_custom_partial_cannot_be_overridden_by_pytest_green():
    result = parse_summary('3 passed in 0.01s\n{"passed":3,"total":3,"status":"partial","static_only":true}')
    assert result["static_only"] and result["status"] != "pass"
