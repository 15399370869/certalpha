from __future__ import annotations

import hashlib

import pytest

from certalpha.run_identity import (legacy_trial_id, make_run_identity,
                                    validate_run_identity)


def test_all_identity_namespaces_have_explicit_semantics() -> None:
    protocol = {"models": ["ridge"], "seed": 7}
    one = make_run_identity(protocol, run_id="run-aaaaaaaa", directory_id="batch-dir-01")
    two = make_run_identity(protocol, run_id="run-bbbbbbbb", directory_id="batch-dir-01")
    assert one.protocol_sha256 == two.protocol_sha256
    assert one.protocol_short_id == one.protocol_sha256[:12]
    assert one.run_id != two.run_id
    assert one.directory_id == "batch-dir-01"
    assert one.legacy_trial_id == hashlib.sha256(
        one.protocol_sha256.encode("utf-8")).hexdigest()[:12]
    assert one.legacy_trial_id == legacy_trial_id(one.protocol_sha256)


def test_validation_rejects_semantic_aliasing_and_bad_derivation() -> None:
    obj = make_run_identity({"x": 1}, run_id="run-aaaaaaaa")
    bad = obj.to_dict()
    bad["protocol_short_id"] = "0" * 12
    with pytest.raises(ValueError, match="protocol_short_id"):
        validate_run_identity(bad)
    bad = obj.to_dict()
    bad["run_id"] = bad["directory_id"]
    with pytest.raises(ValueError, match="independent"):
        validate_run_identity(bad)


if __name__ == "__main__":
    class _Counter:
        def __init__(self):
            self.passed = self.total = self.skipped = 0
        def pytest_runtest_logreport(self, report):
            if report.when == "call":
                self.total += 1
                self.passed += int(report.passed)
            if report.when == "setup" and report.skipped:
                self.skipped += 1
    counter = _Counter()
    _rc = pytest.main([__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
                      plugins=[counter])
    import json as _json
    print(_json.dumps({
        "passed": counter.passed, "total": counter.total,
        "skipped": counter.skipped, "static_only": False,
        "status": "pass" if (_rc == 0 and counter.passed == counter.total
                             and counter.skipped == 0) else "fail"}))
    raise SystemExit(0 if _rc == 0 and counter.skipped == 0 else 1)
