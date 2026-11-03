from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from certalpha.negative_controls import (
    NegativeControlProtocolError,
    _bh_adjust,
    finalize_report,
    load_protocol,
    run_suite,
    verify_report,
)


def _inputs(n_dates: int = 320, n_stocks: int = 80):
    rng = np.random.default_rng(20261020)
    dates = pd.bdate_range("2020-01-02", periods=n_dates)
    stocks = pd.Index([f"S{i:03d}" for i in range(n_stocks)], name="code")
    shocks = rng.normal(0.0002, 0.018, size=(n_dates, n_stocks))
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(shocks, axis=0)),
                         index=dates, columns=stocks)
    factor = close.pct_change(5)
    label = close.shift(-1).div(close).sub(1.0)
    groups = np.array([f"I{i % 5}" for i in range(n_stocks)], dtype=object)
    industry = pd.DataFrame(np.tile(groups, (n_dates, 1)),
                            index=dates, columns=stocks)
    scope = {
        "universe": "synthetic",
        "date_start": str(dates.min().date()),
        "date_end": str(dates.max().date()),
        "evaluation_protocol_id": "test-v1",
        "evaluation_protocol_sha256": hashlib.sha256(b"eval").hexdigest(),
        "code_sha256": hashlib.sha256(b"code").hexdigest(),
        "data_sha256": hashlib.sha256(b"data").hexdigest(),
    }
    evidence = {control: {"detected": True, "stopped_before_evaluation": True}
                for control in ("future_label_isolation", "known_leak_factor",
                                "data_column_misalignment", "lead_one_day")}
    return factor, label, industry, scope, evidence


def test_registered_protocol_contains_every_requested_control_and_is_frozen():
    loaded = load_protocol()
    ids = {x["control_id"] for x in loaded.document["controls"]}
    assert len(loaded.sha256) == 64
    assert len(ids) == 13  # delay and lead are independent gates
    assert loaded.document["overall_gate"]["threshold_override"] == "forbidden"
    assert {"label_time_permutation", "ticker_permutation", "constant_factor",
            "known_leak_factor", "delay_one_day", "lead_one_day"} <= ids


def test_unregistered_protocol_and_control_drift_fail_closed(tmp_path: Path):
    doc = json.loads(Path(load_protocol().path).read_text(encoding="utf-8"))
    doc["status"] = "draft"
    p = tmp_path / "draft.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(NegativeControlProtocolError):
        load_protocol(p)
    doc["status"] = "registered"
    doc["controls"].pop()
    p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(NegativeControlProtocolError):
        load_protocol(p)


def test_complete_suite_passes_and_has_one_result_per_control():
    factor, label, industry, scope, evidence = _inputs()
    report = finalize_report(run_suite(
        factor, label, scope=scope, industry=industry,
        industry_neutralization_enabled=True,
        detection_evidence=evidence, delay_lookahead=False,
        evidence_mode="real_data"))
    assert report["verdict"] == "passed"
    assert len(report["results"]) == 13
    assert {x["control_id"] for x in report["results"]} == {
        x["control_id"] for x in load_protocol().document["controls"]}
    verification = verify_report(report)
    assert verification["eligible"] is False
    assert verification["checks"]["independent_source_and_guard_verification"] is False
    assert verify_report(report, require_real_data=False)["eligible"] is True


def test_missing_industry_and_guard_evidence_are_insufficient_not_passed():
    factor, label, _, scope, _ = _inputs()
    report = run_suite(factor, label, scope=scope, industry=None,
                       industry_neutralization_enabled=False,
                       detection_evidence={}, delay_lookahead=None)
    assert report["verdict"] == "insufficient"
    assert "industry_dummy_placebo" in report["insufficient_controls"]
    assert "future_label_isolation" in report["insufficient_controls"]
    assert "delay_one_day" in report["insufficient_controls"]


def test_undetected_leak_is_fatal_even_when_other_controls_pass():
    factor, label, industry, scope, evidence = _inputs()
    evidence["known_leak_factor"] = {
        "detected": False, "stopped_before_evaluation": False}
    report = run_suite(
        factor, label, scope=scope, industry=industry,
        industry_neutralization_enabled=True,
        detection_evidence=evidence, delay_lookahead=False)
    assert report["verdict"] == "failed"
    assert "known_leak_factor" in report["failed_controls"]


def test_axis_mismatch_is_not_silently_aligned():
    factor, label, industry, scope, evidence = _inputs()
    bad = label[label.columns[::-1]]
    with pytest.raises(ValueError, match="instrument axes"):
        run_suite(factor, bad, scope=scope, industry=industry,
                  industry_neutralization_enabled=True,
                  detection_evidence=evidence, delay_lookahead=False)


def test_mechanism_selftest_cannot_be_release_evidence():
    factor, label, industry, scope, evidence = _inputs()
    report = finalize_report(run_suite(
        factor, label, scope=scope, industry=industry,
        industry_neutralization_enabled=True,
        detection_evidence=evidence, delay_lookahead=False,
        evidence_mode="mechanism_selftest"))
    check = verify_report(report, require_real_data=True)
    assert check["checks"]["real_data_evidence"] is False
    assert check["eligible"] is False


def test_report_tampering_and_bh_adjustment_are_detected():
    factor, label, industry, scope, evidence = _inputs()
    report = finalize_report(run_suite(
        factor, label, scope=scope, industry=industry,
        industry_neutralization_enabled=True,
        detection_evidence=evidence, delay_lookahead=False,
        evidence_mode="real_data"))
    report["scope"] = dict(report["scope"], universe="tampered")
    assert verify_report(report)["checks"]["report_hash_matches"] is False
    q = _bh_adjust([0.01, 0.04, 0.20, 0.002])
    assert len(q) == 4
    assert all(0 <= x <= 1 for x in q)
    assert q[3] <= q[0] <= q[1] <= q[2]


if __name__ == "__main__":
    rc = int(pytest.main([str(Path(__file__).resolve()), "-q"]))
    print(json.dumps({
        "passed": 8 if rc == 0 else 0,
        "total": 8,
        "skipped": 0,
        "status": "pass" if rc == 0 else "fail",
        "static_only": False,
    }, ensure_ascii=False))
    raise SystemExit(rc)

