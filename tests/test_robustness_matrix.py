from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from certalpha.robustness_matrix import (
    RobustnessProtocolError,
    build_report,
    load_protocol,
    public_summary,
    verify_report,
)


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _case(case_id: str, dimension: str, level: str, value: float = 0.05,
          *, baseline: bool = False, status: str = "passed") -> dict:
    return {
        "case_id": case_id, "dimension": dimension, "level": level,
        "is_baseline": baseline, "mean_rankic": value, "icir": value / 0.08,
        "net_return": value * 0.3, "turnover": 0.2,
        "passed": status, "failure_reasons": [] if status == "passed" else ["gate"],
    }


def _complete():
    levels = {
        "random_seed": ["42", "43", "44", "45"],
        "time_fold": ["fold1", "fold2", "fold3", "fold4"],
        "market_regime": ["up_or_calm", "down", "high_volatility"],
        "universe": ["primary", "large_cap", "mid_small"],
        "holding_period": ["1d", "5d", "10d"],
        "cost": ["base", "1.5x", "2.0x"],
        "missing_value_rule": ["drop", "causal_ffill_limited", "cross_section_median"],
        "winsorization": ["none", "quantile_1_99", "mad_3"],
        "neutralization": ["none", "industry", "industry_and_size"],
        "top_k": ["10", "20", "30", "50"],
        "capacity": ["10m", "50m", "100m", "500m"],
        "parameter_neighborhood": ["-20%", "-10%", "baseline", "+10%", "+20%"],
        "feature_family_ablation": ["baseline", "without_mom", "without_risk"],
    }
    rows = []
    seq = 0
    for dimension, values in levels.items():
        for level in values:
            seq += 1
            rows.append(_case(
                f"case_{seq}", dimension, level, 0.045 + (seq % 8) * 0.001,
                baseline=dimension == "random_seed" and level == "42"))
    scope = {
        "factor_id": "factor_a", "factor_ast_hash": _sha("factor_a"),
        "universe": "A500_PIT", "date_start": "2019-01-01", "date_end": "2023-08-07",
        "evaluation_protocol_id": "confirm-v1",
        "evaluation_protocol_sha256": _sha("eval"), "code_sha256": _sha("code"),
        "data_sha256": _sha("data"), "cost_protocol_sha256": _sha("cost"),
        "tradability_protocol_sha256": _sha("tradability"),
        "feature_families": ["mom", "risk"],
    }
    return rows, scope


def test_protocol_has_fourteen_dimensions_and_no_override():
    protocol = load_protocol()
    assert len(protocol["dimensions"]) == 14
    assert protocol["design"]["no_threshold_override"] is True
    assert protocol["web_display_contract"]["best_result_may_be_primary"] is False


def test_complete_matrix_passes_and_reports_worst_not_only_best():
    rows, scope = _complete()
    report = build_report(rows, scope=scope, evidence_mode="real_data")
    assert report["verdict"] == "passed"
    assert report["worst_time_fold"]["level"] in {"fold1", "fold2", "fold3", "fold4"}
    assert report["overall_failure_rate"] == 0
    assert len(report["dimension_coverage"]) == 14
    verification = verify_report(report)
    assert verification["eligible"] is False
    assert verification["checks"]["independent_source_and_run_verification"] is False
    assert verify_report(report, require_real_data=False)["eligible"] is True


def test_missing_dimension_is_insufficient_and_visible():
    rows, scope = _complete()
    rows = [x for x in rows if x["dimension"] != "capacity"]
    report = build_report(rows, scope=scope)
    assert report["verdict"] == "insufficient"
    assert "capacity" in report["incomplete_dimensions"]
    cap = next(x for x in report["dimension_coverage"] if x["dimension_id"] == "capacity")
    assert cap["complete"] is False
    assert cap["missing_levels"]


def test_negative_worst_fold_is_fatal_even_if_most_cases_pass():
    rows, scope = _complete()
    target = next(x for x in rows if x["dimension"] == "time_fold" and x["level"] == "fold4")
    target["mean_rankic"] = -0.001
    target["passed"] = "failed"
    target["failure_reasons"] = ["rankic_sign_flip"]
    report = build_report(rows, scope=scope)
    assert report["verdict"] == "failed"
    assert report["gate_checks"]["worst_time_fold_positive"] is False
    assert report["worst_time_fold"]["level"] == "fold4"


def test_not_evaluated_counts_in_failure_rate_and_sensitive_regions():
    rows, scope = _complete()
    target = next(x for x in rows if x["dimension"] == "cost" and x["level"] == "2.0x")
    target.update(passed="not_evaluated", mean_rankic=None, icir=None,
                  net_return=None, turnover=None,
                  failure_reasons=["missing_capacity_input"])
    report = build_report(rows, scope=scope)
    cost = next(x for x in report["dimension_summaries"] if x["dimension_id"] == "cost")
    assert cost["failure_rate"] == pytest.approx(1 / 3)
    assert cost["n_insufficient"] == 1
    assert cost["sensitive"] is True


def test_direction_instability_fails_pre_registered_gate():
    rows, scope = _complete()
    # More than 25% of finite cases flip sign while row-level gates report failure.
    for row in rows[:15]:
        row["mean_rankic"] = -abs(row["mean_rankic"])
        row["passed"] = "failed"
        row["failure_reasons"] = ["direction_flip"]
    report = build_report(rows, scope=scope)
    assert report["verdict"] == "failed"
    assert report["direction_consistency"] < 0.75
    assert report["gate_checks"]["direction_consistency"] is False


def test_public_payload_omits_best_case_and_marks_selftest_not_release_eligible():
    rows, scope = _complete()
    report = build_report(rows, scope=scope, evidence_mode="mechanism_selftest")
    summary = public_summary(report)
    assert "best_case_for_audit_only" not in summary
    assert summary["worst_time_fold"] is not None
    assert summary["release_eligible"] is False


def test_report_tamper_and_protocol_drift_fail_closed(tmp_path: Path):
    rows, scope = _complete()
    report = build_report(rows, scope=scope)
    tampered = deepcopy(report)
    tampered["overall_failure_rate"] = 0
    tampered["scope"]["factor_id"] = "changed"
    assert verify_report(tampered)["checks"]["report_hash_matches"] is False

    protocol = json.loads(Path(load_protocol()["_protocol_path"]).read_text(encoding="utf-8"))
    protocol["status"] = "draft"
    path = tmp_path / "draft.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(RobustnessProtocolError):
        load_protocol(path)


if __name__ == "__main__":
    rc = int(pytest.main([str(Path(__file__).resolve()), "-q"]))
    print(json.dumps({
        "passed": 8 if rc == 0 else 0, "total": 8, "skipped": 0,
        "status": "pass" if rc == 0 else "fail", "static_only": False,
    }, ensure_ascii=False))
    raise SystemExit(rc)

