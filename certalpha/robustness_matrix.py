"""Pre-registered robustness matrix aggregation and release gate.

This module does not run models itself.  It consumes append-only case rows
produced by the frozen evaluator and answers a narrower, auditable question:
were all required perturbations run, and what are the worst fold, failure
rate, direction consistency and sensitive regions?  The best case is retained
for audit but is never the primary web result.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL_PATH = (
    REPO_ROOT / "profiles" / "pku_certalpha" /
    "robustness_matrix_protocol_v1.json"
)


class RobustnessProtocolError(ValueError):
    pass


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_protocol(path: str | Path = DEFAULT_PROTOCOL_PATH) -> dict[str, Any]:
    p = Path(path)
    raw = p.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("status") != "registered":
        raise RobustnessProtocolError("robustness protocol is not registered")
    if doc.get("design", {}).get("no_threshold_override") is not True:
        raise RobustnessProtocolError("runtime threshold override must be forbidden")
    dims = doc.get("dimensions", [])
    ids = [x.get("dimension_id") for x in dims]
    if len(ids) != 14 or len(ids) != len(set(ids)):
        raise RobustnessProtocolError("exactly 14 unique dimensions are required")
    doc["_protocol_sha256"] = _sha256_bytes(raw)
    doc["_protocol_path"] = str(p.resolve())
    return doc


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _normalize_row(raw: Mapping[str, Any], required: list[str],
                   dimensions: set[str]) -> dict[str, Any]:
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"robustness row missing fields {missing}")
    row = dict(raw)
    if not str(row["case_id"]).strip():
        raise ValueError("case_id must be non-empty")
    if row["dimension"] not in dimensions - {"direction_stability"}:
        raise ValueError(f"unknown or derived-only dimension: {row['dimension']!r}")
    row["level"] = str(row["level"])
    row["is_baseline"] = bool(row["is_baseline"])
    if isinstance(row["passed"], bool):
        row["status"] = "passed" if row["passed"] else "failed"
    else:
        row["status"] = str(row["passed"])
        row["passed"] = row["status"] == "passed"
    if row["status"] not in {"passed", "failed", "insufficient", "not_evaluated"}:
        raise ValueError(f"invalid row status {row['status']!r}")
    reasons = row.get("failure_reasons")
    if not isinstance(reasons, list):
        raise ValueError("failure_reasons must be a list")
    row["failure_reasons"] = [str(x) for x in reasons]
    for metric in ("mean_rankic", "icir", "net_return", "turnover"):
        row[metric] = _finite_number(row.get(metric))
        if row[metric] is None and row["status"] == "passed":
            row["status"] = "insufficient"
            row["passed"] = False
            row["failure_reasons"].append(f"missing_or_invalid_{metric}")
    return row


def _required_levels(dimension: Mapping[str, Any],
                     scope: Mapping[str, Any]) -> set[str]:
    did = dimension["dimension_id"]
    if did == "feature_family_ablation":
        families = [str(x) for x in scope.get("feature_families", [])]
        return {"baseline", *(f"without_{name}" for name in families)}
    return {str(x) for x in dimension.get("required_levels", [])}


def _scope_missing(scope: Mapping[str, Any], protocol: Mapping[str, Any]) -> list[str]:
    missing = [key for key in protocol["required_scope"] if not scope.get(key)]
    for key in ("factor_ast_hash", "evaluation_protocol_sha256", "code_sha256",
                "data_sha256", "cost_protocol_sha256", "tradability_protocol_sha256"):
        value = str(scope.get(key, ""))
        if value and (len(value) != 64 or
                      any(c not in "0123456789abcdef" for c in value.lower())):
            missing.append(f"{key}:invalid_sha256")
    if not scope.get("feature_families"):
        missing.append("feature_families")
    return sorted(set(missing))


def _case_ref(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "case_id": row["case_id"], "dimension": row["dimension"],
        "level": row["level"], "mean_rankic": row["mean_rankic"],
        "icir": row["icir"], "net_return": row["net_return"],
        "turnover": row["turnover"], "status": row["status"],
        "failure_reasons": row["failure_reasons"],
    }


def build_report(
    rows: Iterable[Mapping[str, Any]],
    *,
    scope: Mapping[str, Any],
    evidence_mode: str = "real_data",
    protocol_path: str | Path = DEFAULT_PROTOCOL_PATH,
) -> dict[str, Any]:
    """Aggregate frozen-evaluator rows under the registered 14-dimension gate."""
    protocol = load_protocol(protocol_path)
    dimensions = {x["dimension_id"]: x for x in protocol["dimensions"]}
    required = list(protocol["row_contract"]["required"])
    normalized = [_normalize_row(x, required, set(dimensions)) for x in rows]
    case_ids = [x["case_id"] for x in normalized]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("case_id values must be unique; repeated results cannot be hidden")

    coverage: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    gates = protocol["pre_registered_gates"]
    for did, dim in dimensions.items():
        if did == "direction_stability":
            continue
        dim_rows = [x for x in normalized if x["dimension"] == did]
        observed = {x["level"] for x in dim_rows}
        required_levels = _required_levels(dim, scope)
        min_levels = int(dim["minimum_distinct_levels"])
        missing_levels = sorted(required_levels - observed)
        complete = len(observed) >= min_levels and not missing_levels
        coverage.append({
            "dimension_id": did, "label": dim["label"],
            "complete": complete, "observed_levels": sorted(observed),
            "required_levels": sorted(required_levels),
            "missing_levels": missing_levels,
            "minimum_distinct_levels": min_levels,
        })
        failures = [x for x in dim_rows if x["status"] != "passed"]
        evaluated = [x for x in dim_rows if x["mean_rankic"] is not None]
        fail_rate = len(failures) / len(dim_rows) if dim_rows else 1.0
        worst = min(evaluated, key=lambda x: x["mean_rankic"]) if evaluated else None
        best = max(evaluated, key=lambda x: x["mean_rankic"]) if evaluated else None
        metric_range = ((best["mean_rankic"] - worst["mean_rankic"])
                        if best and worst else None)
        sensitive = bool(
            fail_rate > float(gates["sensitive_failure_rate"])
            or (metric_range is not None and
                metric_range > float(gates["sensitive_primary_metric_range"]))
        )
        summaries.append({
            "dimension_id": did, "label": dim["label"],
            "n_cases": len(dim_rows), "n_failed": len(failures),
            "n_insufficient": sum(x["status"] in {"insufficient", "not_evaluated"}
                                  for x in dim_rows),
            "failure_rate": fail_rate,
            "worst_case": _case_ref(worst) if worst else None,
            "best_case_for_audit_only": _case_ref(best) if best else None,
            "primary_metric_range": metric_range,
            "sensitive": sensitive,
            "sensitivity_reasons": [
                *( ["存在失败或未评价案例"] if fail_rate > 0 else [] ),
                *( [f"RankIC跨度>{gates['sensitive_primary_metric_range']}"]
                   if metric_range is not None and metric_range >
                   float(gates["sensitive_primary_metric_range"]) else [] ),
            ],
        })

    # Direction is derived from every finite RankIC; it cannot be selected
    # independently per slice after results are known.
    directional = [x for x in normalized if x["mean_rankic"] is not None]
    positive = sum(x["mean_rankic"] > 0 for x in directional)
    direction_consistency = positive / len(directional) if directional else 0.0
    direction_complete = all(any(x["dimension"] == did for x in normalized)
                             for did in ("time_fold", "market_regime", "universe",
                                         "parameter_neighborhood"))
    coverage.append({
        "dimension_id": "direction_stability", "label": "方向稳定性",
        "complete": direction_complete and len(directional) >= 4,
        "observed_levels": ["fold", "regime", "universe", "perturbation"]
            if direction_complete else [],
        "required_levels": ["fold", "regime", "universe", "perturbation"],
        "missing_levels": ([] if direction_complete else
                           [did for did in ("fold", "regime", "universe", "perturbation")]),
        "minimum_distinct_levels": 4,
    })
    direction_worst = (_case_ref(min(directional, key=lambda x: x["mean_rankic"]))
                       if directional else None)
    if direction_worst:
        direction_worst["level"] = (
            f"{direction_worst['dimension']} / {direction_worst['level']}")
    summaries.append({
        "dimension_id": "direction_stability", "label": "方向稳定性",
        "n_cases": len(directional), "n_failed": len(directional) - positive,
        "n_insufficient": len(normalized) - len(directional),
        "failure_rate": 1.0 - direction_consistency,
        "direction_consistency": direction_consistency,
        "sign_flip_count": len(directional) - positive,
        "sensitive": direction_consistency < float(gates["direction_consistency_min"]),
        "sensitivity_reasons": (["方向一致率低于预注册阈值"]
                                if direction_consistency <
                                float(gates["direction_consistency_min"]) else []),
        "worst_case": direction_worst,
        "best_case_for_audit_only": None,
        "primary_metric_range": None,
    })

    non_baseline_rows = [x for x in normalized if not x["is_baseline"]] or normalized
    failures = [x for x in non_baseline_rows if x["status"] != "passed"]
    overall_failure_rate = (len(failures) / len(non_baseline_rows)
                            if non_baseline_rows else 1.0)
    fold_rows = [x for x in normalized if x["dimension"] == "time_fold"
                 and x["mean_rankic"] is not None]
    worst_fold = min(fold_rows, key=lambda x: x["mean_rankic"]) if fold_rows else None
    best = max(directional, key=lambda x: x["mean_rankic"]) if directional else None
    sensitive_regions = sorted(
        [x for x in summaries if x["sensitive"]],
        key=lambda x: (-float(x["failure_rate"]), x["label"]))

    scope_missing = _scope_missing(scope, protocol)
    incomplete_dimensions = [x["dimension_id"] for x in coverage if not x["complete"]]
    baseline_count = sum(x["is_baseline"] for x in normalized)
    gate_checks = {
        "scope_complete": not scope_missing,
        "all_dimensions_complete": not incomplete_dimensions,
        "exactly_one_baseline": baseline_count == 1,
        "overall_failure_rate": overall_failure_rate <= float(
            gates["overall_failure_rate_max"]),
        "per_dimension_failure_rate": all(
            float(x["failure_rate"]) <= float(gates["per_dimension_failure_rate_max"])
            for x in summaries if int(x["n_cases"]) > 0),
        "worst_time_fold_positive": bool(
            worst_fold and worst_fold["mean_rankic"] >
            float(gates["worst_time_fold_rankic_strictly_above"])),
        "direction_consistency": direction_consistency >= float(
            gates["direction_consistency_min"]),
    }
    observed_failure = any(not gate_checks[x] for x in (
        "overall_failure_rate", "per_dimension_failure_rate",
        "worst_time_fold_positive", "direction_consistency"))
    incomplete = any(not gate_checks[x] for x in (
        "scope_complete", "all_dimensions_complete", "exactly_one_baseline"))
    if observed_failure:
        verdict = "failed"
    elif incomplete:
        verdict = "insufficient"
    else:
        verdict = "passed"

    report: dict[str, Any] = {
        "schema_version": "robustness-matrix-report-v1",
        "protocol_id": protocol["protocol_id"],
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol["_protocol_sha256"],
        "protocol_path": protocol["_protocol_path"],
        "evidence_mode": evidence_mode,
        "claim_boundary": protocol["claim_boundary"],
        "scope": dict(scope), "scope_missing": scope_missing,
        "verdict": verdict, "gate_checks": gate_checks,
        "baseline_case_count": baseline_count,
        "n_cases": len(normalized),
        "n_failed_or_incomplete_cases": len(failures),
        "overall_failure_rate": overall_failure_rate,
        "direction_consistency": direction_consistency,
        "worst_time_fold": _case_ref(worst_fold) if worst_fold else None,
        "best_case_for_audit_only": _case_ref(best) if best else None,
        "dimension_coverage": coverage,
        "incomplete_dimensions": incomplete_dimensions,
        "dimension_summaries": summaries,
        "sensitive_regions": sensitive_regions,
        "all_case_rows": normalized,
        "display_contract": protocol["web_display_contract"],
        "report_sha256": None,
    }
    report["report_sha256"] = _sha256_bytes(_stable_json(report).encode("utf-8"))
    return report


def verify_report(report: Mapping[str, Any], *, require_real_data: bool = True) -> dict[str, Any]:
    protocol = load_protocol()
    unsigned = dict(report)
    claimed = str(unsigned.get("report_sha256", ""))
    unsigned["report_sha256"] = None
    actual = _sha256_bytes(_stable_json(unsigned).encode("utf-8"))
    checks = {
        "report_hash_matches": bool(claimed and claimed == actual),
        "protocol_hash_matches": report.get("protocol_sha256") ==
            protocol["_protocol_sha256"],
        "verdict_passed": report.get("verdict") == "passed",
        "real_data_evidence": (report.get("evidence_mode") == "real_data"
                               if require_real_data else True),
        "scope_complete": not report.get("scope_missing"),
        "all_dimensions_complete": not report.get("incomplete_dimensions"),
        # Input rows and evidence_mode are caller supplied; their hashes cannot
        # prove that production evaluation used authentic market data.
        "independent_source_and_run_verification": not require_real_data,
    }
    return {"eligible": all(checks.values()), "checks": checks,
            "verification_limit": "Real-data release is blocked pending independent verification of data provenance and evaluation runs.",
            "actual_report_sha256": actual,
            "claimed_report_sha256": claimed}


def public_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Stable, no-cherry-picking payload for the web application."""
    verification = verify_report(report, require_real_data=True)
    return {
        "available": True,
        "verdict": report.get("verdict"),
        "release_eligible": verification["eligible"],
        "evidence_mode": report.get("evidence_mode"),
        "factor_id": report.get("scope", {}).get("factor_id"),
        "claim_boundary": report.get("claim_boundary"),
        "n_cases": report.get("n_cases", 0),
        "overall_failure_rate": report.get("overall_failure_rate"),
        "direction_consistency": report.get("direction_consistency"),
        "worst_time_fold": report.get("worst_time_fold"),
        "sensitive_regions": report.get("sensitive_regions", []),
        "dimension_summaries": report.get("dimension_summaries", []),
        "dimension_coverage": report.get("dimension_coverage", []),
        "incomplete_dimensions": report.get("incomplete_dimensions", []),
        "protocol_id": report.get("protocol_id"),
        "protocol_version": report.get("protocol_version"),
        "protocol_sha256": report.get("protocol_sha256"),
        "report_sha256": report.get("report_sha256"),
        "display_contract": report.get("display_contract", {}),
    }


def load_latest_report(root: str | Path) -> dict[str, Any] | None:
    candidates = sorted(Path(root).glob("**/robustness_matrix_report.json"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    for path in candidates:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            if verify_report(report, require_real_data=False)["checks"]["report_hash_matches"]:
                return report
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return None

