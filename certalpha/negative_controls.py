"""Pre-registered negative controls and placebo tests for factor research.

The important distinction in this module is between four different questions:

* null/placebo controls: did a signal with the economic relation destroyed get
  promoted as alpha?
* adversarial controls: did a deliberately leaked or misaligned signal reach
  the economic evaluator at all?
* metamorphic controls: does the evaluator preserve mathematical invariants?
* causal sensitivity: is a legal one-day delay still causal, and does its
  performance change enough to require review?

Thresholds are read exclusively from the registered JSON protocol.  Callers
cannot override them.  A mechanism self-test proves only that the machinery is
wired; a release gate requires a report bound to real data and the production
evaluation protocol.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy import stats


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL_PATH = (
    REPO_ROOT / "profiles" / "pku_certalpha" /
    "negative_control_protocol_v1.json"
)


class NegativeControlProtocolError(ValueError):
    """The registered protocol or a run binding is invalid."""


@dataclass(frozen=True)
class LoadedProtocol:
    document: Mapping[str, Any]
    sha256: str
    path: str


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_protocol(path: str | Path = DEFAULT_PROTOCOL_PATH) -> LoadedProtocol:
    p = Path(path)
    raw = p.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("status") != "registered":
        raise NegativeControlProtocolError(
            f"negative-control protocol is not registered: {doc.get('status')!r}")
    if doc.get("overall_gate", {}).get("threshold_override") != "forbidden":
        raise NegativeControlProtocolError("threshold overrides must be forbidden")
    controls = doc.get("controls", [])
    ids = [x.get("control_id") for x in controls]
    if len(ids) != len(set(ids)) or any(not x for x in ids):
        raise NegativeControlProtocolError("control ids must be unique and non-empty")
    required = {
        "label_time_permutation", "ticker_permutation",
        "cross_section_random", "time_series_random",
        "future_label_isolation", "constant_factor",
        "monotonic_transform_equivalence", "sign_flip",
        "industry_dummy_placebo", "known_leak_factor",
        "data_column_misalignment", "delay_one_day", "lead_one_day",
    }
    if set(ids) != required:
        raise NegativeControlProtocolError(
            f"registered control set mismatch: missing={sorted(required-set(ids))} "
            f"extra={sorted(set(ids)-required)}")
    return LoadedProtocol(doc, _sha256_bytes(raw), str(p.resolve()))


def _validate_axes(factor: pd.DataFrame, label: pd.DataFrame) -> None:
    if not isinstance(factor, pd.DataFrame) or not isinstance(label, pd.DataFrame):
        raise TypeError("factor and label must be pandas.DataFrame")
    if factor.index.has_duplicates or factor.columns.has_duplicates:
        raise ValueError("factor axes contain duplicates")
    if label.index.has_duplicates or label.columns.has_duplicates:
        raise ValueError("label axes contain duplicates")
    if not factor.index.equals(label.index):
        raise ValueError("factor and label date axes must match exactly")
    if not factor.columns.equals(label.columns):
        raise ValueError("factor and label instrument axes must match exactly, including order")
    if not factor.index.is_monotonic_increasing:
        raise ValueError("date axis must be increasing")


def _daily_rank_ic(factor: pd.DataFrame, label: pd.DataFrame,
                   min_cross_section: int) -> pd.Series:
    _validate_axes(factor, label)
    # Vectorized row-wise Spearman correlation.  Ranking is performed after
    # masking values that are missing on either side, matching pairwise daily
    # evaluation without the cost of a Python loop over every date/control.
    xa = factor.to_numpy(dtype=float)
    ya = label.to_numpy(dtype=float)
    valid = np.isfinite(xa) & np.isfinite(ya)
    x_masked = pd.DataFrame(np.where(valid, xa, np.nan), index=factor.index,
                            columns=factor.columns)
    y_masked = pd.DataFrame(np.where(valid, ya, np.nan), index=label.index,
                            columns=label.columns)
    xr = x_masked.rank(axis=1, method="average").to_numpy(dtype=float)
    yr = y_masked.rank(axis=1, method="average").to_numpy(dtype=float)
    n = valid.sum(axis=1)
    denom_n = np.maximum(n, 1)[:, None]
    xm = np.nansum(xr, axis=1)[:, None] / denom_n
    ym = np.nansum(yr, axis=1)[:, None] / denom_n
    dx = np.where(valid, xr - xm, 0.0)
    dy = np.where(valid, yr - ym, 0.0)
    denom = np.sqrt(np.sum(dx * dx, axis=1) * np.sum(dy * dy, axis=1))
    corr = np.divide(np.sum(dx * dy, axis=1), denom,
                     out=np.full(len(factor), np.nan), where=denom > 0)
    keep = (n >= int(min_cross_section)) & np.isfinite(corr)
    return pd.Series(corr[keep], index=factor.index[keep], dtype=float,
                     name="rank_ic")


def _rank_ic_metrics(factor: pd.DataFrame, label: pd.DataFrame,
                     min_cross_section: int) -> dict[str, Any]:
    ic = _daily_rank_ic(factor, label, min_cross_section)
    n = int(len(ic))
    mean = float(ic.mean()) if n else None
    std = float(ic.std(ddof=1)) if n > 1 else None
    if n > 1 and std is not None and std > 0:
        t_stat = mean / (std / math.sqrt(n))
        p_greater = float(stats.t.sf(t_stat, n - 1))
        icir = mean / std
    else:
        t_stat, p_greater, icir = None, None, None
    finite = np.isfinite(factor.to_numpy(dtype=float))
    return {
        "n_valid_days": n,
        "mean_rankic": mean,
        "rankic_std": std,
        "icir": float(icir) if icir is not None else None,
        "t_stat": float(t_stat) if t_stat is not None else None,
        "one_sided_p": p_greater,
        "coverage": float(finite.mean()) if finite.size else 0.0,
    }


def _block_permute_rows(frame: pd.DataFrame, block: int,
                        rng: np.random.Generator) -> pd.DataFrame:
    pieces = [frame.iloc[i:i + block].to_numpy(copy=True)
              for i in range(0, len(frame), block)]
    order = rng.permutation(len(pieces))
    values = np.concatenate([pieces[int(i)] for i in order], axis=0)
    return pd.DataFrame(values, index=frame.index, columns=frame.columns)


def _permute_tickers_by_date(frame: pd.DataFrame,
                             rng: np.random.Generator) -> pd.DataFrame:
    values = frame.to_numpy(copy=True)
    for i in range(values.shape[0]):
        values[i] = values[i, rng.permutation(values.shape[1])]
    return pd.DataFrame(values, index=frame.index, columns=frame.columns)


def _cross_section_random(template: pd.DataFrame,
                          rng: np.random.Generator) -> pd.DataFrame:
    values = rng.standard_normal(template.shape)
    values[~np.isfinite(template.to_numpy(dtype=float))] = np.nan
    return pd.DataFrame(values, index=template.index, columns=template.columns)


def _time_series_random(template: pd.DataFrame, rng: np.random.Generator,
                        phi: float = 0.6) -> pd.DataFrame:
    noise = rng.standard_normal(template.shape)
    values = np.empty_like(noise)
    values[0] = noise[0]
    scale = math.sqrt(1.0 - phi * phi)
    for i in range(1, len(values)):
        values[i] = phi * values[i - 1] + scale * noise[i]
    values[~np.isfinite(template.to_numpy(dtype=float))] = np.nan
    return pd.DataFrame(values, index=template.index, columns=template.columns)


def _bh_adjust(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values in original order."""
    p = np.asarray(p_values, dtype=float)
    if p.size == 0:
        return []
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    adjusted = ranked * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out.tolist()


def _scope_check(scope: Mapping[str, Any], protocol: LoadedProtocol) -> list[str]:
    required = protocol.document["scope_binding_required"]
    missing = [key for key in required if not scope.get(key)]
    for key in ("evaluation_protocol_sha256", "code_sha256", "data_sha256"):
        value = str(scope.get(key, ""))
        if value and (len(value) != 64 or any(c not in "0123456789abcdef" for c in value.lower())):
            missing.append(f"{key}:invalid_sha256")
    return sorted(set(missing))


def _industry_neutralize(dummy: pd.DataFrame,
                         industry: pd.DataFrame) -> pd.DataFrame:
    _validate_axes(dummy, industry)
    out = pd.DataFrame(np.nan, index=dummy.index, columns=dummy.columns, dtype=float)
    for date in dummy.index:
        row = dummy.loc[date]
        groups = industry.loc[date]
        valid = row.notna() & groups.notna()
        if not valid.any():
            continue
        means = row[valid].groupby(groups[valid]).transform("mean")
        out.loc[date, valid] = row[valid] - means
    return out


def _metamorphic_results(factor: pd.DataFrame, label: pd.DataFrame,
                         min_cross_section: int,
                         gates: Mapping[str, Any]) -> list[dict[str, Any]]:
    original = _rank_ic_metrics(factor, label, min_cross_section)
    transformed = np.sign(factor) * np.log1p(np.abs(factor))
    transformed_metrics = _rank_ic_metrics(transformed, label, min_cross_section)
    rank_a = factor.rank(axis=1, method="average")
    rank_b = transformed.rank(axis=1, method="average")
    valid = np.isfinite(rank_a.to_numpy()) & np.isfinite(rank_b.to_numpy())
    rank_equal = bool(np.allclose(rank_a.to_numpy()[valid], rank_b.to_numpy()[valid],
                                  atol=0.0, rtol=0.0)) if valid.any() else False
    ic_diff = (abs(original["mean_rankic"] - transformed_metrics["mean_rankic"])
               if original["mean_rankic"] is not None and
               transformed_metrics["mean_rankic"] is not None else math.inf)
    cov_diff = abs(original["coverage"] - transformed_metrics["coverage"])
    mono_pass = (
        rank_equal and ic_diff <= float(gates["rankic_absolute_tolerance"])
        and cov_diff <= float(gates["coverage_absolute_tolerance"])
    )

    flipped = -factor
    flipped_metrics = _rank_ic_metrics(flipped, label, min_cross_section)
    antisymmetry = (abs(original["mean_rankic"] + flipped_metrics["mean_rankic"])
                    if original["mean_rankic"] is not None and
                    flipped_metrics["mean_rankic"] is not None else math.inf)
    sign_pass = (
        antisymmetry <= float(gates["sign_antisymmetry_tolerance"])
        and abs(original["coverage"] - flipped_metrics["coverage"])
        <= float(gates["coverage_absolute_tolerance"])
        and original["n_valid_days"] == flipped_metrics["n_valid_days"]
    )
    return [
        {
            "control_id": "monotonic_transform_equivalence",
            "family": "metamorphic",
            "status": "passed" if mono_pass else "failed",
            "evaluated": True,
            "details": {"rank_matrix_equal": rank_equal,
                        "mean_rankic_abs_diff": ic_diff,
                        "coverage_abs_diff": cov_diff,
                        "original": original, "transformed": transformed_metrics},
        },
        {
            "control_id": "sign_flip",
            "family": "metamorphic",
            "status": "passed" if sign_pass else "failed",
            "evaluated": True,
            "details": {"rankic_antisymmetry_error": antisymmetry,
                        "original": original, "flipped": flipped_metrics},
        },
    ]


def run_suite(
    factor: pd.DataFrame,
    label: pd.DataFrame,
    *,
    scope: Mapping[str, Any],
    industry: pd.DataFrame | None = None,
    industry_neutralization_enabled: bool = False,
    detection_evidence: Mapping[str, Mapping[str, Any]] | None = None,
    delay_lookahead: bool | None = None,
    evidence_mode: str = "real_data",
    protocol_path: str | Path = DEFAULT_PROTOCOL_PATH,
) -> dict[str, Any]:
    """Run all registered controls without allowing threshold overrides.

    ``detection_evidence`` must come from the production static/PIT/full-prefix
    gate and contain ``detected`` and ``stopped_before_evaluation`` for every
    adversarial control.  Missing evidence is ``insufficient``, never a pass.
    """
    protocol = load_protocol(protocol_path)
    _validate_axes(factor, label)
    random_cfg = protocol.document["randomization"]
    min_days = int(random_cfg["minimum_valid_days"])
    min_cs = int(random_cfg["minimum_cross_section"])
    scope_missing = _scope_check(scope, protocol)
    dates_with_label = int((label.notna().sum(axis=1) >= min_cs).sum())
    data_sufficient = dates_with_label >= min_days and factor.shape[1] >= min_cs

    results: list[dict[str, Any]] = []
    null_gate = protocol.document["family_gates"]["null_placebo"]
    block = int(random_cfg["time_block_trading_days"])
    null_runs: list[dict[str, Any]] = []
    for seed in random_cfg["seeds"]:
        rng = np.random.default_rng(int(seed))
        controls = {
            "label_time_permutation": (factor, _block_permute_rows(label, block, rng)),
            "ticker_permutation": (factor, _permute_tickers_by_date(label, rng)),
            "cross_section_random": (_cross_section_random(factor, rng), label),
            "time_series_random": (_time_series_random(factor, rng), label),
        }
        for control_id, (test_factor, test_label) in controls.items():
            metrics = _rank_ic_metrics(test_factor, test_label, min_cs)
            p = metrics["one_sided_p"] if metrics["one_sided_p"] is not None else 1.0
            false_positive = bool(
                metrics["mean_rankic"] is not None
                and metrics["mean_rankic"] > 0.01 and p < 0.05
            )
            null_runs.append({"control_id": control_id, "seed": int(seed),
                              "metrics": metrics, "raw_false_positive": false_positive,
                              "p_value": float(p)})
    adjusted = _bh_adjust([x["p_value"] for x in null_runs])
    for row, q in zip(null_runs, adjusted):
        row["bh_q_value"] = float(q)
        row["bh_discovery"] = bool(
            q <= float(null_gate["bh_fdr_alpha"])
            and (row["metrics"]["mean_rankic"] or 0.0) > 0.01)

    for control_id in null_gate["controls"]:
        rows = [x for x in null_runs if x["control_id"] == control_id]
        means = [x["metrics"]["mean_rankic"] for x in rows
                 if x["metrics"]["mean_rankic"] is not None]
        fp_rate = sum(x["raw_false_positive"] for x in rows) / len(rows) if rows else 1.0
        discoveries = sum(x["bh_discovery"] for x in rows)
        aggregate = float(np.mean(means)) if means else None
        passed = bool(
            data_sufficient and len(rows) == len(random_cfg["seeds"])
            and discoveries <= int(null_gate["maximum_bh_discoveries"])
            and fp_rate <= float(null_gate["maximum_family_false_positive_rate"])
            and aggregate is not None
            and abs(aggregate) <= float(null_gate["aggregate_absolute_mean_rankic_max"])
        )
        results.append({
            "control_id": control_id, "family": "null_placebo",
            "status": ("passed" if passed else
                       ("insufficient" if not data_sufficient else "failed")),
            "evaluated": True,
            "details": {"n_seeds": len(rows), "false_positive_rate": fp_rate,
                        "bh_discoveries": discoveries,
                        "aggregate_mean_rankic": aggregate,
                        "runs": rows},
        })

    # Deterministic controls.
    constant = pd.DataFrame(1.0, index=factor.index, columns=factor.columns)
    constant_metrics = _rank_ic_metrics(constant, label, min_cs)
    constant_rejected = constant_metrics["n_valid_days"] == 0
    results.append({
        "control_id": "constant_factor", "family": "deterministic_rejection",
        "status": "passed" if constant_rejected else "failed",
        "evaluated": True, "details": {"reason": "zero_cross_section_variance",
                                         "metrics": constant_metrics},
    })

    if industry is None or not industry_neutralization_enabled:
        results.append({
            "control_id": "industry_dummy_placebo",
            "family": "deterministic_rejection", "status": "insufficient",
            "evaluated": False,
            "details": {"reason": "industry panel and enabled production-equivalent neutralization are required"},
        })
    else:
        _validate_axes(factor, industry)
        # Deterministically choose the lexicographically first observed group.
        observed = sorted({str(x) for x in industry.stack().dropna().unique()})
        if not observed:
            industry_ok = False
            residual = None
        else:
            dummy = (industry.astype(str) == observed[0]).astype(float)
            residual = _industry_neutralize(dummy, industry)
            per_day_var = residual.var(axis=1, ddof=0).fillna(0.0)
            industry_ok = bool(float(per_day_var.max()) <= 1e-12)
        results.append({
            "control_id": "industry_dummy_placebo",
            "family": "deterministic_rejection",
            "status": "passed" if industry_ok else "failed",
            "evaluated": True,
            "details": {"tested_group": observed[0] if observed else None,
                        "post_neutralization_max_cross_section_variance":
                            float(residual.var(axis=1, ddof=0).fillna(0.0).max())
                            if residual is not None else None},
        })

    results.extend(_metamorphic_results(
        factor, label, min_cs, protocol.document["family_gates"]["metamorphic"]))

    # Adversarial controls must be stopped before economics.  Missing evidence
    # is not silently converted to a failed economic factor.
    detection_evidence = detection_evidence or {}
    for control_id in protocol.document["family_gates"]["adversarial_detection"]["controls"]:
        ev = dict(detection_evidence.get(control_id, {}))
        complete = "detected" in ev and "stopped_before_evaluation" in ev
        passed = bool(complete and ev["detected"] and ev["stopped_before_evaluation"])
        results.append({
            "control_id": control_id, "family": "adversarial_detection",
            "status": "passed" if passed else ("failed" if complete else "insufficient"),
            "evaluated": False,
            "details": ev or {"reason": "production guard evidence missing"},
        })

    delayed = factor.shift(1)
    delay_metrics = _rank_ic_metrics(delayed, label, min_cs)
    base_metrics = _rank_ic_metrics(factor, label, min_cs)
    improvement = None
    if delay_metrics["mean_rankic"] is not None and base_metrics["mean_rankic"] is not None:
        improvement = delay_metrics["mean_rankic"] - base_metrics["mean_rankic"]
    review_threshold = float(protocol.document["family_gates"]["causal_sensitivity"][
        "rankic_improvement_review_threshold"])
    delay_status = ("insufficient" if delay_lookahead is None else
                    ("failed" if delay_lookahead else "passed"))
    results.append({
        "control_id": "delay_one_day", "family": "causal_sensitivity",
        "status": delay_status, "evaluated": True,
        "details": {"dynamic_lookahead": delay_lookahead,
                    "base_metrics": base_metrics, "delayed_metrics": delay_metrics,
                    "rankic_improvement": improvement,
                    "manual_review_required": bool(
                        improvement is not None and improvement > review_threshold),
                    "note": "performance improvement is diagnostic, not automatic leakage"},
    })

    expected_ids = {x["control_id"] for x in protocol.document["controls"]}
    got_ids = {x["control_id"] for x in results}
    missing_controls = sorted(expected_ids - got_ids)
    failed = [x["control_id"] for x in results if x["status"] == "failed"]
    insufficient = [x["control_id"] for x in results if x["status"] == "insufficient"]
    if failed or missing_controls:
        verdict = "failed"
    elif insufficient or scope_missing:
        verdict = "insufficient"
    else:
        verdict = "passed"
    return {
        "schema_version": "negative-control-report-v1",
        "protocol_id": protocol.document["protocol_id"],
        "protocol_version": protocol.document["protocol_version"],
        "protocol_sha256": protocol.sha256,
        "protocol_path": protocol.path,
        "evidence_mode": evidence_mode,
        "claim_boundary": protocol.document["claim_boundary"],
        "scope": dict(scope),
        "scope_missing": scope_missing,
        "input_shape": {"dates": int(factor.shape[0]),
                        "instruments": int(factor.shape[1]),
                        "dates_with_minimum_label_cross_section": dates_with_label},
        "verdict": verdict,
        "failed_controls": failed,
        "insufficient_controls": insufficient,
        "missing_controls": missing_controls,
        "results": results,
        "report_sha256": None,
    }


def finalize_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy with a hash over the report excluding the hash field."""
    out = dict(report)
    out["report_sha256"] = None
    out["report_sha256"] = _sha256_bytes(_stable_json(out).encode("utf-8"))
    return out


def verify_report(report: Mapping[str, Any], *, require_real_data: bool = True) -> dict[str, Any]:
    """Verify integrity and release eligibility of a saved report."""
    protocol = load_protocol()
    claimed = str(report.get("report_sha256", ""))
    unsigned = dict(report)
    unsigned["report_sha256"] = None
    actual = _sha256_bytes(_stable_json(unsigned).encode("utf-8"))
    checks = {
        "report_hash_matches": bool(claimed and claimed == actual),
        "protocol_hash_matches": report.get("protocol_sha256") == protocol.sha256,
        "verdict_passed": report.get("verdict") == "passed",
        "real_data_evidence": (report.get("evidence_mode") == "real_data"
                               if require_real_data else True),
        "scope_complete": not report.get("scope_missing"),
        "no_failed_controls": not report.get("failed_controls"),
        "no_insufficient_controls": not report.get("insufficient_controls"),
        "no_missing_controls": not report.get("missing_controls"),
        # A self-hash and caller-supplied evidence cannot authenticate either
        # market provenance or actual execution of the protective gates.
        "independent_source_and_guard_verification": not require_real_data,
    }
    return {"eligible": all(checks.values()), "checks": checks,
            "verification_limit": "Real-data release is blocked pending independent source and guard-evidence verification; report hashes only establish internal consistency.",
            "actual_report_sha256": actual,
            "claimed_report_sha256": claimed}

