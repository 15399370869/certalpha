"""Search-wide multiple-testing and data-snooping controls.

The central accounting rule is deliberately strict:

* every generated proposal consumes the *attempt budget*, including syntax,
  look-ahead, duplicate and economic failures;
* exact duplicates remain visible in the denominator, but are not pretended to
  be independent hypotheses;
* FDR/DSR/PBO/Reality Check state their actual statistical input coverage.  A
  missing aligned return panel is ``insufficient``, never an implicit pass;
* failed and missing-statistic unique hypotheses receive p=1 in the campaign
  BH table, so a report cannot be manufactured from survivors only.

All public builders are deterministic for fixed inputs and return JSON-safe
objects.  They do not open a holdout or mutate a search posterior.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


SCHEMA = "certalpha.search_governance.v1"
FAILURE_STATUSES = {
    "static_rejected", "lookahead_rejected", "mine_rejected",
    "evaluation_failed", "not_evaluated", "error", "rejected",
}
SUCCESS_STATUSES = {
    "mine_passed", "select_passed", "outer_passed", "promoted", "accepted",
}
SELECTED_STATUSES = {"mine_passed", "select_passed", "outer_passed", "promoted"}


def _finite(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _nested(record: Mapping[str, Any], path: str) -> Any:
    value: Any = record
    for part in path.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return value


def _is_duplicate(record: Mapping[str, Any]) -> bool:
    reason = str(record.get("rejection_reason") or "").lower()
    status = str(record.get("status") or "").lower()
    return ("duplicate_of:" in reason or status == "duplicate"
            or bool(record.get("is_duplicate")))


def _identity(record: Mapping[str, Any], index: int) -> str:
    """Stable hypothesis identity; missing hashes never collapse together."""
    for key in ("canonical_hash", "ast_hash", "expression_hash"):
        if record.get(key):
            return f"{key}:{record[key]}"
    canonical = record.get("canonical") or record.get("expression")
    if canonical:
        digest = hashlib.sha256(str(canonical).encode("utf-8")).hexdigest()[:16]
        return f"text:{digest}"
    return f"attempt:{record.get('candidate_id') or index}"


def _family(record: Mapping[str, Any]) -> str:
    return str(record.get("family_id") or record.get("arm_name")
               or (f"arm_{record['arm_index']}" if record.get("arm_index") is not None
                   else record.get("generator") or "unknown"))


def benjamini_hochberg(pvalues: Sequence[float]) -> list[float]:
    """Return monotone Benjamini-Hochberg q-values in original order."""
    if not pvalues:
        return []
    arr = np.asarray(pvalues, dtype=float)
    if np.any(~np.isfinite(arr)) or np.any((arr < 0) | (arr > 1)):
        raise ValueError("p-values must be finite and in [0, 1]")
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranked = arr[order]
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = adjusted
    # Do not round before threshold comparisons: values immediately above
    # alpha must not be promoted into discoveries by display rounding.
    return [float(x) for x in out]


def _structure_signature(expression: str) -> str:
    """Scalable structural signature: normalize numeric parameter choices.

    Exact canonical hashes identify duplicates.  This second signature groups
    parameter variants such as ``ts_mean(x,20)`` and ``ts_mean(x,60)`` without
    an O(N^2) pairwise comparison over a 100k-candidate campaign.
    """
    text = str(expression or "").lower().replace(" ", "")
    text = re.sub(r"(?<![a-z_])[-+]?\d+(?:\.\d+)?", "#", text)
    return text


def similar_candidate_clusters(records: Sequence[Mapping[str, Any]],
                               member_limit: int = 25) -> dict:
    buckets: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for i, rec in enumerate(records):
        expression = str(rec.get("canonical") or rec.get("expression") or "")
        if not expression:
            continue
        buckets[_structure_signature(expression)].append((_identity(rec, i), expression))
    clusters = []
    for signature, members in buckets.items():
        unique = list(dict.fromkeys(identity for identity, _ in members))
        if len(members) < 2:
            continue
        cluster_id = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:12]
        clusters.append({
            "cluster_id": cluster_id,
            "structure_signature": signature,
            "attempt_count": len(members),
            "independent_hypothesis_count": len(unique),
            "member_ids": unique[:member_limit],
            "members_truncated": len(unique) > member_limit,
        })
    clusters.sort(key=lambda x: (-x["attempt_count"], x["cluster_id"]))
    return {
        "method": "canonical expression with numeric literals normalized",
        "n_clusters": len(clusters),
        "n_attempts_in_clusters": sum(c["attempt_count"] for c in clusters),
        "clusters": clusters,
    }


def bootstrap_reality_check(strategy_returns: pd.DataFrame, *,
                            n_bootstrap: int = 2000, block_size: int = 20,
                            seed: int = 42, min_obs: int = 60) -> dict:
    """Block-bootstrap White-style Reality Check on aligned net returns.

    The null bootstrap is formed from each strategy's demeaned return series;
    the statistic is the maximum studentized mean.  Columns are candidates and
    rows are common dates.  This is intentionally unavailable for a survivor-
    only vector or for unaligned series.
    """
    if not isinstance(strategy_returns, pd.DataFrame):
        raise TypeError("strategy_returns must be a pandas DataFrame")
    clean = strategy_returns.apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(clean.to_numpy(dtype=float)).all() or clean.columns.has_duplicates or clean.index.has_duplicates:
        return {"status": "insufficient", "reason": "incomplete/nonfinite/duplicate matrix; no survivor deletion allowed"}
    t, n = clean.shape
    if t < min_obs or n < 2:
        return {"status": "insufficient", "reason":
                f"need aligned T×N net returns with T>={min_obs}, N>=2; got {t}x{n}",
                "n_obs": int(t), "n_candidates": int(n)}
    x = clean.to_numpy(dtype=float)
    sd = x.std(axis=0, ddof=1)
    valid = np.isfinite(sd) & (sd > 1e-12)
    if not valid.all():
        return {"status": "insufficient", "reason": "zero-variance configuration retained; no candidate deletion allowed"}
    x = x[:, valid]
    cols = [str(c) for c, keep in zip(clean.columns, valid) if keep]
    if x.shape[1] < 2:
        return {"status": "insufficient", "reason":
                "fewer than two non-constant candidate return series",
                "n_obs": int(t), "n_candidates": int(x.shape[1])}
    means = x.mean(axis=0)
    sds = x.std(axis=0, ddof=1)
    observed_each = np.sqrt(t) * means / sds
    observed = float(np.max(observed_each))
    best = int(np.argmax(observed_each))
    centered = x - means
    block_size = max(1, min(int(block_size), t))
    n_blocks = int(math.ceil(t / block_size))
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(int(n_bootstrap)):
        starts = rng.integers(0, t, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block_size) % t)
                              for s in starts])[:t]
        sample = centered[idx]
        boot_sd = sample.std(axis=0, ddof=1)
        boot_stat = np.sqrt(t) * sample.mean(axis=0) / np.where(
            boot_sd > 1e-12, boot_sd, np.nan)
        if float(np.nanmax(boot_stat)) >= observed:
            exceed += 1
    pvalue = (exceed + 1.0) / (int(n_bootstrap) + 1.0)
    return {
        "status": "computed",
        "method": "circular moving-block bootstrap reality check",
        "p_value": round(float(pvalue), 6),
        "observed_max_studentized_mean": round(observed, 6),
        "best_candidate": cols[best],
        "n_obs": int(t), "n_candidates": int(x.shape[1]),
        "n_bootstrap": int(n_bootstrap), "block_size": int(block_size),
        "seed": int(seed),
    }


def _selection_delta(records: Sequence[Mapping[str, Any]], metric_path: str) -> dict:
    before: list[float] = []
    after: list[float] = []
    for rec in records:
        value = _finite(_nested(rec, metric_path))
        if value is None:
            continue
        before.append(value)
        if bool(rec.get("selected")) or str(rec.get("status")) in SELECTED_STATUSES:
            after.append(value)
    if not before or not after:
        return {"status": "insufficient", "metric": metric_path,
                "n_before": len(before), "n_after": len(after),
                "reason": "selection indicator or comparable metric missing"}
    mean_before, mean_after = float(np.mean(before)), float(np.mean(after))
    return {
        "status": "descriptive_selection_bias_readout",
        "metric": metric_path,
        "n_before": len(before), "n_after": len(after),
        "mean_before": round(mean_before, 8),
        "mean_after": round(mean_after, 8),
        "mean_delta": round(mean_after - mean_before, 8),
        "median_before": round(float(np.median(before)), 8),
        "median_after": round(float(np.median(after)), 8),
        "warning": "in-sample uplift is selection bias evidence, not OOS performance",
    }


def _returns_controls(strategy_returns: pd.DataFrame | None,
                      independent_trials: int, *, seed: int,
                      n_bootstrap: int, block_size: int) -> dict:
    unavailable = {
        "status": "insufficient",
        "reason": "aligned per-candidate net daily return matrix not supplied",
    }
    if strategy_returns is None:
        return {"deflated_sharpe_ratio": dict(unavailable),
                "probability_of_backtest_overfitting": dict(unavailable),
                "bootstrap_reality_check": dict(unavailable)}
    clean = strategy_returns.apply(pd.to_numeric, errors="coerce")
    if (not np.isfinite(clean.to_numpy(dtype=float)).all() or clean.columns.has_duplicates
            or clean.index.has_duplicates or clean.shape[1] != independent_trials):
        no = {"status": "insufficient", "reason": "matrix must cover every registered trial without deletion"}
        return {"deflated_sharpe_ratio": dict(no), "probability_of_backtest_overfitting": dict(no),
                "bootstrap_reality_check": dict(no)}
    if clean.shape[0] < 60 or clean.shape[1] < 2:
        reason = f"need aligned T×N net returns with T>=60,N>=2; got {clean.shape}"
        no = {"status": "insufficient", "reason": reason}
        return {"deflated_sharpe_ratio": dict(no),
                "probability_of_backtest_overfitting": dict(no),
                "bootstrap_reality_check": dict(no)}

    from .fullcheck import cscv_pbo, deflated_sharpe
    arr = clean.to_numpy(dtype=float)
    daily_sr = []
    for j in range(arr.shape[1]):
        sd = float(np.std(arr[:, j], ddof=1))
        daily_sr.append(float(np.mean(arr[:, j]) / sd) if sd > 1e-12 else 0.0)
    best = int(np.argmax(daily_sr))
    # Every unique hypothesis strengthens the expected-maximum penalty; the SR
    # cross-section itself uses only candidates for which net returns exist.
    n_trials = max(int(independent_trials), int(clean.shape[1]), 2)
    dsr = deflated_sharpe(
        clean.iloc[:, best], n_trials=n_trials,
        trials_sharpe_series=daily_sr, min_obs=60,
    )
    dsr_out = {
        "status": "computed" if dsr.sr_std_estimated else "insufficient",
        "candidate": str(clean.columns[best]),
        "dsr_probability": dsr.dsr_probability,
        "sr_annualized": dsr.sr_annualized,
        "expected_max_sr_threshold": dsr.sr0_threshold,
        "n_trials_used": dsr.n_trials_used,
        "sr_std_source": dsr.sr_std_source,
        "input": "aligned per-candidate net daily returns",
    }
    if not dsr.sr_std_estimated:
        dsr_out["reason"] = "fewer than five usable candidate Sharpe observations"
    try:
        pbo = {"status": "computed", **cscv_pbo(clean, seed=seed)}
    except (ValueError, FloatingPointError) as exc:
        pbo = {"status": "insufficient", "reason": str(exc)}
    reality = bootstrap_reality_check(
        clean, n_bootstrap=n_bootstrap, block_size=block_size, seed=seed)
    return {"deflated_sharpe_ratio": dsr_out,
            "probability_of_backtest_overfitting": pbo,
            "bootstrap_reality_check": reality}


def _holdout_control(holdout_state: Mapping[str, Any] | None) -> dict:
    state = dict(holdout_state or {})
    access_count = int(state.get("access_count", 0) or 0)
    modified = bool(state.get("selection_modified_after_access", False))
    authorized = bool(state.get("authorized", False))
    if access_count == 0:
        status = "sealed_unopened"
        compliant = True
    elif access_count == 1 and authorized and not modified:
        status = "consumed_once_read_only"
        compliant = True
    else:
        status = "violation"
        compliant = False
    return {
        "status": status,
        "compliant": compliant,
        "access_count": access_count,
        "authorized": authorized,
        "selection_modified_after_access": modified,
        "rule": ("holdout may be evaluated once only after winner, protocol, code, data, "
                 "universe and parameters are frozen; any change requires a new protocol "
                 "and may not reuse the consumed holdout as fresh OOS evidence"),
    }


def build_search_governance_report(
    records: Sequence[Mapping[str, Any]], *, preregistered_budget: int,
    scope: Mapping[str, Any] | None = None,
    strategy_returns: pd.DataFrame | None = None,
    holdout_state: Mapping[str, Any] | None = None,
    pvalue_path: str = "metrics.p_value", objective_path: str = "reward",
    fdr_alpha: float = 0.05, seed: int = 42,
    reality_bootstrap: int = 2000, reality_block_size: int = 20,
) -> dict:
    """Build a campaign report from the *complete* candidate ledger."""
    rows = [dict(r) for r in records]
    budget = int(preregistered_budget)
    if budget < 0:
        raise ValueError("preregistered_budget must be non-negative")
    total = len(rows)
    duplicate_flags = [_is_duplicate(r) for r in rows]
    duplicates = sum(duplicate_flags)
    evaluated = sum(bool(r.get("evaluated")) for r in rows)
    success = sum(str(r.get("status") or "") in SUCCESS_STATUSES for r in rows)
    statuses = Counter(str(r.get("status") or "unknown") for r in rows)

    # First occurrence per identity is the independent hypothesis table.
    independent: list[tuple[str, dict]] = []
    seen: set[str] = set()
    for i, (row, duplicate) in enumerate(zip(rows, duplicate_flags)):
        identity = _identity(row, i)
        if duplicate or identity in seen:
            continue
        seen.add(identity)
        independent.append((identity, row))
    statistically_evaluable = sum(bool(r.get("evaluated")) for _, r in independent)

    # Conservative campaign FDR: absent/failed p-values are p=1, never omitted.
    fdr_input = []
    observed_p = 0
    for identity, row in independent:
        p = _finite(_nested(row, pvalue_path))
        if p is None or not 0 <= p <= 1:
            p = 1.0
        else:
            observed_p += 1
        fdr_input.append((identity, p, row))
    qvalues = benjamini_hochberg([x[1] for x in fdr_input])
    discoveries = []
    for (identity, p, row), q in zip(fdr_input, qvalues):
        if q <= fdr_alpha:
            discoveries.append({"candidate": identity, "p_value": p,
                                "q_value": q, "family": _family(row)})

    families: dict[str, dict] = {}
    fam_rows: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        fam_rows[_family(row)].append(row)
    for family, members in sorted(fam_rows.items()):
        n = len(members)
        n_success = sum(str(r.get("status") or "") in SUCCESS_STATUSES for r in members)
        n_eval = sum(bool(r.get("evaluated")) for r in members)
        n_dup = sum(_is_duplicate(r) for r in members)
        families[family] = {
            "attempts": n, "evaluated": n_eval, "failures": n - n_success,
            "duplicates": n_dup, "successes": n_success,
            "success_rate_all_attempts": round(n_success / n, 8) if n else 0.0,
            "evaluation_rate_all_attempts": round(n_eval / n, 8) if n else 0.0,
        }

    scope_d = dict(scope or {})
    required_scope = ("protocol_hash", "code_version", "data_version", "universe",
                      "date_range")
    scope_missing = [key for key in required_scope if not scope_d.get(key)]
    controls = _returns_controls(strategy_returns, len(independent), seed=seed,
                                 n_bootstrap=reality_bootstrap,
                                 block_size=reality_block_size)
    report = {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scope": {**scope_d, "complete": not scope_missing,
                  "missing_fields": scope_missing},
        "budget_accounting": {
            "preregistered_total_candidate_budget": budget,
            "generated_attempts": total,
            "budget_remaining": max(0, budget - total),
            "budget_overrun": max(0, total - budget),
            "completion_ratio": round(total / budget, 8) if budget else None,
            "all_failures_in_denominator": True,
            "status_counts": dict(sorted(statuses.items())),
        },
        "trial_accounting": {
            "total_attempts": total,
            "failed_attempts": total - success,
            "successful_attempts": success,
            "success_rate_all_attempts": round(success / total, 8) if total else 0.0,
            "economically_evaluated_attempts": evaluated,
            "duplicate_attempts": duplicates,
            "duplicate_rate": round(duplicates / total, 8) if total else 0.0,
            "independent_hypotheses": len(independent),
            "statistically_evaluable_unique_hypotheses": statistically_evaluable,
            "independence_rule": "first non-duplicate canonical identity; uniqueness does not establish statistical independence",
        },
        "similar_candidate_clusters": similar_candidate_clusters(rows),
        "false_discovery_rate": {
            "method": "Benjamini-Hochberg",
            "interpretation_limit": "Conditional on a complete predeclared testing family, valid p-values and appropriate dependence assumptions; unique expressions are not proof of statistical independence.",
            "alpha": float(fdr_alpha),
            "independent_hypotheses_in_family": len(fdr_input),
            "hypotheses_with_observed_pvalue": observed_p,
            "missing_or_failed_assigned_p1": len(fdr_input) - observed_p,
            "discoveries": discoveries,
            "n_discoveries": len(discoveries),
            "status": "computed" if observed_p else "insufficient_no_observed_pvalues",
        },
        "family_success_rates": families,
        "selection_before_after": _selection_delta(rows, objective_path),
        **controls,
        "holdout_one_shot": _holdout_control(holdout_state),
        "interpretation": {
            "primary_denominator": "all generated attempts",
            "failed_trials_visible": True,
            "duplicates_visible_but_not_independent": True,
            "survivor_only_reporting_forbidden": True,
            "claim_boundary": ("No effectiveness claim is allowed unless scope is complete, "
                               "the full ledger reconciles to budget, multiple-testing inputs "
                               "are sufficient, and the one-shot holdout rule is compliant."),
        },
    }
    blob = json.dumps(report, ensure_ascii=False, sort_keys=True, default=str)
    report["report_sha256"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return report


def write_search_governance_report(path: str | Path, report: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(report), ensure_ascii=False, indent=1, default=str),
                   encoding="utf-8")
    tmp.replace(path)
    return path


__all__ = [
    "benjamini_hochberg", "bootstrap_reality_check",
    "similar_candidate_clusters", "build_search_governance_report",
    "write_search_governance_report",
]

