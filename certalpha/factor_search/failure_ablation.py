"""Separate, preregistrable A-E innovation ablation contract.

The A-E names here are unrelated to v2_arms' search-strategy A-E.  This
module validates experimental inputs and summarizes *observed* outcomes; it
never synthesizes an outer-test result or opens a final holdout.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class AblationArm:
    name: str
    strict_trust: bool
    failure_learning: bool
    diversity_tracking: bool
    minimum_data_legality: bool = True


ARMS = (
    AblationArm("A_vanilla_gp", False, False, False),
    AblationArm("B_trust_gp", True, False, False),
    AblationArm("C_failure_gp", False, True, False),
    AblationArm("D_trust_failure_gp", True, True, False),
    AblationArm("E_full", True, True, True),
)
ARM_BY_NAME = {arm.name: arm for arm in ARMS}
REQUIRED_SCOPE = ("fold_id", "seed", "data_hash", "code_version",
                  "universe", "train_window", "validation_window",
                  "outer_window", "cost_protocol", "evaluator_version",
                  "candidate_budget", "compute_hardware")


def validate_design(rows: list[dict]) -> dict:
    """Reject a comparison with incomplete arms, unequal scope or leakage."""
    by_fold_seed: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        missing = [key for key in REQUIRED_SCOPE if row.get(key) is None]
        if missing:
            raise ValueError(f"ablation scope missing: {missing}")
        name = row.get("arm")
        if name not in ARM_BY_NAME:
            raise ValueError(f"unknown innovation arm: {name}")
        if row.get("minimum_data_legality") is not True:
            raise ValueError("every arm requires the same no-lookahead/data legality gate")
        if row.get("embargo_verified") is not True:
            raise ValueError("purged/embargoed temporal split needs explicit verification")
        if row.get("final_holdout_access_count", 0) != 0:
            raise ValueError("final holdout was accessed during experimental selection")
        by_fold_seed[(row["fold_id"], row["seed"])].append(row)
    if not by_fold_seed:
        raise ValueError("no ablation runs")
    for key, group in by_fold_seed.items():
        if len(group) != len(ARMS) or {r["arm"] for r in group} != set(ARM_BY_NAME):
            raise ValueError(f"incomplete or duplicated A-E arms for {key}")
        for field in REQUIRED_SCOPE:
            if field in {"fold_id", "seed"}:
                continue
            if len({str(r[field]) for r in group}) != 1:
                raise ValueError(f"unequal {field} for {key}")
        for row in group:
            arm = ARM_BY_NAME[row["arm"]]
            flags = ("strict_trust", "failure_learning", "diversity_tracking")
            if any(row.get(flag) is not getattr(arm, flag) for flag in flags):
                raise ValueError(f"arm switch mismatch for {arm.name}")
            if row.get("attempts") != row["candidate_budget"]:
                raise ValueError(f"candidate-budget mismatch for {arm.name}")
    return {"fold_seed_groups": len(by_fold_seed), "runs": len(rows),
            "arms": list(ARM_BY_NAME), "design_valid": True}


def summarize_observed(rows: list[dict]) -> dict:
    """Report independent discoveries and absolute train/OOS levels together."""
    validate_design(rows)
    summary = {}
    for arm in ARM_BY_NAME:
        group = [r for r in rows if r["arm"] == arm]
        valid_clusters = set()
        compute_hours = 0.0
        train_scores, oos_scores, icirs, marginal = [], [], [], []
        for row in group:
            if row.get("outer_evaluation_complete") is not True:
                raise ValueError("outer evaluation missing; cannot report discovery efficacy")
            hours = float(row.get("compute_hours", math.nan))
            if not math.isfinite(hours) or hours <= 0:
                raise ValueError("positive measured compute hours required")
            compute_hours += hours
            for candidate in row.get("candidates", []):
                if candidate.get("full_validation_passed") is not True:
                    continue
                cluster = candidate.get("independent_cluster")
                if not cluster:
                    raise ValueError("validated candidate lacks independent cluster")
                valid_clusters.add((row["fold_id"], row["seed"], cluster))
            for key, target in (("train_quality", train_scores),
                                ("oos_quality", oos_scores),
                                ("oos_icir", icirs), ("marginal_utility", marginal)):
                value = float(row.get(key, math.nan))
                if not math.isfinite(value):
                    raise ValueError(f"observed {key} missing or nonfinite")
                target.append(value)
        avg = lambda values: sum(values) / len(values)
        summary[arm] = {
            "independent_valid_count": len(valid_clusters),
            "compute_hours": compute_hours,
            "discovery_efficiency": len(valid_clusters) / compute_hours,
            "train_quality": avg(train_scores),
            "oos_quality": avg(oos_scores),
            "train_oos_gap": avg(train_scores) - avg(oos_scores),
            "oos_icir": avg(icirs),
            "marginal_utility": avg(marginal),
            "n_fold_seed_runs": len(group),
        }
    return {"claim_scope": "observed_outer_folds_only_not_final_holdout",
            "arms": summary}
