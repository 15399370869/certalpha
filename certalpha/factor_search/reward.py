# -*- coding: utf-8 -*-
"""Search rewards.

``mine_reward`` is retained verbatim for frozen factor_lab_protocol_v1 evidence.
New comparisons must use ``reward_from_evaluation``: it exposes every positive
and negative component, binds the registered contract hash, and makes
engineering failures ineligible for optimizer updates.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from .candidate import (candidate_contract_sha256,
                        load_candidate_search_protocol)

# 协议冻结权重
W_IC, W_ICIR, W_STAB, W_NOV = 0.30, 0.20, 0.20, 0.15
W_TO, W_CX = 0.10, 0.05
# gates_mine 阈值
G_COV, G_NDAYS, G_IC, G_ICIR = 0.5, 200, 0.01, 0.10
G_TO, G_STAB = 0.60, 0.40


def stability(pos_share: float, worst_sub_ic: float, state_consistency: float) -> float:
    return 0.5 * pos_share + 0.3 * worst_sub_ic + 0.2 * state_consistency


def mine_reward(ic_mean: float, icir: float, stab: float, novelty: float,
                turnover: float, complexity: int,
                z_ic: float) -> float:
    """R_mine (z_ic = 活动内运行 z 标准化)。"""
    return (W_IC * z_ic
            + W_ICIR * float(np.clip(icir, -3, 3)) / 3.0
            + W_STAB * stab
            + W_NOV * novelty
            - W_TO * float(np.clip(turnover, 0.0, 1.0))
            - W_CX * float(np.clip(complexity / 8.0, 0.0, 1.0)))


def gates_mine(passed_lookahead: bool, coverage: float, n_days: int,
               ic_mean: float, icir: float, turnover: float,
               stab: float) -> tuple[bool, list[str]]:
    fails = []
    if not passed_lookahead:
        fails.append("lookahead")
    for name, value in (("coverage", coverage), ("n_days", n_days),
                        ("ic_mean", ic_mean), ("icir", icir),
                        ("turnover", turnover), ("stability", stab)):
        try:
            finite = math.isfinite(float(value))
        except (TypeError, ValueError):
            finite = False
        if not finite:
            fails.append(f"{name}_nonfinite")
    if fails:
        return False, fails
    if coverage < G_COV:
        fails.append(f"coverage<{G_COV}")
    if n_days < G_NDAYS:
        fails.append(f"n_days<{G_NDAYS}")
    if abs(ic_mean) < G_IC:
        fails.append(f"|ic|<{G_IC}")
    if icir < G_ICIR:
        fails.append(f"icir<{G_ICIR}")
    if turnover > G_TO:
        fails.append(f"turnover>{G_TO}")
    if stab < G_STAB:
        fails.append(f"stability<{G_STAB}")
    return (not fails), fails


class RunningZ:
    """活动内 signed IC 运行 z 标准化 (reward 用)。"""

    def __init__(self):
        self.xs: list[float] = []

    def z(self, x: float) -> float:
        if len(self.xs) < 2:
            self.xs.append(x)
            return 0.0
        arr = np.asarray(self.xs, dtype=float)
        sd = float(arr.std(ddof=1))
        z = 0.0 if sd < 1e-12 else (x - float(arr.mean())) / sd
        self.xs.append(x)
        return float(np.clip(z, -3.0, 3.0))


def _finite(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def reward_contract_sha256() -> str:
    # Candidate and reward contracts are registered in one immutable document.
    return candidate_contract_sha256()


def blocked_inner_oos_quality(values, *, n_blocks: int = 4,
                              min_observations_per_block: int = 20) -> dict[str, Any]:
    """Registered chronological inner-validation quality for search feedback.

    The input must already be a time-ordered daily IC series from the mine
    interval. It never reads select/outer/holdout. Because optimizers observe
    this score, it is inner validation rather than independent OOS evidence.
    """
    xs = np.asarray(list(values), dtype=float)
    xs = xs[np.isfinite(xs)]
    if n_blocks != 4 or min_observations_per_block != 20:
        raise ValueError("inner OOS block design is registered as 4 x >=20")
    if len(xs) < n_blocks * min_observations_per_block:
        return {"available": False, "quality": None, "block_means": [],
                "reason": f"n_obs<{n_blocks * min_observations_per_block}",
                "n_obs": int(len(xs)), "n_blocks": n_blocks}
    blocks = np.array_split(xs, n_blocks)
    if any(len(block) < min_observations_per_block for block in blocks):
        return {"available": False, "quality": None, "block_means": [],
                "reason": "block_too_short", "n_obs": int(len(xs)),
                "n_blocks": n_blocks}
    means = [float(np.mean(block)) for block in blocks]
    quality = float(np.clip(0.7 * float(np.mean(means)) / 0.03
                            + 0.3 * float(np.min(means)) / 0.02,
                            -1.0, 1.0))
    return {"available": True, "quality": quality,
            "block_means": means, "worst_block_rankic": min(means),
            "mean_block_rankic": float(np.mean(means)),
            "n_obs": int(len(xs)), "n_blocks": n_blocks,
            "claim_boundary": "adaptive mine inner-validation; not independent OOS"}


def _ineligible(reason: str, *, status: str, quality_source: str | None = None) -> dict:
    return {
        "schema_version": "search-reward-v1",
        "status": status,
        "eligible_for_update": False,
        "total_reward": None,
        "quality_source": quality_source,
        "components": {},
        "inputs": {},
        "reason": reason,
        "reward_contract_sha256": reward_contract_sha256(),
    }


def unified_reward(*, sample_quality: float, turnover: float, total_cost_bps: float,
                   complexity: int, max_abs_corr_incumbent: float,
                   stability_value: float, coverage: float,
                   quality_source: str) -> dict[str, Any]:
    """Calculate the registered multi-objective reward and retain all parts."""
    protocol = load_candidate_search_protocol()["reward_contract"]
    values = {
        "sample_quality": _finite(sample_quality),
        "turnover": _finite(turnover),
        "total_cost_bps": _finite(total_cost_bps),
        "complexity": _finite(complexity),
        "max_abs_corr_incumbent": _finite(max_abs_corr_incumbent),
        "stability": _finite(stability_value),
        "coverage": _finite(coverage),
    }
    missing = [key for key, value in values.items() if value is None]
    if missing:
        return _ineligible("missing_or_nonfinite_metrics:" + ",".join(missing),
                           status="insufficient_metrics", quality_source=quality_source)
    q = float(np.clip(values["sample_quality"], -1.0, 1.0))
    penalties = {
        "turnover_penalty": float(np.clip(values["turnover"], 0.0, 1.0)),
        "cost_penalty": float(np.clip(
            values["total_cost_bps"] / float(protocol["cost_penalty_reference_bps"]),
            0.0, 1.0)),
        "complexity_penalty": float(np.clip(values["complexity"] / 8.0, 0.0, 1.0)),
        "correlation_penalty": float(np.clip(values["max_abs_corr_incumbent"],
                                              0.0, 1.0)),
        "instability_penalty": 1.0 - float(np.clip(values["stability"], 0.0, 1.0)),
        "missingness_penalty": 1.0 - float(np.clip(values["coverage"], 0.0, 1.0)),
    }
    weights = {k: float(v) for k, v in protocol["weights"].items()}
    components = {"sample_quality": weights["sample_quality"] * q}
    for key, penalty in penalties.items():
        components[key] = -weights[key] * penalty
    total = float(sum(components.values()))
    return {
        "schema_version": protocol["schema_version"],
        "status": "eligible",
        "eligible_for_update": True,
        "total_reward": round(total, 8),
        "quality_source": str(quality_source),
        "components": {k: round(v, 8) for k, v in components.items()},
        "normalized": {"sample_quality": q, **penalties},
        "inputs": values,
        "reason": None,
        "reward_contract_sha256": reward_contract_sha256(),
    }


def reward_from_evaluation(record: Mapping[str, Any],
                           context: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Translate one evaluator result into the shared reward contract.

    Formal campaigns require evaluator-supplied ``inner_oos_quality``.  An
    exploratory run may use a clearly labelled mine proxy; this is deliberately
    not called OOS and may not support a formal effectiveness claim.
    """
    context = dict(context or {})
    protocol = load_candidate_search_protocol()["reward_contract"]
    status = str(record.get("status") or "")
    engineering = set(protocol["engineering_failure_statuses"])
    duplicate = str(record.get("rejection_reason") or "").startswith("duplicate_of")
    if not bool(record.get("evaluated")) or status in engineering or duplicate:
        return _ineligible(
            str(record.get("rejection_reason") or status or "not_evaluated"),
            status="engineering_failure")
    if status not in set(protocol["economic_statuses"]):
        return _ineligible(f"status_not_economic:{status}", status="ineligible_status")

    metrics = dict(record.get("metrics") or {})
    formal = bool(context.get("preregistered_v2_campaign")) or \
        str(context.get("mode") or "").startswith("formal")
    inner_oos = _finite(metrics.get("inner_oos_quality"))
    if inner_oos is not None:
        sample_quality, source = inner_oos, "inner_oos"
    elif formal:
        return _ineligible("formal_reward_requires_inner_oos_quality",
                           status="insufficient_metrics", quality_source=None)
    else:
        z_ic = _finite(record.get("z_ic"))
        icir = _finite(metrics.get("icir"))
        if z_ic is None or icir is None:
            return _ineligible("exploratory_proxy_requires_z_ic_and_icir",
                               status="insufficient_metrics",
                               quality_source="exploratory_mine_proxy")
        sample_quality = 0.7 * float(np.clip(z_ic / 3.0, -1.0, 1.0)) + \
            0.3 * float(np.clip(icir / 3.0, -1.0, 1.0))
        source = "exploratory_mine_proxy"

    turnover = _finite(metrics.get("turnover"))
    from certalpha.cost_evidence import resolve_cost, contract_hash
    cost = resolve_cost(record, context, float(protocol['default_round_trip_cost_bps']))
    actual_cost = cost['amount_bps']
    if actual_cost is None:
        out = _ineligible('cost_unknown:' + cost.get('reason',''), status='insufficient_cost_evidence', quality_source=source)
        out.update(cost_evidence=cost, cost_contract_sha256=contract_hash())
        return out
    if cost['source'] == 'ledger_verified': turnover = cost['turnover']
    max_corr = _finite(metrics.get("max_abs_corr_incumbent"))
    if max_corr is None:
        novelty = _finite(metrics.get("novelty"))
        max_corr = None if novelty is None else 1.0 - novelty
    result = unified_reward(
        sample_quality=sample_quality,
        turnover=turnover,
        total_cost_bps=actual_cost,
        complexity=int(record.get("complexity") or 0),
        max_abs_corr_incumbent=max_corr,
        stability_value=record.get("stability"),
        coverage=metrics.get("coverage"),
        quality_source=source,
    )
    result.update(cost_evidence=cost, cost_contract_sha256=contract_hash(), reward_schema_version='source_bound_reward/v2')
    return result


__all__ = [
    "RunningZ", "blocked_inner_oos_quality", "gates_mine", "mine_reward",
    "reward_contract_sha256",
    "reward_from_evaluation", "stability", "unified_reward",
]
