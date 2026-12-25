"""Development-only two-stage failure-aware GP experiment runner.

No callback in this module receives an outer or final-holdout view.  A caller
must supply a common minimum-legality evaluator, a cheap development window,
an independent inner-development window, and an optional strict trust gate.
This runner is separate from the frozen v2 campaign comparison.
"""
from __future__ import annotations

import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from . import dsl
from .candidate import FactorCandidate
from .failure_ablation import ARMS, ARM_BY_NAME, AblationArm
from .failure_aware import (CHEAP_FEATURES, CheapPerformanceSurrogate,
                            FailureSurrogate, failure_codes, gate_profile,
                            load_history, select_full_validation,
                            structural_features)
from .static_checks import static_check
from .v2_arms import DSLGPSearcher


def _finite_cheap(metrics: dict) -> bool:
    try:
        return all(metrics.get(k) is not None and math.isfinite(float(metrics[k]))
                   for k in CHEAP_FEATURES)
    except (TypeError, ValueError):
        return False


def _finite_number(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                    default=str) + "\n")
    tmp.replace(path)


def run_development_arm(
    arm: AblationArm, *, seed: int, candidate_budget: int,
    full_budget: int, scope: dict, history_paths: list[str | Path],
    minimum_legality: Callable[[str, dict], dict],
    cheap_evaluate: Callable[[str, dict], dict],
    full_evaluate: Callable[[str, dict], dict],
    strict_trust_gate: Callable[[dict], tuple[bool, str | None]],
    out_dir: str | Path,
    proposal_expressions: list[dict] | None = None,
) -> dict:
    """Run one innovation arm; all learning uses development history only."""
    if arm.name not in ARM_BY_NAME or ARM_BY_NAME[arm.name] != arm:
        raise ValueError("unknown or modified innovation arm")
    if candidate_budget <= 0 or not 0 <= full_budget <= candidate_budget:
        raise ValueError("invalid candidate/full budget")
    proposals = list(proposal_expressions or [])
    if len(proposals) > candidate_budget:
        raise ValueError("LLM proposal count exceeds candidate budget")
    if (scope.get("final_holdout_access_count", 0) != 0
            or scope.get("outer_access_count", 0) != 0):
        raise ValueError("outer/final results may not enter development search")
    for key in ("data_hash", "protocol_sha16", "universe", "date_range",
                "code_version", "fold_id", "evaluator_version"):
        if scope.get(key) is None:
            raise ValueError(f"missing development scope: {key}")
    destination = Path(out_dir)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("innovation-arm output already exists")
    started = datetime.now(timezone.utc)
    history = load_history(
        history_paths, data_hash=scope["data_hash"],
        protocol_sha16=scope["protocol_sha16"], universe=scope["universe"],
        date_range=scope["date_range"], code_version=scope["code_version"],
        before_time=started)
    stage_a = FailureSurrogate().fit(history) if arm.failure_learning else None
    stage_b = CheapPerformanceSurrogate().fit(history) if arm.failure_learning \
        else CheapPerformanceSurrogate()
    searcher = DSLGPSearcher(seed=seed, budget=candidate_budget,
                             cold=min(4, candidate_budget), batch_size=10,
                             n_batches=max(1, candidate_budget // 10), top_arms=6)
    searcher.failure_surrogate = stage_a
    searcher.diversity_weight = 0.1 if arm.diversity_tracking else 0.0
    searcher.diversity_parent_weight = 0.1 if arm.diversity_tracking else 0.0
    searcher.failure_parent_weight = 0.5 if arm.failure_learning else 0.0
    searcher.directed_mutation_base_probability = 0.25
    records: list[dict] = []
    seen: set[str] = set()
    started_perf = time.perf_counter()
    for step in range(candidate_budget):
        if step < len(proposals):
            proposal = proposals[step]
            expression = str(proposal["expression"])
            params = {"direction": int(proposal.get("direction", 1))}
            arm_i, meta = 0, {"op": "llm_proposal", "expr": expression,
                              "model": proposal.get("model"),
                              "source_run_id": proposal.get("source_run_id")}
            method = "llm_proposal"
        else:
            arm_i, params, meta = searcher.next(step)
            expression = (meta or {}).get("expr") or dsl.build(
                dsl.ARMS[arm_i]["name"], params)
            method = "genetic_programming"
        candidate_id = f"{arm.name}:{scope['fold_id']}:{seed}:{step:05d}"
        record = {"candidate_id": candidate_id, "expression": expression,
                  "generation": step, "batch": step // 10, "seed": seed,
                  "parent_ids": list((meta or {}).get("parent_candidate_ids") or []),
                  "search_meta": meta or {}, "arm": arm.name,
                  "stage": "mine", "validation_scope": "mine_only",
                  "full_validation_complete": False,
                  "included_in_attempt_denominator": True,
                  "created_at": datetime.now(timezone.utc).isoformat(),
                  **{key: scope[key] for key in ("data_hash", "protocol_sha16",
                     "universe", "date_range", "code_version", "fold_id",
                     "evaluator_version")}}
        trial_start = time.perf_counter()
        check = static_check(expression)
        if not check["ok"]:
            record.update(status="static_rejected", evaluated=False,
                          rejection_reason=check["reason"])
        else:
            try:
                candidate = FactorCandidate.create(
                    candidate_id=candidate_id, expression=expression,
                    parameters=params, economic_hypothesis_id=str(
                        scope.get("economic_hypothesis_id") or "EXPLORATORY_UNLINKED"),
                    generation_method=method,
                    parent_candidates=record["parent_ids"])
                record.update(candidate.to_ledger_record())
                if candidate.ast_hash in seen:
                    record.update(status="duplicate_rejected", evaluated=False,
                                  rejection_reason="duplicate_within_arm")
                else:
                    seen.add(candidate.ast_hash)
                    legal = minimum_legality(expression, params)
                    if not isinstance(legal, dict) or any(
                        legal.get(k) is not True for k in
                        ("time_valid", "data_valid", "mask_valid")):
                        record.update(status="minimum_legality_rejected",
                                      evaluated=False,
                                      rejection_reason=str((legal or {}).get("reason")
                                                           if isinstance(legal, dict)
                                                           else "invalid_legality_response"))
                    else:
                        cheap = cheap_evaluate(expression, params)
                        metrics = cheap.get("cheap_metrics") or {}
                        if (cheap.get("segment") != "cheap_development"
                                or not _finite_cheap(metrics)
                                or not _finite_number(cheap.get("reward"))):
                            record.update(status="insufficient_cheap_metrics",
                                          evaluated=False,
                                          rejection_reason="invalid_cheap_development_result")
                        else:
                            record.update(evaluated=True, cheap_metrics=metrics,
                                          reward=float(cheap["reward"]),
                                          metrics=dict(cheap.get("metrics") or {}),
                                          estimated_full_cost_s=float(
                                              cheap.get("estimated_full_cost_s", 1.0)))
                            trust_ok, trust_reason = (
                                strict_trust_gate(cheap) if arm.strict_trust
                                else (True, None))
                            if arm.strict_trust and not trust_ok:
                                record.update(status="strict_trust_rejected",
                                              rejection_reason=trust_reason,
                                              reward_update_eligible=False)
                            else:
                                record.update(status="cheap_accepted",
                                              rejection_reason=None,
                                              reward_update_eligible=True)
            except (ValueError, TypeError, KeyError) as exc:
                record.update(status="proposal_invalid", evaluated=False,
                              rejection_reason=f"{type(exc).__name__}: {exc}")
        record["evaluation_cost_s"] = round(time.perf_counter() - trial_start, 6)
        record["tree_depth"] = structural_features(expression)["depth"]
        record["failure_codes"] = failure_codes(record)
        record["trust_profile"] = gate_profile(record)
        records.append(record)
        if method == "genetic_programming":
            searcher.observe(step, arm_i, params, record)
        if (step + 1) % 10 == 0 or step + 1 == candidate_budget:
            print(f"[{arm.name}] evaluated attempts {step + 1}/{candidate_budget}",
                  flush=True)

    full_pool = [r for r in records if r["status"] == "cheap_accepted"]
    candidate_clusters = [r.get("similarity_cluster") for r in records
                          if r.get("similarity_cluster")]
    decisions = select_full_validation(
        full_pool, stage_b, budget=full_budget, rng=random.Random(seed + 104729))
    for full_index, choice in enumerate(decisions, 1):
        record = choice["candidate"]
        record["full_selection"] = {k: v for k, v in choice.items()
                                    if k != "candidate"}
        full_start = time.perf_counter()
        try:
            result = full_evaluate(record["expression"], record["parameters"])
        except Exception as exc:  # complete the attempt ledger before failing the run
            record.update(status="full_evaluation_error",
                          full_validation_complete=False,
                          rejection_reason=f"{type(exc).__name__}: {str(exc)[:240]}")
            record["evaluation_cost_s"] += round(time.perf_counter() - full_start, 6)
            continue
        if (result.get("segment") != "inner_development"
                or type(result.get("full_validation_passed")) is not bool):
            raise ValueError("full evaluator must return an observed inner result")
        record["validation_scope"] = "inner_development"
        record["full_validation_complete"] = True
        record["full_validation_passed"] = result["full_validation_passed"]
        record["validation_metrics"] = result.get("metrics") or {}
        record["rejection_reason"] = result.get("rejection_reason")
        record["status"] = ("full_passed" if result["full_validation_passed"]
                            else "full_rejected")
        record["evaluation_cost_s"] += round(time.perf_counter() - full_start, 6)
        record["failure_codes"] = failure_codes(record)
        record["trust_profile"] = gate_profile(record)
        if full_index % 10 == 0 or full_index == len(decisions):
            print(f"[{arm.name}] inner validations {full_index}/{len(decisions)}",
                  flush=True)

    elapsed = time.perf_counter() - started_perf
    report = {"schema": "failure_aware_development_ablation_v1",
              "claim_scope": "development_only_no_outer_or_final",
              "arm": arm.name, "switches": arm.__dict__, "seed": seed,
              "candidate_budget": candidate_budget,
              "full_budget": full_budget, "attempts": len(records),
              "cheap_accepted": len(full_pool),
              "unique_similarity_clusters": len(set(candidate_clusters)),
              "cluster_coverage_ratio": (len(set(candidate_clusters))
                                         / len(candidate_clusters)
                                         if candidate_clusters else 0.0),
              "full_evaluations": len(decisions),
              "full_evaluation_errors": sum(r["status"] == "full_evaluation_error"
                                            for r in records),
              "full_passed": sum(r.get("full_validation_passed") is True
                                 for r in records),
              "compute_hours": elapsed / 3600,
              "scope": scope,
              "stage_a": (stage_a.reason if stage_a else "disabled"),
              "stage_b": stage_b.reason,
              "history_rows": len(history)}
    destination.mkdir(parents=True, exist_ok=True)
    _write_jsonl(destination / "candidate_ledger.jsonl", records)
    _write_jsonl(destination / "full_selection.jsonl", [
        {"candidate_id": c["candidate"]["candidate_id"],
         **{k: v for k, v in c.items() if k != "candidate"}}
        for c in decisions])
    (destination / "development_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    return report


def run_development_ablation(
    *, seeds: list[int] | tuple[int, ...], candidate_budget: int,
    full_budget: int, scope: dict, history_paths: list[str | Path],
    minimum_legality: Callable[[str, dict], dict],
    cheap_evaluate: Callable[[str, dict], dict],
    full_evaluate: Callable[[str, dict], dict],
    strict_trust_gate: Callable[[dict], tuple[bool, str | None]],
    out_root: str | Path,
    proposal_expressions: list[dict] | None = None,
) -> dict:
    """Execute all five development arms for identical seeds and callbacks."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("nonempty unique seed list required")
    root = Path(out_root)
    planned = [root / arm.name / f"seed{seed}" for arm in ARMS for seed in seeds]
    if any(path.exists() and any(path.iterdir()) for path in planned):
        raise FileExistsError("ablation destination contains an earlier run")
    runs = []
    for arm in ARMS:
        for seed in seeds:
            runs.append(run_development_arm(
                arm, seed=seed, candidate_budget=candidate_budget,
                full_budget=full_budget, scope=scope,
                history_paths=history_paths,
                minimum_legality=minimum_legality,
                cheap_evaluate=cheap_evaluate,
                full_evaluate=full_evaluate,
                strict_trust_gate=strict_trust_gate,
                proposal_expressions=proposal_expressions,
                out_dir=root / arm.name / f"seed{seed}"))
    if (len(runs) != len(ARMS) * len(seeds)
            or {r["attempts"] for r in runs} != {candidate_budget}
            or {r["full_budget"] for r in runs} != {full_budget}):
        raise RuntimeError("A-E common-budget reconciliation failed")
    report = {"schema": "failure_aware_development_ablation_v1",
              "claim_scope": "development_only_no_outer_or_final",
              "seed_list": list(seeds), "candidate_budget": candidate_budget,
              "full_budget": full_budget, "arm_names": [a.name for a in ARMS],
              "scope": scope, "runs": runs,
              "fairness": {"same_callbacks": True,
                           "same_scope": True,
                           "same_seed_list": True,
                           "same_candidate_budget": True,
                           "same_full_budget_cap": True,
                           "all_attempts_accounted": True}}
    root.mkdir(parents=True, exist_ok=True)
    (root / "development_ablation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    return report
