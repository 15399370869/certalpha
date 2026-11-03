"""Frozen CSMAR development pilot for label, seed and diversity ablations.

This is deliberately separate from the preregistered v2 campaign. Its later
calendar slice was previously visible to researchers and is not independent.
No simulated portfolio return or factor acceptance is inferred from RankIC.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from certalpha import pku_data
from certalpha.accepted_factor_library import AcceptedFactorLibrary
from certalpha.evaluation_protocol import bind_protocol, content_hash
from certalpha.factor_diversity import daily_cross_section_similarity
from certalpha.factor_search import dsl
from certalpha.factor_search.static_checks import build_probe_context, certify, static_check
from certalpha.factor_search.v2_arms import STRAT_A, STRAT_E, make_searcher
from certalpha.manifests import code_hash_live
from certalpha.orchestrator import compile_expression
from certalpha.pku_factor_runtime import FactorSpec, build_multifield_panel
from certalpha.prescreen import daily_rank_ic


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "CertAlpha_four_experiments_20261023"
CONTRACT = OUT / "contract_v2.json"
TRAIN_END = "2021-12-31"
EVAL_START = "2022-01-10"  # >=5 trading-day embargo after train
EVAL_END = "2023-08-07"
SEEDS = [101, 102, 103]
BUDGET = 12
MIN_TRAIN_DAYS = 80
MIN_EVAL_DAYS = 80
MIN_STOCKS = 30
BLOCK_DAYS = 20
NOVELTY_THRESHOLD = 0.15


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def frozen_body() -> dict:
    return {
        "schema_version": "certalpha-four-experiments-development-pilot/1.0.0",
        "status": "frozen_before_results",
        "code_sha256": file_sha(Path(__file__)),
        "package_code_hash": code_hash_live(),
        "data_hash": pku_data.batch_data_manifest_hash(),
        "protocol_ref": "pku_csmar_exploration@1.0.0",
        "universe": "pku_all_a_point_in_time_with_known_tradability",
        "training_end": TRAIN_END, "evaluation_start": EVAL_START,
        "evaluation_end": EVAL_END,
        "seeds": SEEDS, "generated_attempts_per_arm_seed": BUDGET,
        "label_control": "permute_complete_20_trading_day_training_blocks_only",
        "comparison_arms": {
            "A": {"genetic_algorithm": False, "diversity": False},
            "B": {"genetic_algorithm": True, "diversity": False},
            "C": {"genetic_algorithm": False, "diversity": True},
            "D": {"genetic_algorithm": True, "diversity": True},
        },
        "same_budget": True, "same_training_label_and_evaluation_label": True,
        "selection": "top_two_nonduplicate_positive_training_rankic",
        "quality_floor": {"min_train_days": MIN_TRAIN_DAYS,
                          "min_eval_days": MIN_EVAL_DAYS,
                          "min_cross_section_stocks": MIN_STOCKS},
        "diversity_gate": {"mean_abs_daily_rank_corr_novelty_min": NOVELTY_THRESHOLD,
                           "fit_window": "training_only"},
        "primary_mechanism_metrics": [
            "generated_attempts", "valid_candidates", "selected_unique_outputs",
            "mean_selected_evaluation_rankic", "negative_control_pass_rate"],
        "portfolio_utility": "net strategy return unavailable in this pilot; insufficient",
        "independence": "historical_development_split_not_independent",
        "claim_boundary": (
            "A/B/C are small engineering experiments on previously used historical data. "
            "D requires an accepted baseline and a frozen executable portfolio protocol; "
            "neither may be fabricated from RankIC."),
    }


def freeze() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    body = frozen_body()
    doc = {**body, "contract_sha256": content_hash(body)}
    if CONTRACT.exists():
        if json.loads(CONTRACT.read_text(encoding="utf-8")) != doc:
            raise RuntimeError("existing experiment contract differs; refuse overwrite")
    else:
        CONTRACT.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc


def verify_contract() -> dict:
    doc = json.loads(CONTRACT.read_text(encoding="utf-8"))
    body = {k: v for k, v in doc.items() if k != "contract_sha256"}
    if doc.get("contract_sha256") != content_hash(body) or body != frozen_body():
        raise RuntimeError("frozen contract, code or data changed; fail closed")
    return doc


def block_permute_training(labels: pd.DataFrame, seed: int) -> pd.DataFrame:
    out = labels.copy()
    complete = (len(labels) // BLOCK_DAYS) * BLOCK_DAYS
    blocks = np.arange(complete).reshape(-1, BLOCK_DAYS)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(blocks))
    out.iloc[:complete] = labels.iloc[blocks[order].ravel()].to_numpy()
    return out


def run() -> dict:
    contract = verify_contract()
    panel = build_multifield_panel("train", end=EVAL_END).loc[:EVAL_END]
    close = pku_data.load_panel("train", "close").loc[:EVAL_END]
    member = pku_data.load_panel("train", "universe_member").loc[:EVAL_END]
    tradable = pku_data.load_panel("train", "is_tradable").loc[:EVAL_END]
    limit_up = pku_data.load_panel("train", "flag_limit_up").loc[:EVAL_END]
    _, labels = pku_data.development_forward_returns(close, horizon=5)
    eligible = (member.fillna(False).astype(bool) &
                tradable.fillna(False).astype(bool) &
                limit_up.eq(0).fillna(False) & np.isfinite(close))
    train_dates = close.index[close.index <= TRAIN_END]
    eval_dates = close.index[(close.index >= EVAL_START) & (close.index <= EVAL_END)]
    if len(train_dates) < 200 or len(eval_dates) < 100:
        raise RuntimeError("frozen calendar split lacks data")
    binding = bind_protocol(
        contract["protocol_ref"], universe_id="pku_all_a",
        universe_type="point_in_time", data_source="pku_csmar",
        date_start=str(close.index.min().date()),
        date_end=str(close.index.max().date()), code_hash=code_hash_live(),
        data_hash=pku_data.batch_data_manifest_hash())
    probe = build_probe_context(panel, close.index, train_dates[-1],
                                contract["data_hash"])
    cache: dict[str, dict] = {}
    errors: dict[str, str] = {}

    def output_for(expr: str) -> dict:
        if expr not in cache:
            check = static_check(expr)
            if not check["ok"]:
                raise ValueError("static:" + str(check["reason"]))
            proof = certify(expr, probe)
            if not proof["ok"]:
                raise ValueError("prefix_probe:" + str(proof))
            raw = compile_expression(FactorSpec(expr), panel)(panel)
            scored = raw.reindex_like(close).where(eligible)
            cache[expr] = {"output": scored,
                           "prefix_probe_expression_hash": proof.get("expression_hash")}
        return cache[expr]

    def one(arm: str, seed: int, shuffled: bool) -> dict:
        ga = arm in ("B", "D")
        diversity = arm in ("C", "D")
        strategy = STRAT_E if ga else STRAT_A
        searcher = make_searcher(strategy, seed=seed, budget=BUDGET, cold=4,
                                 batch_size=4, n_batches=2, top_arms=3)
        train_label = block_permute_training(labels.loc[train_dates], seed + 1000) if shuffled else labels.loc[train_dates]
        admitted: dict[str, pd.DataFrame] = {}
        seen_exact: set[str] = set()
        trials: list[dict] = []
        for step in range(BUDGET):
            arm_i, params, meta = searcher.next(step)
            expr = (meta or {}).get("expr") or dsl.build(dsl.ARMS[arm_i]["name"], params)
            row = {"step": step, "expression": expr, "direction": int(params["direction"]),
                   "generation_meta": meta, "seed": seed, "arm": arm,
                   "label_control": shuffled, "status": "failed"}
            try:
                if expr in seen_exact:
                    row["reason"] = "exact_duplicate"
                    trials.append(row)
                    continue
                seen_exact.add(expr)
                output = output_for(expr)["output"] * int(params["direction"])
                mine = output.loc[train_dates]
                daily = daily_rank_ic(mine, train_label, min_stocks=MIN_STOCKS).dropna()
                if len(daily) < MIN_TRAIN_DAYS:
                    raise ValueError("insufficient_train_rankic_days")
                row["train_rankic"] = float(daily.mean())
                row["train_rankic_days"] = int(len(daily))
                if diversity and admitted:
                    peers = [daily_cross_section_similarity(mine, prior,
                             min_common_stocks=MIN_STOCKS, min_common_days=MIN_TRAIN_DAYS)
                             for prior in admitted.values()]
                    valid = [p["mean_abs_cross_section_rank_corr"] for p in peers
                             if p["status"] == "computed"]
                    if len(valid) != len(admitted):
                        raise ValueError("diversity_comparison_insufficient")
                    row["nearest_train_similarity"] = float(max(valid))
                    if 1.0 - max(valid) < NOVELTY_THRESHOLD:
                        row.update(status="diversity_rejected", reason="near_duplicate")
                        trials.append(row)
                        continue
                admitted[expr] = mine
                row["status"] = "evaluated"
                eval_ic = daily_rank_ic(output.loc[eval_dates], labels.loc[eval_dates],
                                        min_stocks=MIN_STOCKS).dropna()
                row["evaluation_rankic_days"] = int(len(eval_ic))
                row["evaluation_rankic"] = (float(eval_ic.mean())
                                            if len(eval_ic) >= MIN_EVAL_DAYS else None)
                reward = float(daily.mean())
                searcher.observe(step, arm_i, params, {
                    "candidate_id": f"{arm}-{seed}-{step}", "expression": expr,
                    "evaluated": True, "passed": reward > 0,
                    "status": "mine_passed" if reward > 0 else "mine_rejected",
                    "reward_update_eligible": True, "reward": reward})
            except Exception as exc:
                row["reason"] = f"{type(exc).__name__}:{str(exc)[:160]}"
                errors[row["reason"]] = errors.get(row["reason"], 0) + 1
            trials.append(row)
        selected = sorted((r for r in trials if r["status"] == "evaluated" and
                           r["train_rankic"] > 0),
                          key=lambda r: -r["train_rankic"])[:2]
        valid_eval = [r["evaluation_rankic"] for r in selected
                      if r["evaluation_rankic"] is not None]
        return {"arm": arm, "seed": seed, "label_control": shuffled,
                "generated_attempts": BUDGET,
                "evaluated_unique_candidates": sum(r["status"] == "evaluated" for r in trials),
                "selected": [{k: r.get(k) for k in
                              ("expression", "direction", "train_rankic",
                               "evaluation_rankic", "evaluation_rankic_days")}
                             for r in selected],
                "mean_selected_evaluation_rankic":
                    float(np.mean(valid_eval)) if valid_eval else None,
                "trials": trials}

    runs = [one(arm, seed, False) for arm in "ABCD" for seed in SEEDS]
    controls = [one("D", seed, True) for seed in SEEDS]
    accepted = AcceptedFactorLibrary(ROOT / "accepted_factor_library")
    accepted_count = len(accepted.load_all_outputs())
    summary = {
        "schema_version": "certalpha-four-experiments-result/1.0.0",
        "contract_sha256": contract["contract_sha256"],
        "protocol_binding_hash": binding["binding_hash"],
        "experiment_A": {
            "control_type": "20_day_block_permuted_training_labels",
            "comparison_arm": "D", "seeds": SEEDS,
            "negative_control_selected_count": sum(len(r["selected"]) for r in controls),
            "real_label_selected_count": sum(len(r["selected"]) for r in runs if r["arm"] == "D"),
            "interpretation": "engineering_negative_control_not_independent_validity"},
        "experiment_B": {"seeds": SEEDS,
                         "per_seed_arm_results": [
                             {k: r[k] for k in ("arm", "seed", "mean_selected_evaluation_rankic")}
                             for r in runs],
                         "portfolio_stability": "insufficient_no_executable_net_return_series"},
        "experiment_C": {"arms": "A=no_GA_no_diversity,B=GA_no_diversity,C=no_GA_diversity,D=GA_diversity",
                         "equal_generated_budget_per_arm_seed": BUDGET,
                         "main_runs": 12,
                         "independent_value": "insufficient_development_history_only"},
        "experiment_D": {"status": "insufficient" if accepted_count == 0 else "not_run",
                         "accepted_library_count": accepted_count,
                         "reason": "accepted_factor_library_empty" if accepted_count == 0
                         else "frozen_executable_portfolio_returns_required",
                         "delta_U": None},
        "runs": runs, "label_controls": controls, "error_counts": errors,
        "unique_certified_expression_count": len(cache),
        "independent_evidence": False,
        "claim_boundary": contract["claim_boundary"],
    }
    # A long search is not admissible if another task edits its evaluator or
    # source data while it is running. Recheck before sealing results.
    verify_contract()
    summary["result_sha256"] = content_hash(summary)
    out = OUT / "results.json"
    if out.exists():
        raise FileExistsError("results already exist; refuse silent replacement")
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"result_path": str(out), "result_sha256": summary["result_sha256"],
            "unique_certified_expression_count": len(cache),
            "negative_control_selected_count":
                summary["experiment_A"]["negative_control_selected_count"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = ap.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), ensure_ascii=False, indent=2))
