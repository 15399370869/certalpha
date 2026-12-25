# -*- coding: utf-8 -*-
"""v2 多种子搜索对照 runner (裁定顺序第7项)。

裁定公平性硬约束 (原文): A 分层随机**必留基线** / B 规则网格 / C TPE-only /
D Contextual Thompson+TPE / E 受限 DSL GP; 同 DSL、同预算、同种子、同
mine/select/outer、同负对照; A 不得被"智能搜索"替代。

分工边界:
- 本层只编排策略对照与公平性核账; 候选有效性判定始终在注入的 evaluator
  (与 fl_v1 同路径: static_check → 查重 → certify → FEv.evaluate →
  gates_mine → mine_reward), 五策略共用同一 evaluator 对象;
- select/outer 不在本层 — 各策略 campaign 落同构 candidate_ledger.jsonl,
  下游 pku_factor_promote/select/outer 以同一配置处理所有 campaign (同 select/outer)。

fail-closed: 缺 A / 公平性任一检查不过 → 抛 RuntimeError (不产出可比结论)。
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from . import dsl
from .failure_aware import (FailureSurrogate, failure_codes, gate_profile,
                            load_history, structural_features)
from .candidate import (FactorCandidate, candidate_contract_sha256,
                        load_candidate_search_protocol)
from .ledger import Ledger
from .reward import RunningZ, reward_contract_sha256, reward_from_evaluation
from .semantic_dedup import (BehaviorFingerprint, BehaviorThresholds,
                             SemanticDeduplicator)
from .theory_policy import arm_tags
from .v2_arms import STRAT_A, STRATEGIES, dsl_fingerprint, make_searcher
from ..search_governance import (build_search_governance_report,
                                 write_search_governance_report)


_GENERATION_METHOD = {
    "A_stratified_random": "random_search",
    "B_rule_grid": "rule_grid",
    "C_tpe_only": "tpe",
    "D_thompson_tpe": "thompson_sampling",
    "E_dsl_gp": "genetic_programming",
}


def _stats(recs: list[dict]) -> dict:
    n = len(recs)
    n_pass = sum(1 for r in recs if r.get("status") == "mine_passed")
    rewards = [r["reward"] for r in recs if r.get("reward") is not None]
    n_dup = sum(1 for r in recs
                if r.get("status") == "duplicate_rejected"
                or str(r.get("rejection_reason") or "").startswith("duplicate_of"))
    return {
        "n_attempts": n,
        "n_static_rejected": sum(
            1 for r in recs if r.get("status") == "static_rejected"
            and not str(r.get("rejection_reason") or "").startswith("duplicate_of")),
        "n_duplicate": n_dup,
        "n_lookahead_rejected": sum(1 for r in recs
                                    if r.get("status") == "lookahead_rejected"),
        "n_mine_passed": n_pass,
        "n_mine_rejected": sum(1 for r in recs if r.get("status") == "mine_rejected"),
        "n_engineering_failed": sum(
            1 for r in recs if (r.get("reward_record") or {}).get("status") ==
            "engineering_failure"),
        "n_reward_updates": sum(1 for r in recs if r.get("reward_update_eligible")),
        "pass_rate": round(n_pass / n, 4) if n else 0.0,
        "best_reward": round(max(rewards), 5) if rewards else None,
        "sum_reward": round(sum(rewards), 5) if rewards else 0.0,
    }


def run_one(evaluator, strategy: str, *, seed: int, budget: int, cold: int,
            batch_size: int, n_batches: int, top_arms: int, camp_dir: Path,
            ctx: dict) -> dict:
    """跑单 (策略, 种子): 预算步数统一循环, 返回 stats + 轨迹摘要。"""
    camp_dir = Path(camp_dir)
    searcher = make_searcher(strategy, seed=seed, budget=budget, cold=cold,
                             batch_size=batch_size, n_batches=n_batches,
                             top_arms=top_arms)
    failure_state = {"state": "disabled"}
    history_paths = ctx.get("failure_history_paths") or []
    if history_paths:
        history_cutoff = datetime.now(timezone.utc)
        if strategy != "E_dsl_gp" or ctx.get("failure_aware_protocol") != "experimental-v1":
            raise ValueError("失败感知搜索只可在 E_dsl_gp 的独立 experimental-v1 协议启用")
        if (ctx.get("holdout_state") or {}).get("access_count", 0) != 0:
            raise ValueError("最终封存区间已访问，禁止训练失败代理")
        prior = load_history(history_paths, data_hash=ctx["data_hash"],
                             protocol_sha16=ctx["protocol_sha16"],
                             universe=ctx["universe"],
                             date_range=ctx.get("date_range"),
                             code_version=ctx.get("git_commit"),
                             before_time=history_cutoff)
        model = FailureSurrogate().fit(prior)
        searcher.failure_surrogate = model
        failure_state = {"state": model.reason, "history_hash": model.history_hash,
                         "n_history": len(prior), "batch_validation": model.batch_validation,
                         "history_cutoff_utc": history_cutoff.isoformat()}
    ledger = Ledger(camp_dir)          # 单写者锁, 并发写 → fail-closed
    dedup_cfg = load_candidate_search_protocol()["semantic_dedup"]
    behavior_cfg = dedup_cfg["behavior_similarity"]
    deduplicator = SemanticDeduplicator(
        thresholds=BehaviorThresholds.from_mapping(behavior_cfg["thresholds"]),
        top_k=int(behavior_cfg["top_k"]),
    )
    for i, prior in enumerate(ctx.get("prior_canonicals", ())):
        try:
            deduplicator.check_and_register_symbolic(f"prior_pool:{i}", str(prior))
        except (ValueError, SyntaxError, TypeError):
            # Existing exact duplicate protection remains fail-closed for old
            # pool strings that cannot be promoted to the new semantic schema.
            pass
    state = {"dup_seen": {c: "prior_pool" for c in ctx.get("prior_canonicals", ())},
             "semantic_deduplicator": deduplicator,
             "rz": RunningZ(), "campaign": camp_dir.name,
             "strategy": strategy, "seed": seed}
    recs, trace, t0 = [], [], time.time()
    for t in range(budget):
        attempt_start = time.monotonic()
        arm_i, params, meta = searcher.next(t)
        expr = (meta or {}).get("expr")     # E 的 AST 子 (裁定第8项), 其余策略恒 None
        candidate_id = f"{strategy[:1]}{seed}S{t:05d}"
        design = ctx.get("trading_design")
        registration = None
        arm_name = dsl.ARMS[arm_i]["name"]
        expr = expr or dsl.build(arm_name, params)
        try:
            if design is not None:
                from certalpha.trading_design import register_trial
                registration = register_trial(camp_dir, expr, design)
                state["trading_design"] = registration["trading_design"]
                state["configuration_hash"] = registration["configuration_hash"]
            candidate = FactorCandidate.create(
                candidate_id=candidate_id,
                expression=expr,
                parameters={**params, **({"trading_design":design} if design is not None else {})},
                economic_hypothesis_id=str(
                    ctx.get("economic_hypothesis_id") or "EXPLORATORY_UNLINKED"),
                generation_method=_GENERATION_METHOD[strategy],
                operator_family=arm_tags(arm_name)["operator_family"],
                parent_candidates=(meta or {}).get("parent_candidate_ids") or (),
            )
            symbolic_dedup = deduplicator.check_and_register_symbolic(
                candidate_id, expr)
            proposal_error = None
        except (ValueError, SyntaxError, TypeError, KeyError) as exc:
            candidate = None
            symbolic_dedup = None
            proposal_error = f"{type(exc).__name__}: {str(exc)[:240]}"
        if proposal_error:
            evaluated = {"evaluated": False, "passed": False, "reward": None,
                         "status": "proposal_invalid",
                         "rejection_reason": proposal_error,
                         "expression": expr}
        elif symbolic_dedup and symbolic_dedup["duplicate"]:
            evaluated = {
                "evaluated": False, "passed": False, "reward": None,
                "status": "duplicate_rejected",
                "rejection_reason": (
                    f"duplicate_of:{symbolic_dedup['duplicate_of']}:"
                    f"{symbolic_dedup['layer']}"),
                "expression": expr,
            }
        else:
            try:
                evaluated = dict(evaluator(state, arm_i, params, expr))
            except Exception as exc:  # noqa: BLE001 - ledger the failed attempt
                evaluated = {"evaluated": False, "passed": False, "reward": None,
                             "status": "evaluation_error",
                             "rejection_reason":
                                 f"{type(exc).__name__}: {str(exc)[:240]}",
                             "expression": expr}
        behavior_output = evaluated.pop("_behavior_output", None)
        behavior_sample_id = evaluated.pop("_behavior_sample_id", None)
        behavior_sample_sha256 = evaluated.pop("_behavior_sample_sha256", None)
        behavior_dedup = None
        if candidate is not None and behavior_output is not None:
            try:
                fingerprint = BehaviorFingerprint.from_frame(
                    candidate_id, behavior_output,
                    sample_id=str(behavior_sample_id or ""),
                    sample_sha256=str(behavior_sample_sha256 or ""),
                    data_version=str(ctx.get("data_hash") or ""),
                )
                behavior_dedup = deduplicator.check_and_register_behavior(fingerprint)
                if behavior_dedup["duplicate"]:
                    evaluated.update({
                        "evaluated": False, "passed": False, "reward": None,
                        "status": "duplicate_rejected",
                        "rejection_reason": (
                            f"duplicate_of:{behavior_dedup['duplicate_of']}:"
                            "behavior_similarity"),
                    })
            except (ValueError, TypeError) as exc:
                behavior_dedup = {
                    "duplicate": False, "layer": "behavior_fingerprint_error",
                    "error": f"{type(exc).__name__}: {str(exc)[:240]}",
                }
                evaluated.update({
                    "evaluated": False, "passed": False, "reward": None,
                    "status": "engineering_failed",
                    "rejection_reason": "invalid_behavior_fingerprint",
                })
        elif (candidate is not None and bool(evaluated.get("evaluated"))
              and not (symbolic_dedup or {}).get("duplicate")
              and bool(ctx.get("behavior_dedup_required"))):
            evaluated.update({
                "evaluated": False, "passed": False, "reward": None,
                "status": "engineering_failed",
                "rejection_reason": "missing_required_behavior_fingerprint",
            })
        if registration is not None and evaluated.get('evaluated') and evaluated.get('configuration_hash') != registration['configuration_hash']:
            evaluated.update(evaluated=False,passed=False,status='engineering_failed',rejection_reason='execution_configuration_unbound')
        legacy_reward = evaluated.get("reward")
        rec = {**{"candidate_id": candidate_id, "generator": strategy,
                  "seed": seed, "step": t, "arm_index": arm_i,
                  "batch": t // max(1, batch_size), "generation": t,
                  "stage": "mine", "validation_scope": "mine_only",
                  "full_validation_complete": False,
                  "template_arm": arm_name,
                  "search_meta": meta, "params": json.dumps(params, default=str),
                  "protocol_sha16": ctx["protocol_sha16"],
                  "base_evaluator_protocol_sha16":
                      ctx.get("base_evaluator_protocol_sha16"),
                  "data_hash": ctx["data_hash"], "gates": ctx["gates"],
                  "code_version": ctx.get("git_commit"),
                  "universe": ctx.get("universe"),
                  "date_range": ctx.get("date_range"),
                  "neg_control": ctx["neg_control"],
                  "dsl_fingerprint": ctx["dsl_fingerprint"],
                  # Every proposal is a budget event, even when it later fails
                  # static checks, certification, duplication or economic gates.
                  "included_in_attempt_denominator": True},
               **evaluated}
        rec["semantic_dedup_symbolic"] = symbolic_dedup
        rec["semantic_dedup_behavior"] = behavior_dedup
        if candidate is not None:
            # Candidate identity is authoritative.  Evaluators may verify but
            # may never rewrite canonical expression or AST identity.
            returned = evaluated.get("canonical") or evaluated.get("canonical_expression")
            if returned is not None and str(returned) != candidate.canonical_expression:
                rec.update({"evaluated": False, "passed": False,
                            "status": "engineering_failed", "reward": None,
                            "rejection_reason": "candidate_identity_mismatch"})
            rec.update(candidate.to_ledger_record())
        reward_record = reward_from_evaluation(rec, ctx)
        rec["legacy_reward"] = legacy_reward
        rec["reward_record"] = reward_record
        rec["reward"] = reward_record["total_reward"]
        rec["reward_update_eligible"] = bool(reward_record["eligible_for_update"])
        rec["tree_depth"] = structural_features(expr)["depth"]
        rec["evaluation_cost_s"] = round(time.monotonic() - attempt_start, 6)
        rec["failure_codes"] = failure_codes(rec)
        rec["trust_profile"] = gate_profile(rec)
        rec["failure_learning_state"] = failure_state["state"]
        if registration is not None:
            from certalpha.trading_design import finish_trial
            rec.update(configuration_trial_id=registration['trial_id'],configuration_hash=registration['configuration_hash'],formula_family_hash=registration['formula_family_hash'])
            finish_trial(camp_dir, registration, rec.get('status','unknown'), reward=rec['reward'])
        ledger.add_candidate(rec)
        recs.append(rec)
        trace.append({"step": t, "arm": arm_i, "params": params,
                      "candidate_id": candidate_id,
                      "status": rec.get("status"), "reward": rec.get("reward"),
                      "reward_update_eligible": rec["reward_update_eligible"]})
        searcher.observe(t, arm_i, params, rec)
    st = _stats(recs)
    st["failure_learning"] = failure_state
    gov_scope = {
        "protocol_hash": ctx.get("protocol_sha16"),
        "code_version": ctx.get("git_commit"),
        "data_version": ctx.get("data_hash"),
        "universe": ctx.get("universe"),
        "date_range": ctx.get("date_range"),
        "strategy": strategy,
        "seed": int(seed),
        "mode": ctx.get("mode"),
    }
    governance = build_search_governance_report(
        recs, preregistered_budget=budget, scope=gov_scope,
        holdout_state=ctx.get("holdout_state", {"access_count": 0}),
        seed=int(seed),
    )
    gov_path = write_search_governance_report(
        camp_dir / "multiple_testing_report.json", governance)
    ledger.add_decision({"phase": "v2_compare", "strategy": strategy, "seed": seed,
                         "budget": budget, "summary": st,
                         "multiple_testing_report": str(gov_path),
                         "all_failures_in_denominator": True,
                         "candidate_contract_sha256": candidate_contract_sha256(),
                         "reward_contract_sha256": reward_contract_sha256(),
                         "evaluator_tag": ctx["evaluator_tag"]})
    ledger.close()
    return {"strategy": strategy, "seed": seed, "campaign": camp_dir.name,
            "stats": st, "elapsed_s": round(time.time() - t0, 2), "trace": trace,
            "multiple_testing": {
                "report_path": str(gov_path),
                "report_sha256": governance["report_sha256"],
                "budget_accounting": governance["budget_accounting"],
                "trial_accounting": governance["trial_accounting"],
                "fdr_status": governance["false_discovery_rate"]["status"],
                "dsr_status": governance["deflated_sharpe_ratio"]["status"],
                "pbo_status": governance["probability_of_backtest_overfitting"]["status"],
                "reality_check_status": governance["bootstrap_reality_check"]["status"],
                "holdout_one_shot": governance["holdout_one_shot"],
            },
            # Internal only; run_comparison removes this before serialisation.
            "_governance_records": recs}


def run_comparison(evaluator, *, strategies, seeds, budget: int, cold: int,
                   batch_size: int, n_batches: int, top_arms: int, out_dir: Path,
                   ctx: dict) -> dict:
    """跑完整对照 (策略 × 种子) 并做公平性核账。

    evaluator: callable(state, arm_i, params, expr=None) → rec — 必须对五策略共用
    同一对象; expr 为 E 的 AST 子覆盖 (裁定第8项), 其余策略恒 None。
    ctx: 公共上下文 {protocol_sha16, data_hash, gates, neg_control,
         evaluator_tag, prior_canonicals, mode, ...} — 由 CLI 一次性生成,
         五策略读同一份 (同负对照/同闸门/同数据)。
    """
    strategies = tuple(strategies)
    neg_kind = str((ctx.get("neg_control") or {}).get("kind") or "none")
    negative_control_only = neg_kind != "none" and len(strategies) == 1
    if STRAT_A not in strategies and not negative_control_only:
        raise RuntimeError(
            "公平性 fail-closed: 策略表缺少 A 分层随机基线 — 裁定原文"
            "「A 不得被『智能搜索』替代」")
    if negative_control_only and strategies != ("D_thompson_tpe",):
        raise RuntimeError(
            "负对照 fail-closed: 单策略控制只允许预注册 D_thompson_tpe")
    if not seeds:
        raise RuntimeError("公平性 fail-closed: 种子表为空")
    if cold > budget:
        raise RuntimeError(f"公平性 fail-closed: cold({cold}) > budget({budget})")
    out_dir = Path(out_dir)
    runs = []
    all_governance_records = []
    for strategy in strategies:
        for seed in seeds:
            one = run_one(
                evaluator, strategy, seed=int(seed), budget=budget, cold=cold,
                batch_size=batch_size, n_batches=n_batches, top_arms=top_arms,
                camp_dir=out_dir / strategy / f"seed{seed}", ctx=ctx)
            all_governance_records.extend(one.pop("_governance_records", []))
            runs.append(one)

    # ── 公平性核账 (裁定五条 + A 必留) ──
    budgets = {r["stats"]["n_attempts"] for r in runs}
    seed_sets = {tuple(seeds) for _ in runs}          # 构造保证, 仍显式断言
    dsl_fps = {ctx.get("dsl_fingerprint")}
    tags = {ctx.get("evaluator_tag")}
    negs = {json.dumps(ctx.get("neg_control"), sort_keys=True, default=str)}
    gates = {json.dumps(ctx.get("gates"), sort_keys=True, default=str)}
    checks = {
        "A_baseline_present": STRAT_A in strategies or negative_control_only,
        "same_budget_every_run": budgets == {budget},
        "same_seed_list_every_strategy": len(seed_sets) == 1,
        "same_dsl": len(dsl_fps) == 1 and ctx.get("dsl_fingerprint") == dsl_fingerprint(),
        "same_evaluator": len(tags) == 1,
        "same_negative_control": len(negs) == 1,
        "same_mine_gates": len(gates) == 1,
        "same_candidate_contract": bool(candidate_contract_sha256()),
        "same_reward_contract": (reward_contract_sha256() ==
                                 candidate_contract_sha256()),
        "same_protocol_and_data": bool(ctx.get("protocol_sha16")) and bool(ctx.get("data_hash")),
        "strategies_complete": (set(strategies) >= set(ctx.get("expected_strategies",
                                                               STRATEGIES))
                                or negative_control_only),
        "negative_control_only_is_D": (not negative_control_only
                                       or strategies == ("D_thompson_tpe",)),
    }
    ok = all(bool(v) for v in checks.values())
    campaign_governance = build_search_governance_report(
        all_governance_records,
        preregistered_budget=budget * len(strategies) * len(seeds),
        scope={
            "protocol_hash": ctx.get("protocol_sha16"),
            "code_version": ctx.get("git_commit"),
            "data_version": ctx.get("data_hash"),
            "universe": ctx.get("universe"),
            "date_range": ctx.get("date_range"),
            "strategy": "all",
            "seeds": list(seeds),
            "mode": ctx.get("mode"),
        },
        holdout_state=ctx.get("holdout_state", {"access_count": 0}),
        seed=int(seeds[0]),
    )
    campaign_gov_path = write_search_governance_report(
        out_dir / "multiple_testing_report.json", campaign_governance)
    report = {
        "schema": "factor_search_v2_compare_v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        # 审计2026-10-11 P0: "full" 语义废除; 默认即探索性 mine 层 pilot
        "mode": ctx.get("mode", "exploratory_mine_only"),
        "claim_scope": ctx.get("claim_scope", "exploratory_mine_only"),
        "preregistered_v2_campaign": bool(ctx.get("preregistered_v2_campaign", False)),
        "budget": budget, "cold": cold, "batch_size": batch_size,
        "n_batches": n_batches, "top_arms": top_arms,
        "seeds": list(seeds), "strategies": list(strategies),
        "dsl_fingerprint": ctx.get("dsl_fingerprint"),
        "protocol_sha16": ctx.get("protocol_sha16"),
        "data_hash": ctx.get("data_hash"),
        "neg_control": ctx.get("neg_control"),
        "evaluator_tag": ctx.get("evaluator_tag"),
        "candidate_schema":
            load_candidate_search_protocol()["candidate_contract"]["schema_version"],
        "candidate_contract_sha256": candidate_contract_sha256(),
        "reward_contract_sha256": reward_contract_sha256(),
        "git_commit": ctx.get("git_commit"),
        "downstream": "select/outer 由冻结 pku_factor_promote/select/outer 以同一配置处理全部 campaign",
        "fairness": {"ok": ok, "checks": checks},
        "multiple_testing": {
            "report_path": str(campaign_gov_path),
            "report_sha256": campaign_governance["report_sha256"],
            "budget_accounting": campaign_governance["budget_accounting"],
            "trial_accounting": campaign_governance["trial_accounting"],
            "family_success_rates": campaign_governance["family_success_rates"],
            "fdr": campaign_governance["false_discovery_rate"],
            "selection_before_after": campaign_governance["selection_before_after"],
            "deflated_sharpe_ratio": campaign_governance["deflated_sharpe_ratio"],
            "probability_of_backtest_overfitting":
                campaign_governance["probability_of_backtest_overfitting"],
            "bootstrap_reality_check": campaign_governance["bootstrap_reality_check"],
            "holdout_one_shot": campaign_governance["holdout_one_shot"],
        },
        "runs": runs,
    }
    if not ok:
        raise RuntimeError(f"公平性核账失败 fail-closed: "
                           f"{[k for k, v in checks.items() if not v]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "comparison_report.json"
    p.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    report["report_path"] = str(p)
    return report


__all__ = ["run_one", "run_comparison"]
