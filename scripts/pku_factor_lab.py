# -*- coding: utf-8 -*-
"""pku_factor_lab — FactorLab mine 阶段主编排 (factor_lab_v1)。

流程 (协议 factor_lab_protocol_v1.json, 预算/阈值只从协议读, CLI 不可覆盖):
  冷启动分层随机 40 → 8 批 ×10 (Contextual TS 选臂 + TPE 选参数) → 候选表冻结 →
  select 由 pku_factor_promote.py 单独跑一次 (本脚本不接触 select/outer)。
每候选: 静态检查 → 活动内+4池查重 → certify_isolated 前视认证 → mine 度量 →
奖励/门槛 → 双账本 (candidate_ledger.jsonl / decision_trace.jsonl)。
fail-closed: 协议快照不符 / 折部分进度 / D2 冻结件哈希漂移 → abort。
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from certalpha.factor_search import dsl  # noqa: E402
from certalpha.factor_search.bandit import ContextualThompson  # noqa: E402
from certalpha.factor_search.canonicalize import canonicalize  # noqa: E402
from certalpha.factor_search.ledger import Ledger  # noqa: E402
from certalpha.factor_search.reward import (RunningZ, gates_mine,  # noqa: E402
                                            mine_reward, stability)
from certalpha.factor_search.static_checks import build_probe_context, certify, \
    static_check  # noqa: E402
from certalpha.factor_search.tpe import DiscreteTPE  # noqa: E402
import pku_factor_evaluate as FEv  # noqa: E402

PROTOCOL_P = REPO / "profiles/pku_certalpha/factor_lab_protocol_v1.json"
LAB_ROOT = REPO / "certalpha_runs/pku_factor_lab"
SEED = 42
FROZEN_GUARD = ["certalpha_runs/pku_ml/pku_oof_v1/model_freeze.json"] + [
    f"certalpha_runs/pku_ml/pku_oof_v1/alpha/fold{k}_selected.json"
    for k in (1, 2, 3, 4)]


def sha16(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def frozen_guard() -> dict[str, str]:
    missing = [p for p in FROZEN_GUARD if not (REPO / p).is_file()]
    if missing:
        raise RuntimeError("frozen discipline: required D2 artifact missing: " + ", ".join(missing))
    return {p: sha16(REPO / p) for p in FROZEN_GUARD}


_LOGF: Path | None = None


def log(msg: str) -> None:
    print(msg, flush=True)
    if _LOGF is not None:
        with _LOGF.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="pku_oof_v1")
    ap.add_argument("--campaign", default="fl_v1")
    ap.add_argument("--folds", default="1,2,3,4")
    args = ap.parse_args()
    folds = [int(x) for x in args.folds.split(",")]
    t_start = time.time()

    proto = json.loads(PROTOCOL_P.read_text(encoding="utf-8"))
    p_sha = sha16(PROTOCOL_P)
    # 协议 ↔ 代码对齐 fail-closed
    from certalpha.factor_search import static_checks as SC
    assert dsl.N_ARMS == len(proto["dsl"]["arms"]), "协议臂数≠DSL"
    assert SC.MAX_DEPTH == proto["dsl"]["max_depth"], "深度上限协议≠静态检查"
    assert SC.MAX_OPS == proto["dsl"].get("max_ops_complexity", SC.MAX_OPS)
    B = proto["budget_per_fold"]
    COLD, NB, BS = B["cold_start"], B["search_batches"], B["batch_size"]
    EXP = FEv.RUNS / args.exp
    CAMP = LAB_ROOT / args.campaign
    snap = CAMP / "protocol_snapshot.json"
    if snap.exists():
        old = json.loads(snap.read_text(encoding="utf-8"))
        if old.get("protocol_sha16") != p_sha:
            sys.exit(f"[lab] fail-closed: 协议快照不符 {old.get('protocol_sha16')} != {p_sha}")
    else:
        CAMP.mkdir(parents=True, exist_ok=True)
        snap.write_text(json.dumps({"protocol_sha16": p_sha, "protocol": proto},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    (CAMP / "logs").mkdir(parents=True, exist_ok=True)
    global _LOGF
    _LOGF = CAMP / "logs" / "run.log"
    progress_p = CAMP / "fold_progress.json"
    done_folds = set(json.loads(progress_p.read_text(encoding="utf-8"))) \
        if progress_p.exists() else set()
    guard_before = frozen_guard()

    # 输入清单 (启动时冻结)
    data_hash = str(FEv.tm.load_registered_parquet(
        FEv.tm.DATA / "factory/candidates.parquet", columns=["data_hash"]
    )["data_hash"].iloc[0])
    inputs = {"protocol_sha16": p_sha, "script_sha16": sha16(Path(__file__)),
              "evaluate_sha16": sha16(REPO / "scripts/pku_factor_evaluate.py"),
              "data_hash": data_hash,
              "incumbent_selected_sha16": {
                  f"fold{k}": sha16(EXP / "alpha" / f"fold{k}_selected.json")
                  for k in folds},
              "frozen_guard_before": guard_before,
              "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (CAMP / "input_manifest.json").write_text(
        json.dumps(inputs, ensure_ascii=False, indent=1), encoding="utf-8")

    # 查重集: 既有 4 折池 canonical
    dup_pool: set[str] = set()
    for p in (FEv.tm.DATA / "factory/candidates.parquet",
              *[FEv.tm.DATA / f"nested/fold{k}/factory/candidates.parquet"
                for k in (1, 2, 3)]):
        for e in FEv.tm.load_registered_parquet(p, columns=["expression"])["expression"]:
            try:
                dup_pool.add(canonicalize(str(e)))
            except ValueError:
                pass
    log(f"[lab] dup pool = {len(dup_pool)} 既有表达式")

    close, lim, y5, valid, tradable, panel, vol_ter = FEv.build_global()
    ledger = Ledger(CAMP)
    cid = len(ledger.records) + 1

    for k in folds:
        if k in done_folds:
            log(f"[lab] fold{k} 已完成, 跳过")
            continue
        if any(r.get("fold") == k for r in ledger.records):
            sys.exit(f"[lab] fail-closed: fold{k} 有部分进度但未完成标记 — "
                     f"请人工处置后删除该折记录或完成标记 (防预算错账)")
        tk = time.time()
        fc = FEv.FoldContext(k, close, lim, y5, valid, tradable, panel,
                             vol_ter, EXP)
        data_hash_k = str(FEv.tm.load_registered_parquet(
            (FEv.tm.DATA / ("factory/candidates.parquet" if k == 4 else
                            f"nested/fold{k}/factory/candidates.parquet")),
            columns=["data_hash"])["data_hash"].iloc[0])
        probe = build_probe_context(panel, fc.idx, fc.s1, data_hash_k)
        bandit = ContextualThompson(dsl.N_ARMS, n_batches=NB + 1, seed=SEED)
        tpe = DiscreteTPE(seed=SEED)
        rz = RunningZ()
        rng = random.Random(SEED * 100 + k)
        dup_seen = {c: "prior_pool" for c in dup_pool}   # canonical → source
        gates_ref = proto["gates_mine"]
        for r in ledger.records:
            if r.get("fold") == k and r.get("canonical"):
                dup_seen[r["canonical"]] = f"campaign:{r['candidate_id']}"

        def attempt(arm_i: int, phase: str, batch_idx: int, slot: int) -> dict:
            nonlocal cid
            arm = dsl.ARMS[arm_i]
            params = tpe.suggest(arm["name"], arm["space"])
            expr = dsl.build(arm["name"], params)
            sc = static_check(expr)
            base = {"candidate_id": f"F{cid:06d}", "fold": k,
                    "parent_id": None, "generator": phase,
                    "template_arm": arm["name"], "arm_index": arm_i,
                    "params": json.dumps(params, ensure_ascii=False, default=str),
                    "expression": expr,
                    "canonical": sc.get("canonical"),
                    "canonical_hash": sc.get("canonical_hash"),
                    "complexity": sc.get("complexity"), "depth": sc.get("depth"),
                    "batch": batch_idx, "slot": slot,
                    "mine_window": f"{fc.s0.date()}..{fc.s1.date()}",
                    "select_window": f"{fc.q0.date()}..{fc.q1.date()}",
                    "train_end": TRAIN_END_STR(k), "mining_bound": MINING_B(k),
                    "data_hash": data_hash_k,
                    "protocol_sha16": p_sha, "gates": gates_ref}
            cid += 1

            def reject(status: str, reason: str, passed: bool) -> dict:
                base.update(status=status, rejection_reason=reason)
                ledger.add_candidate(base)
                # Rejects before economic evaluation do not update the
                # economic-quality posterior.  They remain fully ledgered.
                return base

            if not sc["ok"]:
                return reject("static_rejected", sc["reason"], False)
            if base["canonical"] in dup_seen:
                return reject("static_rejected",
                              f"duplicate_of:{dup_seen[base['canonical']]}", False)
            dup_seen[base["canonical"]] = base["candidate_id"]
            cert = certify(expr, probe)
            if not cert["ok"]:
                return reject("lookahead_rejected",
                              f"verdict={cert['verdict']} kinds={cert['violations']}",
                              False)
            base["expression_hash"] = cert["expression_hash"]
            # mine 度量 (唯一学习信号)
            m = FEv.evaluate(fc, expr, int(params["direction"]), "mine")
            if not np.isfinite(m["novelty"]):
                base.update(status="insufficient_metrics", rejection_reason="no_comparable_incumbent",
                            metrics={kk: (None if isinstance(vv, float) and not np.isfinite(vv) else vv)
                                     for kk, vv in m.items()})
                ledger.add_candidate(base)
                return base
            stab = stability(m["pos_month_share"] if m["pos_month_share"] == m["pos_month_share"] else 0.0,
                             m["worst_month_ic"] if m["worst_month_ic"] == m["worst_month_ic"] else 0.0,
                             m["state_consistency"] if m["state_consistency"] == m["state_consistency"] else 0.0)
            to = m["turnover"] if m["turnover"] == m["turnover"] else 1.0
            passed, fails = gates_mine(True, m["coverage"], m["n_days"],
                                       m["ic_mean"], m["icir"], to, stab)
            z = rz.z(m["ic_mean"] if m["ic_mean"] == m["ic_mean"] else 0.0)
            reward = mine_reward(m["ic_mean"] if m["ic_mean"] == m["ic_mean"] else 0.0,
                                 m["icir"] if m["icir"] == m["icir"] else 0.0,
                                 stab, m["novelty"], to,
                                 int(base["complexity"] or 0), z)
            base.update(status=("mine_passed" if passed else "mine_rejected"),
                        rejection_reason=(";".join(fails) or None),
                        reward=round(float(reward), 5), z_ic=round(float(z), 4),
                        stability=round(float(stab), 5),
                        metrics={kk: (None if (isinstance(vv, float) and vv != vv) else vv)
                                 for kk, vv in m.items()})
            ledger.add_candidate(base)
            bandit.observe(arm_i, batch_idx, passed)
            tpe.observe(arm["name"], params, reward)
            return base

        # ── 冷启动: 分层轮转 40 (对照基线) ──
        arm_order = list(range(dsl.N_ARMS))
        rng.shuffle(arm_order)
        cold_recs = []
        for i in range(COLD):
            cold_recs.append(attempt(arm_order[i % dsl.N_ARMS], "stratified_random_cold",
                                     0, i))
        ledger.add_decision({"fold": k, "phase": "cold", "n": COLD,
                             "arms": arm_order,
                             "note": "分层轮转随机, 搜索效率对照基线"})
        log(f"[fold{k}] cold {COLD} done "
            f"(pass={sum(1 for r in cold_recs if r['status']=='mine_passed')})")

        # ── 搜索: 8 批 ×10 ──
        for b in range(1, NB + 1):
            t0 = time.time()
            top = bandit.sample_top_arms(proto["bandit"]["top_arms_per_batch"], b)
            trace = {"fold": k, "phase": "search", "round": b,
                     "arms": [{"arm": dsl.ARMS[d["arm"]]["name"],
                               "posterior_mean": round(d["mean"], 4),
                               "uncertainty": round(d["uncertainty"], 4),
                               "score": round(d["score"], 4),
                               "tries": d["tries"], "fails": d["fails"]}
                              for d in top],
                     "budget_before": len([r for r in ledger.records
                                           if r.get("fold") == k]),
                     "slots": []}
            for s in range(BS):
                arm_i = top[s % len(top)]["arm"]
                rec = attempt(arm_i, "contextual_thompson_tpe", b, s)
                trace["slots"].append({"slot": s,
                                       "arm": dsl.ARMS[arm_i]["name"],
                                       "candidate_id": rec["candidate_id"],
                                       "status": rec["status"],
                                       "reward": rec.get("reward")})
            trace["budget_after"] = len([r for r in ledger.records
                                         if r.get("fold") == k])
            trace["elapsed_s"] = round(time.time() - t0)
            ledger.add_decision(trace)
            n_pass = len([r for r in ledger.records if r.get("fold") == k
                          and r.get("status") == "mine_passed"])
            log(f"[fold{k}] batch {b}/{NB}: pass={n_pass} "
                f"({trace['budget_after'] - COLD} 搜索, {trace['elapsed_s']}s)")

        # ── 折完成: 校验预算 + 落进度 ──
        recs_k = [r for r in ledger.records if r.get("fold") == k]
        n_attempts = len(recs_k)
        assert n_attempts == COLD + NB * BS, \
            f"fold{k} 预算不符: {n_attempts} != {COLD + NB * BS}"
        prog = json.loads(progress_p.read_text(encoding="utf-8")) \
            if progress_p.exists() else []
        prog.append(k)
        progress_p.write_text(json.dumps(prog), encoding="utf-8")
        log(f"[fold{k}] DONE attempts={n_attempts} "
            f"pass={sum(1 for r in recs_k if r['status']=='mine_passed')} "
            f"({time.time() - tk:.0f}s)")

    # ── 活动级导出 + 成功判据 ──
    rows = [r for r in ledger.records if r.get("metrics")]
    flat = []
    for r in rows:
        flat.append({**{kk: r.get(kk) for kk in
                       ("candidate_id", "fold", "template_arm", "expression",
                        "canonical_hash", "complexity", "status",
                        "rejection_reason", "reward", "z_ic", "stability",
                        "batch", "generator")},
                     **(r.get("metrics") or {})})
    pd.DataFrame(flat).to_parquet(CAMP / "mine_metrics.parquet")
    rej = pd.DataFrame([{kk: r.get(kk) for kk in
                         ("candidate_id", "fold", "template_arm", "expression",
                          "status", "rejection_reason", "batch", "generator")}
                        for r in ledger.records
                        if r["status"] in ("static_rejected", "lookahead_rejected",
                                           "mine_rejected")])
    rej.to_parquet(CAMP / "rejected_candidates.parquet")
    guard_after = frozen_guard()
    if guard_before != guard_after:
        raise RuntimeError("frozen discipline 破坏: D2 关键件哈希漂移")
    n_all = len(ledger.records)
    completeness = all(r.get("expression") and r.get("canonical_hash")
                       and r.get("mine_window") and r.get("data_hash")
                       and r.get("status") and r.get("rejection_reason", True)
                       is not None and r.get("protocol_sha16")
                       for r in ledger.records)
    cold = [r for r in ledger.records if r["generator"] == "stratified_random_cold"]
    srch = [r for r in ledger.records if r["generator"] == "contextual_thompson_tpe"]
    cold_eval = [r for r in cold if r.get("reward") is not None]
    srch_eval = [r for r in srch if r.get("reward") is not None]
    cold_pass = np.mean([r["status"] == "mine_passed" for r in cold_eval]) \
        if cold_eval else np.nan
    srch_pass = np.mean([r["status"] == "mine_passed" for r in srch_eval]) \
        if srch_eval else np.nan
    success = {
        "audit_completeness": bool(completeness),
        "n_candidates": n_all,
        "lookahead_violations": int(sum(1 for r in ledger.records
                                        if r["status"] == "lookahead_rejected"
                                        and "certified" in str(r.get("rejection_reason")))),
        "outer_holdout_reads": 0,
        "cold_pass_rate": (round(float(cold_pass), 4) if cold_pass == cold_pass else None),
        "search_pass_rate": (round(float(srch_pass), 4) if srch_pass == srch_pass else None),
        "search_efficiency_beats_baseline": bool(
            srch_pass == srch_pass and cold_pass == cold_pass and srch_pass > cold_pass),
        "frozen_discipline_ok": True,
        "wall_s": round(time.time() - t_start),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (CAMP / "success_report.json").write_text(
        json.dumps(success, ensure_ascii=False, indent=1), encoding="utf-8")
    ledger.close()
    log(f"LAB_DONE {json.dumps(success, ensure_ascii=False)}")


TRAIN_END_STR = lambda k: {1: "2019-12-31", 2: "2020-12-31",  # noqa: E731
                           3: "2021-12-31", 4: "2022-12-31"}[k]
MINING_B = lambda k: {1: "<=2019-10", 2: "<=2020-05",  # noqa: E731
                      3: "<=2020-12", 4: "<=2022-03"}[k]
PROTO_GATES = None  # main 内注入


if __name__ == "__main__":
    main()
