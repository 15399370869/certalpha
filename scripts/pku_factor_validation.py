# -*- coding: utf-8 -*-
"""pku_factor_validation — 四策略对照验证实验 (pku_factor_lab_validation_v1)。

协议: profiles/pku_certalpha/factor_lab_validation_protocol_v1.json (frozen_before_run)
  - 策略 A 分层随机 / B 规则网格 / C TPE-only (臂序同 A) / D CTS+TPE
  - 负对照 neg_label (y5 20日块置换 seed=4242) / neg_input (panel 块置换 seed=4343),
    均为 D 策略 fold1 x120 (协议 anti_overfit)
预算: 每策略每折 120 (12 批 x 10), 协议断言 fail-closed。
时间隔离: 本脚本只接触 mine 段 (唯一学习信号); select 由 promote 单跑,
  outer 由后续脚本只读评估; bandit/tpe.observe 调用点在 attempt 内 = mine 唯一。
管线与 pku_factor_lab.py 同构 (静态/查重/certify/度量/gates/reward/双账本),
仅臂分配与参数选择按策略分叉 —— 四策略共享同一因子语言与预算 (规格第三章)。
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

PROTO_P = REPO / "profiles/pku_certalpha/factor_lab_validation_protocol_v1.json"
DEP_PROTO_P = REPO / "profiles/pku_certalpha/factor_lab_protocol_v1.json"  # DSL 词表来源
ROOT = REPO / "certalpha_runs/pku_factor_lab_validation_v1"
SEED = 42
N_PER = 120
NB, BS = 12, 10
TOP_ARMS = 6
STRATS = ("A", "B", "C", "D", "neg_label", "neg_input")
# 负对照种子 (协议 seeds 节); 均为 D 策略逻辑
NEG_SEEDS = {"neg_label": {"label_shuffle_seed": 4242},
             "neg_input": {"input_shuffle_seed": 4343}}
FROZEN_GUARD = ["certalpha_runs/pku_ml/pku_oof_v1/model_freeze.json"] + [
    f"certalpha_runs/pku_ml/pku_oof_v1/alpha/fold{k}_selected.json"
    for k in (1, 2, 3, 4)]
TRAIN_END_STR = lambda k: {1: "2019-12-31", 2: "2020-12-31",  # noqa: E731
                           3: "2021-12-31", 4: "2022-12-31"}[k]
MINING_B = lambda k: {1: "<=2019-10", 2: "<=2020-05",  # noqa: E731
                      3: "<=2020-12", 4: "<=2022-03"}[k]


def sha16(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def require(condition: bool, message: str) -> None:
    """Governance gates must remain active even when Python is run with -O."""
    if not condition:
        raise RuntimeError(message)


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


def grid_params(arm: dict, idx: int) -> dict:
    """策略B: 按 space 字典序做混合基数确定性遍历 (无随机无反馈)。"""
    space = arm["space"]
    total = 1
    for v in space.values():
        total *= len(v)
    x = idx % total
    out = {}
    for k, choices in space.items():
        out[k] = choices[x % len(choices)]
        x //= len(choices)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", required=True, choices=STRATS)
    ap.add_argument("--folds", default="1,2,3,4")
    ap.add_argument("--exp", default="pku_oof_v1")
    ap.add_argument("--limit", type=int, default=0,
                    help="冒烟: 每折最多 N 候选 (0=预算全量); smoke 目录隔离")
    args = ap.parse_args()
    folds = [int(x) for x in args.folds.split(",")]
    strat = args.strategy
    t_start = time.time()

    proto = json.loads(PROTO_P.read_text(encoding="utf-8"))
    dep = json.loads(DEP_PROTO_P.read_text(encoding="utf-8"))
    p_sha, dep_sha = sha16(PROTO_P), sha16(DEP_PROTO_P)
    # 协议 ↔ 代码对齐 fail-closed (DSL 词表来自依赖协议, 同 fl_v1 口径)
    from certalpha.factor_search import static_checks as SC
    require(dsl.N_ARMS == len(dep["dsl"]["arms"]), "依赖协议臂数≠DSL")
    require(SC.MAX_DEPTH == dep["dsl"]["max_depth"], "深度上限≠静态检查")
    require(SC.MAX_OPS == dep["dsl"].get("max_ops_complexity", SC.MAX_OPS),
            "复杂度上限≠静态检查")
    # 预算与协议一致
    fb = proto["frozen_before_run_10_items"]["4_budget"]
    require("120" in fb and "12 批" in fb, "协议预算文本与代码常量不符")
    if not args.limit:
        require(N_PER == 120 and NB * BS == N_PER, "代码预算常量不自洽")

    SROOT = ROOT / (f"_smoke_{strat}" if args.limit else f"strategy_{strat}")
    snap = ROOT / "protocol_snapshot.json"
    if snap.exists():
        old = json.loads(snap.read_text(encoding="utf-8"))
        if old.get("protocol_sha16") != p_sha or old.get("dep_sha16") != dep_sha:
            sys.exit(f"[val] fail-closed: 协议快照不符 {old.get('protocol_sha16')}")
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        snap.write_text(json.dumps(
            {"protocol_sha16": p_sha, "dep_sha16": dep_sha,
             "protocol": proto, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")},
            ensure_ascii=False, indent=1), encoding="utf-8")
    (SROOT / "logs").mkdir(parents=True, exist_ok=True)
    global _LOGF
    _LOGF = SROOT / "logs" / "run.log"
    progress_p = SROOT / "fold_progress.json"
    done_folds = set(json.loads(progress_p.read_text(encoding="utf-8"))) \
        if progress_p.exists() else set()
    guard_before = frozen_guard()

    EXP = FEv.RUNS / args.exp
    data_hash = str(FEv.tm.load_registered_parquet(
        FEv.tm.DATA / "factory/candidates.parquet", columns=["data_hash"]
    )["data_hash"].iloc[0])
    inputs = {"strategy": strat, "protocol_sha16": p_sha, "dep_protocol_sha16": dep_sha,
              "script_sha16": sha16(Path(__file__)),
              "evaluate_sha16": sha16(REPO / "scripts/pku_factor_evaluate.py"),
              "data_hash": data_hash, "seeds": proto["frozen_before_run_10_items"]["5_seeds"],
              "neg_seeds": NEG_SEEDS.get(strat, {}),
              "frozen_guard_before": guard_before,
              "smoke": bool(args.limit), "limit": args.limit,
              "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (SROOT / "input_manifest.json").write_text(
        json.dumps(inputs, ensure_ascii=False, indent=1), encoding="utf-8")

    # 查重集: 既有 4 折池 canonical (fl_v1 同口径: 4 池 + 折内; 跨策略不互查=协议)
    dup_pool: set[str] = set()
    for p in (FEv.tm.DATA / "factory/candidates.parquet",
              *[FEv.tm.DATA / f"nested/fold{k}/factory/candidates.parquet"
                for k in (1, 2, 3)]):
        for e in FEv.tm.load_registered_parquet(p, columns=["expression"])["expression"]:
            try:
                dup_pool.add(canonicalize(str(e)))
            except ValueError:
                pass
    log(f"[val:{strat}] dup pool = {len(dup_pool)} 既有表达式")

    neg_seeds = NEG_SEEDS.get(strat, {})
    close, lim, y5, valid, tradable, panel, vol_ter = FEv.build_global(**neg_seeds)
    ledger = Ledger(SROOT)
    cid = len(ledger.records) + 1
    daily_rows: list[dict] = []          # mine 日度 IC (协议 item 9)
    daily_p = SROOT / "mine_daily_ic.parquet"
    if daily_p.exists():                 # 断点续跑: 读回已落日度行
        old_d = pd.read_parquet(daily_p)
        daily_rows = old_d.to_dict("records")

    for k in folds:
        if k in done_folds:
            log(f"[val:{strat}] fold{k} 已完成, 跳过")
            continue
        if any(r.get("fold") == k for r in ledger.records):
            sys.exit(f"[val:{strat}] fail-closed: fold{k} 部分进度未完成 — 人工处置")
        tk = time.time()
        fc = FEv.FoldContext(k, close, lim, y5, valid, tradable, panel,
                             vol_ter, EXP)
        data_hash_k = str(FEv.tm.load_registered_parquet(
            (FEv.tm.DATA / ("factory/candidates.parquet" if k == 4 else
                            f"nested/fold{k}/factory/candidates.parquet")),
            columns=["data_hash"])["data_hash"].iloc[0])
        probe = build_probe_context(panel, fc.idx, fc.s1, data_hash_k)
        # 各策略种子 (协议 item 5)
        arm_seed = SEED * 100 + k                     # A 与 C 同序 (控制臂序效应)
        rng_arm = random.Random(arm_seed)
        arm_order = list(range(dsl.N_ARMS))
        rng_arm.shuffle(arm_order)
        rng_param = random.Random(SEED * 1000 + k)    # A 的参数随机流
        bandit = ContextualThompson(dsl.N_ARMS, n_batches=NB + 1, seed=SEED) \
            if strat in ("D", "neg_label", "neg_input") else None
        tpe = DiscreteTPE(seed=SEED) if strat in ("C", "D", "neg_label",
                                                  "neg_input") else None
        rz = RunningZ()
        dup_seen = {c: "prior_pool" for c in dup_pool}
        gates_ref = proto["gates_mine"]   # 数值节 (amended_pre_run_1)
        for r in ledger.records:
            if r.get("fold") == k and r.get("canonical"):
                dup_seen[r["canonical"]] = f"campaign:{r['candidate_id']}"

        def attempt(arm_i: int, phase: str, batch_idx: int, slot: int,
                    params: dict) -> dict:
            nonlocal cid
            arm = dsl.ARMS[arm_i]
            expr = dsl.build(arm["name"], params)
            sc = static_check(expr)
            base = {"candidate_id": f"F{cid:06d}", "fold": k, "strategy": strat,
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
                    "outer_window": f"{fc.o0.date()}..{fc.o1.date()}",
                    "train_end": TRAIN_END_STR(k), "mining_bound": MINING_B(k),
                    "data_hash": data_hash_k,
                    "protocol_sha16": p_sha, "gates": gates_ref}
            cid += 1

            def reject(status: str, reason: str, passed: bool) -> dict:
                base.update(status=status, rejection_reason=reason)
                ledger.add_candidate(base)
                # Syntax, duplicate and look-ahead failures are generator
                # validity failures, not economic evidence.  Do not teach the
                # Bandit that a template has weak alpha from them.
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
            # mine 度量 (唯一学习信号; 日度 IC 落盘按协议 item 9)
            m = FEv.evaluate(fc, expr, int(params["direction"]), "mine",
                             want_daily=True)
            ic_daily = m.pop("ic_daily", {})
            for d_, x_ in ic_daily.items():
                daily_rows.append({"candidate_id": base["candidate_id"],
                                   "fold": k, "strategy": strat,
                                   "date": d_, "ic": x_})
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
            if bandit is not None:
                bandit.observe(arm_i, batch_idx, passed)
            if tpe is not None:
                tpe.observe(arm["name"], params, reward)
            return base

        limit = args.limit or N_PER
        gen_tag = {"A": "stratified_random", "B": "rule_grid",
                   "C": "tpe_only", "D": "cts_tpe",
                   "neg_label": "cts_tpe_neg_label", "neg_input": "cts_tpe_neg_input"}[strat]

        if strat == "A":
            for i in range(limit):
                a = arm_order[i % dsl.N_ARMS]
                attempt(a, gen_tag, i // BS, i % BS,
                        dsl.sample_params(dsl.ARMS[a], rng_param))
        elif strat == "B":
            for i in range(limit):
                a = i % dsl.N_ARMS                    # 确定性臂序 0..19
                attempt(a, gen_tag, i // BS, i % BS,
                        grid_params(dsl.ARMS[a], i // dsl.N_ARMS))
        elif strat == "C":
            # 臂序与 A 同; 参数 TPE 逐臂 (单变量: uniform vs TPE)
            for i in range(limit):
                a = arm_order[i % dsl.N_ARMS]
                attempt(a, gen_tag, i // BS, i % BS,
                        tpe.suggest(dsl.ARMS[a]["name"], dsl.ARMS[a]["space"]))
        else:
            # D 及负对照: 12 批, bandit 选臂 + TPE 选参数 (fl_v1 同款反馈回路)
            n_batches = int(np.ceil(limit / BS))
            for b in range(1, n_batches + 1):
                t0 = time.time()
                top = bandit.sample_top_arms(TOP_ARMS, b)
                trace = {"fold": k, "strategy": strat, "phase": "search",
                         "round": b,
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
                    idx_c = (b - 1) * BS + s
                    if idx_c >= limit:
                        break
                    a = top[s % len(top)]["arm"]
                    rec = attempt(a, gen_tag, b, s,
                                  tpe.suggest(dsl.ARMS[a]["name"],
                                              dsl.ARMS[a]["space"]))
                    trace["slots"].append({"slot": s,
                                           "arm": dsl.ARMS[a]["name"],
                                           "candidate_id": rec["candidate_id"],
                                           "status": rec["status"],
                                           "reward": rec.get("reward")})
                trace["budget_after"] = len([r for r in ledger.records
                                             if r.get("fold") == k])
                trace["elapsed_s"] = round(time.time() - t0)
                ledger.add_decision(trace)
                log(f"[val:{strat} fold{k}] batch {b}/{n_batches}: "
                    f"pass={sum(1 for r in ledger.records if r.get('fold') == k and r.get('status') == 'mine_passed')} "
                    f"({trace['elapsed_s']}s)")

        # ── 折完成: 预算校验 + 落进度 ──
        recs_k = [r for r in ledger.records if r.get("fold") == k]
        if args.limit:
            require(len(recs_k) == args.limit,
                    f"fold{k} smoke 预算不符 {len(recs_k)} != {args.limit}")
        else:
            require(len(recs_k) == N_PER,
                    f"fold{k} 预算不符: {len(recs_k)} != {N_PER}")
        if strat == "A":
            ledger.add_decision({"fold": k, "strategy": strat, "phase": "cold",
                                 "n": len(recs_k), "arms": arm_order,
                                 "note": "分层轮转随机 (协议组A基线+实验1公共池)"})
        elif strat == "B":
            ledger.add_decision({"fold": k, "strategy": strat, "phase": "grid",
                                 "n": len(recs_k),
                                 "arms": list(range(dsl.N_ARMS)),
                                 "note": "确定性臂序0..19循环+混合基数参数网格 (无随机无反馈)"})
        elif strat == "C":
            ledger.add_decision({"fold": k, "strategy": strat, "phase": "tpe_only",
                                 "n": len(recs_k), "arms": arm_order,
                                 "note": "臂序与A同seed同序; 参数DiscreteTPE逐臂 (单变量: uniform vs TPE)"})
        prog = json.loads(progress_p.read_text(encoding="utf-8")) \
            if progress_p.exists() else []
        prog.append(k)
        progress_p.write_text(json.dumps(prog), encoding="utf-8")
        n_pass = sum(1 for r in recs_k if r["status"] == "mine_passed")
        log(f"[val:{strat} fold{k}] DONE attempts={len(recs_k)} "
            f"pass={n_pass} ({time.time() - tk:.0f}s)")

    # ── 策略级导出 + 成功判据 ──
    rows = [r for r in ledger.records if r.get("metrics")]
    flat = []
    for r in rows:
        flat.append({**{kk: r.get(kk) for kk in
                       ("candidate_id", "fold", "strategy", "template_arm",
                        "expression", "canonical_hash", "complexity", "depth",
                        "status", "rejection_reason", "reward", "z_ic",
                        "stability", "batch", "generator")},
                    **(r.get("metrics") or {})})
    pd.DataFrame(flat).to_parquet(SROOT / "mine_metrics.parquet")
    pd.DataFrame([{kk: r.get(kk) for kk in
                   ("candidate_id", "fold", "strategy", "template_arm",
                    "expression", "status", "rejection_reason", "batch",
                    "generator")}
                  for r in ledger.records
                  if r["status"] in ("static_rejected", "lookahead_rejected",
                                     "mine_rejected")]).to_parquet(
        SROOT / "rejected_candidates.parquet")
    if daily_rows:
        pd.DataFrame(daily_rows).to_parquet(daily_p, index=False)
    guard_after = frozen_guard()
    require(guard_before == guard_after, "frozen discipline 破坏: D2 关键件哈希漂移")
    n_all = len(ledger.records)
    # 审计完整性: 每候选须有 表达式/canonical哈希/数据边界/status/strategy/协议锚,
    # 且 拒绝原因(被拒者) 或 晋级(无拒绝原因=mine_passed) 二者必有其一。
    # 注: fl_v1 同款判定曾对 mine_passed 的 rejection_reason=None 误判 false
    # (已收编件缺陷, 由 check_audit_completeness.py 回读取证), 此处修正。
    completeness = all(r.get("expression") and r.get("canonical_hash")
                       and r.get("mine_window") and r.get("data_hash")
                       and r.get("strategy") and r.get("status")
                       and r.get("protocol_sha16")
                       and (r.get("status") == "mine_passed"
                            or r.get("rejection_reason") is not None)
                       for r in ledger.records)
    n_pass = sum(1 for r in ledger.records if r["status"] == "mine_passed")
    success = {"strategy": strat, "smoke": bool(args.limit),
               "audit_completeness": bool(completeness),
               "n_candidates": n_all, "n_mine_passed": n_pass,
               "lookahead_rejected": sum(1 for r in ledger.records
                                         if r["status"] == "lookahead_rejected"),
               "outer_holdout_reads": 0,
               "budget_ok": bool(n_all == len(folds) * (args.limit or N_PER)),
               "frozen_discipline_ok": True,
               "wall_s": round(time.time() - t_start),
               "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (SROOT / "success_report.json").write_text(
        json.dumps(success, ensure_ascii=False, indent=1), encoding="utf-8")
    ledger.close()
    log(f"VAL_DONE {json.dumps(success, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
