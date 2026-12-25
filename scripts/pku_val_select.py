# -*- coding: utf-8 -*-
"""pku_val_select — pku_factor_lab_validation_v1 的 select 单跑（协议 select_runs=1）。

协议: profiles/pku_certalpha/factor_lab_validation_protocol_v1.json (frozen 2026-10-10 01:46)
分段解读（见 00_下游分工哨兵.md）:
  - certified/coverage/n_days/|ic| 四门已在 mine 段封账（hard_gates 原文 |ic|>=0.01(mine)）;
  - select 段硬门: pos_month>=0.55, worst_sub>=-0.01, turnover<=0.60,
    max|corr vs incumbent|<0.80, Top20 Jaccard<0.70, complexity<=8;
  - Pareto 前沿 (max: ic/icir/stability/novelty/coverage, min: turnover/complexity/max_corr),
    front 内按 select rank_ic 降序截取 <=20/折/策略。
单跑互保: strategy_X/select_lock.json O_EXCL 创建, 第二个调用者 fail-closed。
输入: strategy_X/candidate_ledger.jsonl (mine 已冻结 = success_report.json 存在)。
输出: select_metrics.parquet / promoted.json / select_manifest.json (同目录)。
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from certalpha.factor_search.reward import stability  # noqa: E402
import pku_factor_evaluate as FEv  # noqa: E402

PROTO_P = REPO / "profiles/pku_certalpha/factor_lab_validation_protocol_v1.json"
DEP_P = REPO / "profiles/pku_certalpha/factor_lab_protocol_v1.json"
ROOT = REPO / "certalpha_runs/pku_factor_lab_validation_v1"
MAIN_STRATS = ("A", "B", "C", "D")


def sha16(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def pareto_ranks(df: pd.DataFrame, maximize: list, minimize: list) -> np.ndarray:
    """非支配分层; NaN 双侧最劣 (maximize→-inf)。"""
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=int)
    Y = np.column_stack([df[c].to_numpy(dtype=float) for c in maximize] +
                        [-df[c].to_numpy(dtype=float) for c in minimize])
    Y = np.where(np.isnan(Y), -np.inf, Y)
    remaining = set(range(n))
    ranks = np.full(n, -1, dtype=int)
    cur = 0
    while remaining:
        layer = []
        for i in sorted(remaining):
            dominated = any(np.all(Y[j] >= Y[i]) and np.any(Y[j] > Y[i])
                            for j in remaining if j != i)
            if not dominated:
                layer.append(i)
        for i in layer:
            ranks[i] = cur
        remaining -= set(layer)
        cur += 1
    return ranks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", required=True, choices=MAIN_STRATS)
    ap.add_argument("--exp", default="pku_oof_v1")
    args = ap.parse_args()
    strat = args.strategy
    from pku_val_gate import require_campaign_pass
    require_campaign_pass(ROOT, script="pku_val_select", protocol_path=PROTO_P)   # 审计 P0-2: 入口独立验证总裁决
    SROOT = ROOT / f"strategy_{strat}"
    t0 = time.time()

    # ── fail-closed: mine 已冻结 + select 未跑 ──
    succ_p = SROOT / "success_report.json"
    if not succ_p.exists():
        sys.exit(f"[sel:{strat}] fail-closed: success_report.json 不存在 — mine 未冻结")
    succ = json.loads(succ_p.read_text(encoding="utf-8"))
    if succ.get("smoke"):
        sys.exit(f"[sel:{strat}] fail-closed: smoke 目录不做 select")
    if not (succ.get("budget_ok") and succ.get("frozen_discipline_ok")):
        sys.exit(f"[sel:{strat}] fail-closed: mine 纪律未过 (budget_ok/frozen_discipline_ok)")
    lock_p = SROOT / "select_lock.json"
    try:
        fd = lock_p.open("x", encoding="utf-8")
    except FileExistsError:
        sys.exit(f"[sel:{strat}] fail-closed: select_lock 已存在 — select_runs 已消耗")
    fd.write(json.dumps({"pid": 0, "script_sha16": sha16(Path(__file__)),
                         "protocol_sha16": sha16(PROTO_P),
                         "started_at": time.strftime("%Y-%m-%d %H:%M:%S")},
                        ensure_ascii=False, indent=1))
    fd.close()

    proto = json.loads(PROTO_P.read_text(encoding="utf-8"))
    HG = proto["select_promotion"]["hard_gates_numeric"]
    PROMOTE_MAX = 20
    dep = json.loads(DEP_P.read_text(encoding="utf-8"))
    if "120" not in proto["frozen_before_run_10_items"]["4_budget"]:
        sys.exit(f"[sel:{strat}] fail-closed: 协议预算文本与 120 预算不一致")

    led_p = SROOT / "candidate_ledger.jsonl"
    records = [json.loads(x) for x in led_p.read_text(encoding="utf-8").splitlines()
               if x.strip()]
    if not all(r.get("strategy") == strat for r in records):
        sys.exit(f"[sel:{strat}] fail-closed: ledger strategy 标签混杂")

    print(f"[sel:{strat}] build global ...", flush=True)
    close, lim, y5, valid, tradable, panel, vol_ter = FEv.build_global()
    EXP = FEv.RUNS / args.exp

    rows, promoted_all = [], {}
    for k in sorted({r["fold"] for r in records}):
        cand = [r for r in records
                if r["fold"] == k and r["status"] == "mine_passed"]
        if not cand:
            promoted_all[f"fold{k}"] = {"n_mine_passed": 0, "n_select_passed": 0,
                                        "n_promoted": 0, "promoted": [],
                                        "warn": "mine 零过闸"}
            continue
        fc = FEv.FoldContext(k, close, lim, y5, valid, tradable, panel,
                             vol_ter, EXP)
        for r in cand:
            direction = int(json.loads(r["params"])["direction"])
            m = FEv.evaluate(fc, r["expression"], direction, "select")
            stab = stability(
                m["pos_month_share"] if m["pos_month_share"] == m["pos_month_share"] else 0.0,
                m["worst_month_ic"] if m["worst_month_ic"] == m["worst_month_ic"] else 0.0,
                m["state_consistency"] if m["state_consistency"] == m["state_consistency"] else 0.0)
            worst_sub = min(x for x in (m["worst_month_ic"], m["worst_state_ic"])
                            if x == x)
            to = m["turnover"] if m["turnover"] == m["turnover"] else 1.0
            fails = []
            if m["pos_month_share"] != m["pos_month_share"] or \
                    m["pos_month_share"] < HG["pos_month_share_min"]:
                fails.append("pos_month_share")
            if worst_sub < HG["worst_subsample_min"]:
                fails.append("worst_subsample")
            if to > HG["turnover_max"]:
                fails.append("turnover_select")
            if m["max_abs_corr_incumbent"] >= HG["max_abs_corr"]:
                fails.append("redundant_corr")
            if m.get("top20_jaccard_max", 1.0) >= HG["top20_jaccard_max"]:
                fails.append("redundant_holdings")
            if int(r.get("complexity") or 0) > HG["complexity_max"]:
                fails.append("complexity")
            rows.append({**{kk: r.get(kk) for kk in
                         ("candidate_id", "fold", "strategy", "template_arm",
                          "expression", "canonical_hash", "complexity", "batch",
                          "generator")},
                         "direction": direction,
                         **{f"select_{kk}": vv for kk, vv in m.items()},
                         "select_stability": round(float(stab), 5),
                         "select_worst_sub": round(float(worst_sub), 5),
                         "select_gates_passed": not fails,
                         "select_gates_failed": ";".join(fails) or None})
        rows_f = [x for x in rows if x["fold"] == k]
        ok = [x for x in rows_f if x["select_gates_passed"]]
        if ok:
            df = pd.DataFrame(ok)
            df["pareto_rank"] = pareto_ranks(
                df, maximize=["select_ic_mean", "select_icir", "select_stability",
                              "select_novelty", "select_coverage"],
                minimize=["select_turnover", "complexity",
                          "select_max_abs_corr_incumbent"])
            front = df[df.pareto_rank == 0].sort_values(
                "select_ic_mean", ascending=False)
            prom = front.head(PROMOTE_MAX)
            id_rank = dict(zip(df.candidate_id, df.pareto_rank))
            id_prom = set(prom.candidate_id)
            for r0 in rows_f:   # 全体 (含未过闸) 回填, .get 防 KeyError
                r0["pareto_rank"] = int(id_rank.get(r0["candidate_id"], -1))
                r0["promoted"] = r0["candidate_id"] in id_prom
            promoted_all[f"fold{k}"] = {
                "n_mine_passed": len(rows_f), "n_select_passed": len(ok),
                "n_pareto_front": int(len(front)), "n_promoted": int(len(prom)),
                "promoted": [{"candidate_id": x.candidate_id,
                              "expression": x.expression,
                              "direction": int(x.direction),
                              "select_ic_mean": round(float(x.select_ic_mean), 5),
                              "select_icir": round(float(x.select_icir), 4),
                              "select_turnover": round(float(x.select_turnover), 4)}
                             for x in prom.itertuples()]}
        else:
            for r0 in rows_f:
                r0["pareto_rank"] = -1
                r0["promoted"] = False
            promoted_all[f"fold{k}"] = {"n_mine_passed": len(rows_f),
                                        "n_select_passed": 0, "n_promoted": 0,
                                        "promoted": [], "warn": "select 零过闸"}
        lg = promoted_all[f"fold{k}"]
        print(f"[sel:{strat}] fold{k}: mine_passed={lg['n_mine_passed']} "
              f"select_passed={lg.get('n_select_passed')} "
              f"promoted={lg['n_promoted']}", flush=True)

    sel_df = pd.DataFrame(rows)
    if not sel_df.empty:
        sel_df.to_parquet(SROOT / "select_metrics.parquet")
    promoted_out = {k: v for k, v in promoted_all.items()}
    (SROOT / "promoted.json").write_text(
        json.dumps(promoted_out, ensure_ascii=False, indent=1), encoding="utf-8")
    manifest = {
        "strategy": strat,
        "protocol_sha16": sha16(PROTO_P),
        "dep_protocol_sha16": sha16(DEP_P),
        "select_metrics_sha16": sha16(SROOT / "select_metrics.parquet"),
        "candidate_ledger_sha16": sha16(led_p),
        "select_runs": 1,
        "hard_gates_segment_note": "certified/coverage/n_days/abs_ic 封账于 mine; "
                                   "select 段=5门+complexity+Pareto<=20 (哨兵文件同注)",
        "outer_oof": "NOT_YET — 由 pku_val_outer.py 只读评估",
        "sealed_holdout_read": False,
        "folds": promoted_out,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wall_s": round(time.time() - t0),
    }
    (SROOT / "select_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "promoted"}
                          for k, v in promoted_all.items()}, ensure_ascii=False)
    print(f"SELECT_DONE {summary}", flush=True)


if __name__ == "__main__":
    main()
