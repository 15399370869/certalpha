# -*- coding: utf-8 -*-
"""pku_factor_promote — FactorLab select 阶段 (预算冻结后唯一一次) + Pareto 晋级。

铁律: 只读 mine_passed 候选的既有账本 + select 段度量; 不回灌 Bandit/TPE,
不执行 outer OOF (Phase-1), 绝不读 sealed holdout。
硬门 (select 段, 协议 §7): 正IC月>=0.55, 最差子期>=-0.01, turnover<=0.60,
|corr vs incumbent|<0.80, Top20持仓Jaccard<0.70, 复杂度<=8;
mine 门 (lookahead/coverage/n_days|ic|/icir) 已在 lab 阶段封账。
Pareto: max(ic_mean, icir, stability, novelty, coverage),
min(turnover, complexity, max_corr); 同前沿按 ic_mean 降序取前 20。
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

LAB_ROOT = REPO / "certalpha_runs/pku_factor_lab"


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


_LOGF = None


def _tee(msg: str, flush: bool = False) -> None:   # flush 参数兼容两处调用 (10-09 修)
    print(msg, flush=True)
    if _LOGF is not None:
        with _LOGF.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")


def pareto_ranks(df: pd.DataFrame, maximize: list, minimize: list) -> np.ndarray:
    """非支配分层 (n 小, O(n^2) 可接受)。第 0 层 = Pareto 前沿。
    NaN 按最劣值填充 (maximize→-inf, minimize→+inf), 防 NaN 伪前沿。"""
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=int)
    Y = np.column_stack([
        df[c].to_numpy(dtype=float) for c in maximize] + [
        -df[c].to_numpy(dtype=float) for c in minimize])
    Y = np.where(np.isnan(Y), -np.inf, Y)   # 双侧最劣: NaN→-inf
    remaining = set(range(n))
    ranks = np.full(n, -1, dtype=int)
    cur = 0
    while remaining:
        layer = []
        for i in sorted(remaining):
            dominated = any(
                np.all(Y[j] >= Y[i]) and np.any(Y[j] > Y[i])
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
    ap.add_argument("--campaign", default="fl_v1")
    ap.add_argument("--allow-no-negative-controls", action="store_true",
                    help="仅历史 campaign: 无负对照评估记录时显式放行 (manifest 标注)")
    args = ap.parse_args()
    global _LOGF
    CAMP = LAB_ROOT / args.campaign
    (CAMP / "logs").mkdir(parents=True, exist_ok=True)
    _LOGF = CAMP / "logs" / "promote.log"
    succ_p = CAMP / "success_report.json"
    if not succ_p.exists():
        sys.exit("[promote] fail-closed: success_report.json 不存在 — mine 未冻结")
    succ = json.loads(succ_p.read_text(encoding="utf-8"))
    # ── 硬门 (2026-10-10 审计 P0-3 修复) ──
    # 原实现只检查 success_report.json "存在", 于是 fl_v1 (audit_completeness=false,
    # 见其 success_report.json) 仍然生成了 promotion_manifest.json 并记录 2 个晋级候选
    # —— 审计门没有成为硬门。且原检查用 assert, python -O 下会被移除 (审计 P1-5)。
    # 现在改为显式 raise SystemExit, 逐项列出未过的门。
    _gate = []
    if not succ.get("frozen_discipline_ok"):
        _gate.append("frozen_discipline_ok=false")
    if not succ.get("audit_completeness"):
        _gate.append("audit_completeness=false")
    if not succ.get("budget_ok"):
        _gate.append("budget_ok=false")
    if succ.get("smoke"):
        _gate.append("smoke=true (冒烟产物不得晋级)")
    if _gate:
        raise SystemExit("[promote] fail-closed: 工件链完整性未过 → 拒绝写 promotion "
                         "manifest: " + "; ".join(_gate))
    # 负对照硬门 (审计 P0-1/P0-3): 同目录 CAMPAIGN_STATUS.json 的 verdict 非 PASS → 拒绝;
    # 无负对照评估记录 → 默认拒绝, 仅显式 --allow-no-negative-controls 放行并标注。
    _cs = CAMP / "CAMPAIGN_STATUS.json"
    _nc = "NOT_EVALUATED"
    if _cs.exists():
        _cso = json.loads(_cs.read_text(encoding="utf-8"))
        _nc = str(_cso.get("verdict"))
        if _nc != "PASS":
            raise SystemExit(f"[promote] fail-closed: campaign 负对照/健全性 verdict="
                             f"{_nc} → 禁止晋级 (审计 P0-1/P0-3)")
    elif not args.allow_no_negative_controls:
        raise SystemExit("[promote] fail-closed: 本 campaign 无负对照评估记录 "
                         "(缺 CAMPAIGN_STATUS.json); 若确认为历史 campaign 请在知情下"
                         "显式传 --allow-no-negative-controls (将在 manifest 标注)。")
    proto = json.loads((REPO / "profiles/pku_certalpha/factor_lab_protocol_v1.json")
                       .read_text(encoding="utf-8"))
    HG = proto["select_promotion"]["hard_gates_numeric"]
    PROMOTE_MAX = proto["budget_per_fold"]["select_promote_max"]
    led_p = CAMP / "candidate_ledger.jsonl"
    records = [json.loads(x) for x in led_p.read_text(encoding="utf-8").splitlines()
               if x.strip()]
    t0 = time.time()
    close, lim, y5, valid, tradable, panel, vol_ter = FEv.build_global()
    EXP = FEv.RUNS / "pku_oof_v1"

    rows, promoted_all = [], {}
    for k in sorted({r["fold"] for r in records}):
        cand = [r for r in records if r["fold"] == k and r["status"] == "mine_passed"]
        if not cand:
            promoted_all[f"fold{k}"] = {"n_mine_passed": 0, "n_select_passed": 0,
                                        "n_promoted": 0, "promoted": [],
                                        "warn": "mine 零过闸"}
            continue
        fc = FEv.FoldContext(k, close, lim, y5, valid, tradable, panel,
                             vol_ter, EXP)
        for r in cand:
            m = FEv.evaluate(fc, r["expression"], int(
                json.loads(r["params"])["direction"]), "select")
            stab = stability(
                m["pos_month_share"] if m["pos_month_share"] == m["pos_month_share"] else 0.0,
                m["worst_month_ic"] if m["worst_month_ic"] == m["worst_month_ic"] else 0.0,
                m["state_consistency"] if m["state_consistency"] == m["state_consistency"] else 0.0)
            available_sub = [x for x in (m["worst_month_ic"], m["worst_state_ic"])
                             if np.isfinite(x)]
            worst_sub = min(available_sub) if available_sub else np.nan
            to = m["turnover"] if m["turnover"] == m["turnover"] else 1.0
            fails = []
            if m["pos_month_share"] != m["pos_month_share"] or m["pos_month_share"] < HG["pos_month_share_min"]:
                fails.append("pos_month_share")
            if not np.isfinite(worst_sub) or worst_sub < HG["worst_subsample_min"]:
                fails.append("worst_subsample")
            if to > HG["turnover_max"]:
                fails.append("turnover_select")
            if not np.isfinite(m["max_abs_corr_incumbent"]) or m["max_abs_corr_incumbent"] >= HG["max_abs_corr"]:
                fails.append("redundant_corr")
            if not np.isfinite(m.get("top20_jaccard_max", np.nan)) or m["top20_jaccard_max"] >= HG["top20_jaccard_max"]:
                fails.append("redundant_holdings")
            if int(r.get("complexity") or 0) > proto["dsl"]["max_ops_complexity"]:
                fails.append("complexity")
            rows.append({**{kk: r.get(kk) for kk in
                         ("candidate_id", "fold", "template_arm", "expression",
                          "canonical_hash", "complexity", "reward", "batch",
                          "params")},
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
            for r0 in rows_f:
                # 修复(10-09): 未过闸者不在 id_rank, 须 .get 回落 -1
                r0["pareto_rank"] = int(id_rank.get(r0["candidate_id"], -1))
                r0["promoted"] = r0["candidate_id"] in id_prom
            promoted_all[f"fold{k}"] = {
                "n_mine_passed": len(rows_f), "n_select_passed": len(ok),
                "n_pareto_front": int(len(front)), "n_promoted": int(len(prom)),
                "promoted": [{"candidate_id": x.candidate_id,
                              "expression": x.expression,
                              "reward": x.reward,
                              "select_ic_mean": round(float(x.select_ic_mean), 5),
                              "select_icir": round(float(x.select_icir), 4),
                              "select_turnover": round(float(x.select_turnover), 4)}
                             for x in prom.itertuples()]}
            if len(ok) < proto["inner_alpha_min"]:
                promoted_all[f"fold{k}"]["warn"] = \
                    f"select 过闸 {len(ok)} < inner_alpha_min {proto['inner_alpha_min']}"
        else:
            for r0 in rows_f:
                r0["pareto_rank"] = -1
                r0["promoted"] = False
            promoted_all[f"fold{k}"] = {"n_mine_passed": len(rows_f),
                                        "n_select_passed": 0, "n_promoted": 0,
                                        "promoted": [],
                                        "warn": "select 零过闸"}
        log_line = promoted_all[f"fold{k}"]
        _tee(f"[promote] fold{k}: mine_passed={log_line.get('n_mine_passed')} "
              f"select_passed={log_line.get('n_select_passed')} "
              f"promoted={log_line.get('n_promoted')}", flush=True)

    sel_df = pd.DataFrame(rows)
    if not sel_df.empty:
        sel_df.to_parquet(CAMP / "select_metrics.parquet")
        sel_df[sel_df.get("promoted", False) == True].to_csv(  # noqa: E712
            CAMP / "pareto_frontier.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "campaign": args.campaign,
        "protocol_sha16": hashlib.sha256(
            (REPO / "profiles/pku_certalpha/factor_lab_protocol_v1.json")
            .read_bytes()).hexdigest()[:16],
        "candidate_ledger_sha256": sha256(led_p),
        "outer_oof": "NOT_RUN (phase-1: 外折留待 campaign 裁定)",
        "sealed_holdout_read": False,
        "negative_controls": _nc,
        "gate_audit_completeness": bool(succ.get("audit_completeness")),
        "gate_budget_ok": bool(succ.get("budget_ok")),
        "select_runs": 1,
        "folds": promoted_all,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wall_s": round(time.time() - t0),
    }
    (CAMP / "promotion_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    _tee("PROMOTE_DONE " + json.dumps(
        {k: {kk: vv for kk, vv in v.items() if kk != "promoted"}
         for k, v in promoted_all.items()}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
