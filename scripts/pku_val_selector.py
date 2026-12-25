# -*- coding: utf-8 -*-
"""pku_val_selector — 实验1 选择器比较（协议 selector_experiment）。

公共冻结候选池 = 策略A 每折 120 中"有 mine 指标"的候选 (静态拒绝者无指标, 无从排序)。
三选择器 (输入均为 mine 段指标, 各选出 <=20):
  alphascore    — 现有 AlphaScore: 0.4*IC + 0.3*excess_ann(mine 段现算, pku_selection 口径)
                  + 0.3*(1-TO) + 0.2*clip(ICIR,-3,3)/3
  pareto        — 同 promote 规则的 Pareto 前沿 (基于 mine 指标), front 内按 IC 降序 <=20
  risk_adjusted — mine 日度 IC 的 block-bootstrap 95%CI 下界 (block=20, B=1000,
                  seed=424242, 协议 5_seeds), 按下界降序 top-20
评估: 三选择器选出集在"从未用于排序的 select 段"一次性评估 (want_daily),
比较 Select RankIC / Select Survival Rate / Select Worst-Period RankIC。
输出: ROOT/selector_experiment.json + ROOT/selector_detail.parquet。
锁: ROOT/selector_lock.json O_EXCL (单跑)。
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
ROOT = REPO / "certalpha_runs/pku_factor_lab_validation_v1"
BOOT_SEED, BOOT_B, BOOT_BLOCK = 424242, 1000, 20


def sha16(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def pareto_ranks(df, maximize, minimize):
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
            if not any(np.all(Y[j] >= Y[i]) and np.any(Y[j] > Y[i])
                       for j in remaining if j != i):
                layer.append(i)
        for i in layer:
            ranks[i] = cur
        remaining -= set(layer)
        cur += 1
    return ranks


def block_boot_ci_lower(ic: np.ndarray) -> float:
    """移动块 bootstrap 均值 95%CI 下界 (block=20, B=1000, seed=424242)。"""
    ic = np.asarray(ic, dtype=float)
    ic = ic[~np.isnan(ic)]
    n = len(ic)
    if n < BOOT_BLOCK * 2:
        return float(np.nan)
    rng = np.random.default_rng(BOOT_SEED)
    nb = int(np.ceil(n / BOOT_BLOCK))
    means = np.empty(BOOT_B)
    for b in range(BOOT_B):
        starts = rng.integers(0, n - BOOT_BLOCK + 1, size=nb)
        sample = np.concatenate([ic[s:s + BOOT_BLOCK] for s in starts])[:n]
        means[b] = sample.mean()
    return float(np.percentile(means, 2.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="pku_oof_v1")
    args = ap.parse_args()
    from pku_val_gate import require_campaign_pass
    require_campaign_pass(ROOT, script="pku_val_selector", protocol_path=PROTO_P)   # 审计 P0-2: 门在 lock 之前
    t0 = time.time()

    lock_p = ROOT / "selector_lock.json"
    try:
        fd = lock_p.open("x", encoding="utf-8")
    except FileExistsError:
        sys.exit("[selector] fail-closed: selector_lock 已存在")
    fd.write(json.dumps({"script_sha16": sha16(Path(__file__)),
                         "protocol_sha16": sha16(PROTO_P),
                         "started_at": time.strftime("%Y-%m-%d %H:%M:%S")},
                        ensure_ascii=False, indent=1))
    fd.close()

    proto = json.loads(PROTO_P.read_text(encoding="utf-8"))
    HG = proto["select_promotion"]["hard_gates_numeric"]
    dep = json.loads((REPO / "profiles/pku_certalpha/factor_lab_protocol_v1.json")
                     .read_text(encoding="utf-8"))
    AROOT = ROOT / "strategy_A"
    records = [json.loads(x) for x in
               (AROOT / "candidate_ledger.jsonl").read_text(
                   encoding="utf-8").splitlines() if x.strip()]
    daily = pd.read_parquet(AROOT / "mine_daily_ic.parquet")

    close, lim, y5, valid, tradable, panel, vol_ter = FEv.build_global()
    EXP = FEv.RUNS / args.exp
    detail, results = [], {}

    for k in (1, 2, 3, 4):
        pool = [r for r in records if r["fold"] == k and r.get("metrics")]
        if not pool:
            results[f"fold{k}"] = {"warn": "公共池空"}
            continue
        fc = FEv.FoldContext(k, close, lim, y5, valid, tradable, panel,
                             vol_ter, EXP)
        y_slice = fc.y_mine_slice
        trad_m = fc.trad_mine.to_numpy()
        y_notna = y_slice.notna().to_numpy()

        # ── alphascore: mine 段 excess_ann 现算 ──
        for r in pool:
            m = r["metrics"]
            direction = int(json.loads(r["params"])["direction"])
            v = fc.values(r["expression"]) * direction
            seg = v.loc[fc.s0:fc.s1].where(trad_m & y_notna)
            seg = pd.DataFrame(seg, index=y_slice.index, columns=y_slice.columns)
            n_ok = seg.notna().sum(axis=1)
            rk = seg.rank(axis=1, ascending=False)
            top = rk.le((n_ok // 10).clip(lower=1), axis=0) & seg.notna()
            yy = y_slice.where(seg.notna())
            day_ex = (yy.where(top).mean(axis=1) - yy.mean(axis=1))[n_ok >= 100]
            ex = float(day_ex.mean() * 252 / 5) if len(day_ex) else np.nan
            ic = m.get("ic_mean")
            to = m.get("turnover")
            to = to if to == to else 1.0
            icir = m.get("icir")
            icir = icir if icir == icir else 0.0
            ic = ic if ic == ic else 0.0
            ex = ex if ex == ex else 0.0
            r["_alphascore"] = round(
                0.4 * ic + 0.3 * ex + 0.3 * (1 - min(max(to, 0.0), 1.0))
                + 0.2 * np.clip(icir, -3, 3) / 3, 6)
            r["_excess_ann_mine"] = round(ex, 6)
            # pareto 所需字段
            r["_stability"] = r.get("stability") if r.get("stability") is not None else 0.0
            # risk_adjusted: bootstrap CI 下界
            dsub = daily[(daily["candidate_id"] == r["candidate_id"])]
            r["_boot_lo"] = block_boot_ci_lower(dsub["ic"].to_numpy())

        # ── 三选择器各选 top-20 ──
        picks = {}
        p_alpha = sorted(pool, key=lambda r: -r["_alphascore"])[:20]
        picks["alphascore"] = [r["candidate_id"] for r in p_alpha]
        dfp = pd.DataFrame([{
            "candidate_id": r["candidate_id"],
            "ic": r["metrics"].get("ic_mean"),
            "icir": r["metrics"].get("icir"),
            "stability": r["_stability"],
            "novelty": r["metrics"].get("novelty"),
            "coverage": r["metrics"].get("coverage"),
            "turnover": r["metrics"].get("turnover"),
            "complexity": r.get("complexity") or 0,
            "maxc": r["metrics"].get("max_abs_corr_incumbent"),
        } for r in pool])
        for c in ("ic", "icir", "stability", "novelty", "coverage"):
            dfp[c] = pd.to_numeric(dfp[c], errors="coerce")
        dfp["pareto_rank"] = pareto_ranks(
            dfp, maximize=["ic", "icir", "stability", "novelty", "coverage"],
            minimize=["turnover", "complexity", "maxc"])
        front = dfp[dfp.pareto_rank == 0].sort_values("ic", ascending=False)
        picks["pareto"] = front.head(20)["candidate_id"].tolist()
        p_risk = sorted(pool, key=lambda r: -(r["_boot_lo"]
                                              if r["_boot_lo"] == r["_boot_lo"]
                                              else -9))[:20]
        picks["risk_adjusted"] = [r["candidate_id"] for r in p_risk]

        # ── 选出集在 select 段一次性评估 ──
        by_id = {r["candidate_id"]: r for r in pool}
        eval_cache = {}
        sel_res = {}
        for sel_name, ids in picks.items():
            vals, surv, worsts = [], 0, []
            for cid in ids:
                if cid not in eval_cache:
                    r0 = by_id[cid]
                    direction = int(json.loads(r0["params"])["direction"])
                    m = FEv.evaluate(fc, r0["expression"], direction, "select")
                    stab = stability(
                        m["pos_month_share"] if m["pos_month_share"] == m["pos_month_share"] else 0.0,
                        m["worst_month_ic"] if m["worst_month_ic"] == m["worst_month_ic"] else 0.0,
                        m["state_consistency"] if m["state_consistency"] == m["state_consistency"] else 0.0)
                    available_sub = [x for x in (m["worst_month_ic"], m["worst_state_ic"])
                                     if np.isfinite(x)]
                    worst_sub = min(available_sub) if available_sub else np.nan
                    to = m["turnover"] if m["turnover"] == m["turnover"] else 1.0
                    fails = []
                    if m["pos_month_share"] != m["pos_month_share"] or \
                            m["pos_month_share"] < HG["pos_month_share_min"]:
                        fails.append("pos_month")
                    if not np.isfinite(worst_sub) or worst_sub < HG["worst_subsample_min"]:
                        fails.append("worst_sub")
                    if to > HG["turnover_max"]:
                        fails.append("turnover")
                    if not np.isfinite(m["max_abs_corr_incumbent"]) or m["max_abs_corr_incumbent"] >= HG["max_abs_corr"]:
                        fails.append("corr")
                    if not np.isfinite(m.get("top20_jaccard_max", np.nan)) or m["top20_jaccard_max"] >= HG["top20_jaccard_max"]:
                        fails.append("jaccard")
                    if int(by_id[cid].get("complexity") or 0) > HG["complexity_max"]:
                        fails.append("complexity")
                    eval_cache[cid] = (m, not fails, worst_sub, stab)
                m, ok_, worst_sub, stab = eval_cache[cid]
                vals.append(m["ic_mean"])
                surv += int(ok_)
                worsts.append(m["worst_month_ic"])
                detail.append({"fold": k, "candidate_id": cid,
                               "selected_by": sel_name,
                               "select_ic_mean": m["ic_mean"],
                               "select_gates_passed": ok_,
                               "select_worst_month": m["worst_month_ic"],
                               "select_worst_sub": worst_sub})
            vals = [x for x in vals if x == x]
            worsts = [x for x in worsts if x == x]
            sel_res[sel_name] = {
                "n_selected": len(ids),
                "select_rankic_mean": round(float(np.mean(vals)), 6) if vals else None,
                "select_survival_rate": round(surv / max(len(ids), 1), 4),
                "worst_period_rankic_mean": round(float(np.mean(worsts)), 6) if worsts else None,
                "worst_period_rankic_min": round(float(np.min(worsts)), 6) if worsts else None,
            }
        results[f"fold{k}"] = {"pool_evaluated": len(pool),
                               "pool_with_metrics": len(pool),
                               "selectors": sel_res}

    pd.DataFrame(detail).to_parquet(ROOT / "selector_detail.parquet")
    out = {"protocol_sha16": sha16(PROTO_P),
           "pool_source": "strategy_A mine 指标全集 (static 拒绝者无指标不入池)",
           "boot": {"block": BOOT_BLOCK, "B": BOOT_B, "seed": BOOT_SEED},
           "folds": results,
           "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "wall_s": round(time.time() - t0)}
    (ROOT / "selector_experiment.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SELECTOR_DONE folds=" + ",".join(results.keys()), flush=True)


if __name__ == "__main__":
    main()
