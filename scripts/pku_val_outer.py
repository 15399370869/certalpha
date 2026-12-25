# -*- coding: utf-8 -*-
"""pku_val_outer — validation 实验 outer 只读评估（协议阶段C）。

输入: strategy_X/promoted.json (select 单跑产物, select_runs=1 已锁)。
输出 (同目录):
  outer_metrics.parquet   — 每晋级因子 outer 段度量 (ic_mean/达标/日度IC json)
  outer_fusion_daily.parquet — 每折融合序列: 晋级因子逐日截面 pct-rank 等权 → RankIC 日序列
  outer_manifest.json     — 每折 n_mine/n_select/n_outer_qualified 与 Y (=qualified/120)

铁律: 只读评估, 不产生任何反馈给 bandit/tpe; 不触 sealed holdout。
outer 达标 (generator_experiment.Y): outer ic_mean>0 且 |ic_mean|>=0.01。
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
from certalpha.prescreen import daily_rank_ic  # noqa: E402
from certalpha.evaluation_protocol import (  # noqa: E402
    assert_protocol_binding, bind_protocol, default_protocol_ref, get_protocol,
)
import pku_factor_evaluate as FEv  # noqa: E402

PROTO_P = REPO / "profiles/pku_certalpha/factor_lab_validation_protocol_v1.json"
ROOT = REPO / "certalpha_runs/pku_factor_lab_validation_v1"
N_PER = 120
EVAL_PROTOCOL_REF = default_protocol_ref("outer")
EVAL_PROTOCOL = get_protocol(EVAL_PROTOCOL_REF)
OUTER_MIN_IC = float(EVAL_PROTOCOL["thresholds"]["min_outer_ic_mean"])
OUTER_MIN_ABS_IC = float(EVAL_PROTOCOL["thresholds"]["min_abs_outer_ic_mean"])


def sha16(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", required=True, choices=("A", "B", "C", "D"))
    ap.add_argument("--exp", default="pku_oof_v1")
    args = ap.parse_args()
    strat = args.strategy
    from pku_val_gate import require_campaign_pass
    require_campaign_pass(ROOT, script="pku_val_outer", protocol_path=PROTO_P)   # 审计 P0-2
    SROOT = ROOT / f"strategy_{strat}"
    t0 = time.time()

    promo_p = SROOT / "promoted.json"
    if not promo_p.exists():
        sys.exit(f"[outer:{strat}] fail-closed: promoted.json 不存在 — select 未跑")
    promoted = json.loads(promo_p.read_text(encoding="utf-8"))
    out_m_p = SROOT / "outer_manifest.json"
    if out_m_p.exists():
        sys.exit(f"[outer:{strat}] fail-closed: outer_manifest 已存在 (只读评估幂等保护)")

    FEv.tm.require_unlagged_market_prices()
    close, lim, y5, valid, tradable, panel, vol_ter = FEv.build_global()
    _binding = bind_protocol(
        EVAL_PROTOCOL_REF, universe_id="pku_all_a",
        universe_type="point_in_time", data_source="pku_csmar",
        date_start=min(x["outer_start"] for x in EVAL_PROTOCOL["folds"]["items"]),
        date_end=max(x["outer_end"] for x in EVAL_PROTOCOL["folds"]["items"]),
        data_hash=FEv.tm.batch_data_manifest_hash(),
    )
    assert_protocol_binding(_binding, stage="outer")
    EXP = FEv.RUNS / args.exp

    factor_rows, fusion_rows, folds_out = [], [], {}
    for fk in sorted(promoted):
        k = int(fk.replace("fold", ""))
        prom = promoted[fk].get("promoted", [])
        if not prom:
            folds_out[fk] = {"n_select_promoted": 0, "n_outer_qualified": 0,
                             "Y": 0.0, "warn": "无晋级因子 — Y=0 如实记录"}
            print(f"[outer:{strat} {fk}] 无晋级", flush=True)
            continue
        fc = FEv.FoldContext(k, close, lim, y5, valid, tradable, panel,
                             vol_ter, EXP)
        scores = []
        for p_ in prom:
            m = FEv.evaluate(fc, p_["expression"], int(p_["direction"]),
                             "outer", want_daily=True)
            ic_d = m.pop("ic_daily", {})
            qual = bool(m["ic_mean"] == m["ic_mean"]
                        and m["ic_mean"] > OUTER_MIN_IC
                        and abs(m["ic_mean"]) >= OUTER_MIN_ABS_IC)
            factor_rows.append({
                "fold": k, "candidate_id": p_["candidate_id"],
                "expression": p_["expression"], "direction": int(p_["direction"]),
                **{f"outer_{kk}": vv for kk, vv in m.items()},
                "outer_qualified": qual,
                "ic_daily": json.dumps({str(d_)[:10]: x_
                                        for d_, x_ in ic_d.items()})})
            v = fc.values(p_["expression"]) * int(p_["direction"])
            scores.append(v.loc[fc.o0:fc.o1].rank(axis=1, pct=True))
        # 融合: 等权 pct-rank (掩码/y 同窗切片 — 勿用全长掩码)
        fusion = sum(scores) / len(scores)
        pos0 = int(fc.outer_eval[0])
        pos1 = int(fc.outer_eval[-1]) + 1
        mask_s = fc.outer_mask2d[pos0:pos1]
        y_s = fc.y_outer.iloc[pos0:pos1]
        fr = daily_rank_ic(fusion.where(mask_s), y_s, min_stocks=30).dropna()
        for d_, x_ in fr.items():
            fusion_rows.append({"fold": k, "date": str(d_)[:10],
                                "fusion_rankic": float(x_)})
        n_qual = sum(1 for r in factor_rows
                     if r["fold"] == k and r["outer_qualified"])
        folds_out[fk] = {"n_select_promoted": len(prom),
                         "n_outer_qualified": n_qual,
                         "Y": round(n_qual / N_PER, 6),
                         "fusion_days": int(len(fr)),
                         "fusion_rankic_mean": round(float(fr.mean()), 6),
                         "outer_window": f"{fc.o0.date()}..{fc.o1.date()}"}
        print(f"[outer:{strat} {fk}] promoted={len(prom)} qualified={n_qual} "
              f"fusion_days={len(fr)} mean={fr.mean():.4f}", flush=True)

    if factor_rows:
        pd.DataFrame(factor_rows).to_parquet(SROOT / "outer_metrics.parquet")
    if fusion_rows:
        pd.DataFrame(fusion_rows).to_parquet(
            SROOT / "outer_fusion_daily.parquet", index=False)
    y_tot = sum(v["n_outer_qualified"] for v in folds_out.values())
    manifest = {
        "strategy": strat,
        "protocol_sha16": sha16(PROTO_P),
        "evaluation_protocol": _binding,
        "promoted_sha16": sha16(promo_p),
        "select_manifest_sha16": sha16(SROOT / "select_manifest.json"),
        "folds": folds_out,
        "Y_overall": round(y_tot / (len(folds_out) * N_PER), 6)
                     if folds_out else 0.0,
        "outer_qualified_total": y_tot,
        "sealed_holdout_read": False,
        "feedback_to_agent": 0,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wall_s": round(time.time() - t0),
    }
    out_m_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                       encoding="utf-8")
    done_msg = json.dumps({"Y_overall": manifest["Y_overall"],
                           "qualified": y_tot}, ensure_ascii=False)
    print(f"OUTER_DONE {done_msg}", flush=True)


if __name__ == "__main__":
    main()
