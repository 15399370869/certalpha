# -*- coding: utf-8 -*-
"""初筛准确率审计: 对被快速口径拒绝的候选做官方二次验证.

问题: prescreen 是"廉价闸门", 它的假阴性(错杀真因子)从未被量化过。
方法: 从 mine1000 台账取快速拒绝候选, 按 ICIR 距闸门远近分层抽样,
      用官方 prescreen(全量口径)复核 → 各层假阴性率。

分层(快速口径 |ICIR|):
  L1 擦线拒绝 0.25-0.30   (最可疑: 快速口径低估?)
  L2 近闸 0.15-0.25
  L3 远闸 0.05-0.15
  L4 死透 <0.05
每层随机抽 40 个(固定 seed 可复现), 官方口径判 pass/fail。
输出: 各层假阴性率 + 加权总体估计 + 结论(闸门是否需要保守带调整)。
"""
import sys, json, time, random
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from pathlib import Path

from certalpha._paths import DATA_DIR
from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.prescreen import prescreen, PrescreenThresholds
from certalpha.orchestrator import compile_expression, FactorSpec

UNI = "zz1000"
N_PER_LAYER = 40
SEED = 20260904

print("装载面板(pickle 缓存)...", flush=True)
t0 = time.time()
bundle = build_panel(Path(f"{DATA_DIR}/akshare_cache/{UNI}"))
close = bundle.close[bundle.codes]
open_ = bundle.open_[bundle.codes]
fwd = build_fwd_returns(close, 5, open_=open_, timing="next_open")
panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
print(f"OK {close.shape} | {time.time()-t0:.0f}s", flush=True)

# 读快速台账, 取拒绝候选
rows = []
for line in open("certalpha_runs/mine1000_zz1000.jsonl", encoding="utf-8"):
    try:
        r = json.loads(line)
    except Exception:
        continue
    if r.get("expr") is None:
        continue
    rows.append(r)
print(f"台账总数: {len(rows)}")

def icir_abs(r):
    try:
        return abs(float(r.get("icir") or 0))
    except Exception:
        return 0.0

# 快速拒绝 = 未过快速闸(|IC|>=0.02 & |ICIR|>=0.3 & cov>=0.8)
def fast_passed(r):
    return (abs(float(r.get("ic") or 0)) >= 0.02 and icir_abs(r) >= 0.3
            and float(r.get("cov") or 0) >= 0.8)

rejected = [r for r in rows if not fast_passed(r)]
print(f"快速拒绝: {len(rejected)}")

layers = {
    "L1_擦线0.25-0.30": [r for r in rejected if 0.25 <= icir_abs(r) < 0.30],
    "L2_近闸0.15-0.25": [r for r in rejected if 0.15 <= icir_abs(r) < 0.25],
    "L3_远闸0.05-0.15": [r for r in rejected if 0.05 <= icir_abs(r) < 0.15],
    "L4_死透<0.05":     [r for r in rejected if icir_abs(r) < 0.05],
}
rng = random.Random(SEED)
th = PrescreenThresholds()
report = {}
t_eval = time.time()
for lname, lrows in layers.items():
    sample = rng.sample(lrows, min(N_PER_LAYER, len(lrows)))
    n_pass, details = 0, []
    for r in sample:
        expr = r["expr"]
        try:
            spec = FactorSpec("audit", "x", "x", expr)
            fn = compile_expression(spec, panel)
            pr = prescreen(fn, panel, fwd, thresholds=th, info_metrics=False)
            if pr.passed:
                n_pass += 1
                details.append({"expr": expr, "fast_icir": r.get("icir"),
                                "official_ic": pr.mean_rankic,
                                "official_icir": pr.icir})
        except Exception:
            pass
    rate = n_pass / len(sample) if sample else 0.0
    report[lname] = {"layer_n": len(lrows), "sampled": len(sample),
                     "official_pass": n_pass, "fn_rate": round(rate, 3),
                     "passers": details}
    print(f"{lname}: 层内 {len(lrows)}, 抽 {len(sample)}, 官方过闸 {n_pass} "
          f"(假阴性率 {rate:.1%})", flush=True)

# 加权总体假阴性估计
tot_rej = sum(v["layer_n"] for v in report.values())
wfn = sum(v["layer_n"] * v["fn_rate"] for v in report.values()) / max(tot_rej, 1)
report["_summary"] = {"total_rejected": tot_rej,
                      "weighted_fn_rate": round(wfn, 4),
                      "est_false_negatives": int(round(wfn * tot_rej))}
print(f"\n加权总体假阴性率: {wfn:.2%} → 估计错杀 {wfn*tot_rej:.0f} 个")
json.dump(report, open("certalpha_runs/prescreen_accuracy_audit.json", "w",
                       encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"写出 prescreen_accuracy_audit.json | {time.time()-t_eval:.0f}s")
