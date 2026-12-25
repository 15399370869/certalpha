# -*- coding: utf-8 -*-
"""汇总各层级因子的 RankIC/ICIR/wf-ICIR/DSR/PBO 分布, 输出 ppt_metric_ranges.json + 图."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
OUT = {}

def q(arr):
    a = np.asarray([x for x in arr if x is not None and np.isfinite(x)], dtype=float)
    if a.size == 0:
        return None
    return {"n": int(a.size), "min": round(float(a.min()), 4), "p25": round(float(np.percentile(a, 25)), 4),
            "p50": round(float(np.median(a)), 4), "p75": round(float(np.percentile(a, 75)), 4),
            "p95": round(float(np.percentile(a, 95)), 4), "max": round(float(a.max()), 4)}

# ---- 层1: 快速预筛 (4460 + 929) ----
ic_f, icir_f = [], []
for line in open("certalpha_runs/mine1000_zz1000.jsonl", encoding="utf-8"):
    r = json.loads(line)
    ic_f.append(r.get("ic")); icir_f.append(r.get("icir"))
for line in open("certalpha_runs/mine_r24_zz1000.jsonl", encoding="utf-8"):
    r = json.loads(line)
    ic_f.append(r.get("ic")); icir_f.append(r.get("icir"))
OUT["L1_fast"] = {"rankic": q(ic_f), "icir": q(icir_f)}

# ---- 层2: 官方复核过闸 (45 + 14 + 14 + 38选出) ----
ic_o, icir_o = [], []
fv = json.load(open("certalpha_runs/final_verified.json", encoding="utf-8"))
for r in fv:
    if r.get("passed"):
        ic_o.append(r.get("ic")); icir_o.append(r.get("icir"))
for f in ("poolA_verified.json", "poolB_verified.json"):
    for r in json.load(open(f"certalpha_runs/{f}", encoding="utf-8")):
        if r.get("passed_off"):
            ic_o.append(r.get("ic_off")); icir_o.append(r.get("icir_off"))
# R24 官方过闸 4 个: 实测值取自 combine_r24.log (官方 prescreen 复核输出)
for ic_v, ii_v in ((0.0683, 0.598), (0.0604, 0.507), (0.0757, 0.451), (0.0610, 0.433)):
    ic_o.append(ic_v); icir_o.append(ii_v)
OUT["L2_official_pass"] = {"rankic": q(ic_o), "icir": q(icir_o)}

# ---- 层3: confirm 运行 (wf_icir / dsr / pbo 从各 run 的 report_snapshot 提取) ----
wf, dsr, pbo, ho = [], [], [], []
n_conf = 0
for l in open("certalpha_runs/workspace/history.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("kind") != "confirm":
        continue
    rid = r.get("runId") or r.get("run_id")
    if not rid:
        continue
    n_conf += 1
    p = Path(f"certalpha_runs/workspace/{rid}/report_snapshot.json")
    if not p.exists():
        continue
    try:
        m = json.loads(p.read_text(encoding="utf-8")).get("metrics", {}) or {}
    except Exception:
        continue
    if m.get("wf_icir") is not None: wf.append(m["wf_icir"])
    if m.get("dsr") is not None: dsr.append(m["dsr"])
    if m.get("pbo") is not None: pbo.append(m["pbo"])
    if m.get("holdout_mean_ic") is not None: ho.append(m["holdout_mean_ic"])
OUT["L3_confirm"] = {"n_runs": n_conf, "wf_icir": q(wf), "dsr": q(dsr), "pbo": q(pbo), "holdout_ic": q(ho)}

# ---- 入池因子单点 ----
c = json.load(open("certalpha_runs/workspace/ws_20260905_152910_1a0022/report_snapshot.json", encoding="utf-8"))
m = c.get("metrics", {})
OUT["admitted"] = {k: m.get(k) for k in ("rankic", "icir", "wf_icir", "dsr", "pbo", "holdout_mean_ic", "sharpe")}

Path("certalpha_runs/ppt_metric_ranges.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(OUT, ensure_ascii=False, indent=1))
