# -*- coding: utf-8 -*-
"""§2.10 细节扩展: 按家族落区 + 代表因子 + confirm 逐个展开."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

def q(arr):
    a = np.asarray([x for x in arr if x is not None and np.isfinite(x)], dtype=float)
    if a.size == 0:
        return None
    return {"n": int(a.size), "min": round(float(a.min()), 4), "p50": round(float(np.median(a)), 4),
            "max": round(float(a.max()), 4), "mean": round(float(a.mean()), 4)}

OUT = {}

# ---- 1) 快速层按家族 ----
fam_ic, fam_icir = {}, {}
for f in ("mine1000_zz1000.jsonl", "mine_r24_zz1000.jsonl"):
    for line in open(f"certalpha_runs/{f}", encoding="utf-8"):
        r = json.loads(line)
        fam = r.get("fam", "?")
        fam_ic.setdefault(fam, []).append(r.get("ic"))
        fam_icir.setdefault(fam, []).append(r.get("icir"))
OUT["L1_by_family"] = {k: {"rankic": q(v), "icir": q(fam_icir[k])} for k, v in fam_ic.items()}

# ---- 2) 快速层过闸 vs 拒绝 ----
pass_ic, pass_icir, rej_icir = [], [], []
for f in ("mine1000_zz1000.jsonl", "mine_r24_zz1000.jsonl"):
    for line in open(f"certalpha_runs/{f}", encoding="utf-8"):
        r = json.loads(line)
        st = r.get("status")
        if st == "pass":
            pass_ic.append(r.get("ic")); pass_icir.append(r.get("icir"))
        elif st == "reject":
            rej_icir.append(r.get("icir"))
OUT["L1_pass_vs_reject"] = {"pass": {"rankic": q(pass_ic), "icir": q(pass_icir)},
                             "reject_icir": q(rej_icir)}

# ---- 3) 官方过闸 33 个: 家族 + top10 ----
rows = []
for r in json.load(open("certalpha_runs/final_verified.json", encoding="utf-8")):
    if r.get("passed"):
        rows.append(("千因子", r.get("fam"), r.get("ic"), r.get("icir"), r.get("expr", "")[:52]))
for f in ("poolA_verified.json", "poolB_verified.json"):
    for r in json.load(open(f"certalpha_runs/{f}", encoding="utf-8")):
        if r.get("passed_off"):
            rows.append(("A3", r.get("fam"), r.get("ic_off"), r.get("icir_off"), r.get("expr", "")[:52]))
for ic_v, ii_v, ex in ((0.0683, 0.598, "ts_mean(rank(-corr(volume,close,20))+rank(-total_mv),5)"),
                        (0.0604, 0.507, "ts_mean(rank(-corr(volume,close,20))+rank(-total_mv),...)"),
                        (0.0757, 0.451, "rank(-ts_std(close/delay(close,1)-1,20))+rank(-total_mv)"),
                        (0.0610, 0.433, "ts_mean(rank(-ts_delta(close,5)/ts_std(close,5))+rank(-total_mv))")):
    rows.append(("R24", "cx_pv_fund", ic_v, ii_v, ex[:52]))
OUT["L2_rows_n"] = len(rows)
fam2 = {}
for src, fam, ic, ii, ex in rows:
    fam2.setdefault(fam, {"ic": [], "icir": []})
    fam2[fam]["ic"].append(ic); fam2[fam]["icir"].append(ii)
OUT["L2_by_family"] = {k: {"rankic": q(v["ic"]), "icir": q(v["icir"])} for k, v in fam2.items()}
top = sorted(rows, key=lambda r: -(r[3] or 0))[:10]
OUT["L2_top10"] = [{"src": s, "fam": f, "ic": ic, "icir": ii, "expr": ex} for s, f, ic, ii, ex in top]

# ---- 4) confirm 逐个展开 ----
conf = []
for l in open("certalpha_runs/workspace/history.jsonl", encoding="utf-8"):
    x = json.loads(l)
    if x.get("kind") != "confirm":
        continue
    rid = x.get("runId")
    m = x.get("metrics") or {}
    f = x.get("factor")
    fs = f.get("expr", "") if isinstance(f, dict) else str(f or "")
    conf.append({"run": rid, "status": x.get("status"),
                 "icir": m.get("icir"), "wf_icir": m.get("wf_icir"),
                 "dsr": m.get("dsr"), "pbo": m.get("pbo"),
                 "holdout_ic": m.get("holdout_mean_ic"),
                 "expr": fs[:60]})
OUT["confirm_runs"] = conf
with_icir = [c for c in conf if c.get("icir") is not None]
OUT["confirm_icir_all"] = q([c["icir"] for c in conf])

Path("certalpha_runs/ppt_metric_detail.json").write_text(
    json.dumps(OUT, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(OUT, ensure_ascii=False, indent=1)[:4500])
