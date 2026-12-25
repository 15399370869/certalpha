# -*- coding: utf-8 -*-
"""汇总已挖因子的 RankIC / ICIR / wf-ICIR / DSR / PBO 分布, 供 PPT 新增页使用.

来源(全部真实工件):
  1. certalpha_runs/mine1000_zz1000.jsonl   4460 候选快速口径 ic/icir
  2. certalpha_runs/mine_r24_zz1000.jsonl   929 评估快速口径 ic/icir
  3. certalpha_runs/ps_fullverify.jsonl     4241 被拒因子官方复核 ic/icir
  4. certalpha_runs/workspace/*/ledger.jsonl confirm 全链: wf_icir/dsr/pbo/holdout
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np

out = {}

def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

# 快速口径两批
m1 = load_jsonl("certalpha_runs/mine1000_zz1000.jsonl")
m2 = load_jsonl("certalpha_runs/mine_r24_zz1000.jsonl")
fast_ic = np.array([r["ic"] for r in m1 + m2 if r.get("ic") is not None])
fast_icir = np.array([r["icir"] for r in m1 + m2 if r.get("icir") is not None])
fast_pass_icir = np.array([r["icir"] for r in m1 + m2 if r.get("status") == "pass" and r.get("icir") is not None])

# 官方复核 (被拒4241 + 过闸15)
fv = load_jsonl("certalpha_runs/ps_fullverify.jsonl")
off_ic = np.array([r["ic"] for r in fv if r.get("ic") is not None])
off_icir = np.array([r["icir"] for r in fv if r.get("icir") is not None])
off_pass = [r for r in fv if r.get("official_pass")]

def q(a, name):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "min": round(float(a.min()), 4),
            "p10": round(float(np.percentile(a, 10)), 4),
            "p25": round(float(np.percentile(a, 25)), 4),
            "p50": round(float(np.percentile(a, 50)), 4),
            "p75": round(float(np.percentile(a, 75)), 4),
            "p90": round(float(np.percentile(a, 90)), 4),
            "max": round(float(a.max()), 4),
            "mean": round(float(a.mean()), 4)}

out["fast_ic"] = q(fast_ic, "ic")
out["fast_icir"] = q(fast_icir, "icir")
out["fast_pass_icir"] = q(fast_pass_icir, "icir_pass")
out["official_reject_ic"] = q(off_ic, "ic")
out["official_reject_icir"] = q(off_icir, "icir")
out["official_pass_n"] = len(off_pass)
out["official_pass_ic"] = q([r["ic"] for r in off_pass], "ic")
out["official_pass_icir"] = q([r["icir"] for r in off_pass], "icir")

# confirm 全链读数: 扫 workspace ledger stages.fullcheck / dsr / holdout
wf, dsr, pbo, ho = [], [], [], []
n_confirm = 0
for lp in Path("certalpha_runs/workspace").glob("*/ledger.jsonl"):
    for line in open(lp, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        st = r.get("stages")
        if not isinstance(st, dict):
            continue
        if "fullcheck" not in st and "dsr_population" not in st:
            continue
        n_confirm += 1
        fc = st.get("fullcheck") or {}
        wf_v = (fc.get("walk_forward") or {}).get("wf_icir")
        dsr_v = (fc.get("dsr") or {}).get("probability")
        pbo_v = (fc.get("pbo") or {}).get("pbo")
        if wf_v is not None:
            wf.append(wf_v)
        if dsr_v is not None:
            dsr.append(dsr_v)
        if pbo_v is not None and pbo_v == pbo_v:
            pbo.append(pbo_v)
        break  # 每 run 只取首条含全链的

out["confirm_runs_scanned"] = n_confirm
out["wf_icir"] = q(wf, "wf")
out["dsr"] = q(dsr, "dsr")
out["pbo"] = q(pbo, "pbo")
out["dsr_ge_095"] = int(sum(1 for x in dsr if x >= 0.95))
out["dsr_eq_0"] = int(sum(1 for x in dsr if x <= 0.0))
out["pbo_lt_05"] = int(sum(1 for x in pbo if x < 0.5))

# r24 官方过闸 4 因子
try:
    d24 = json.loads(Path("certalpha_runs/mine_r24_sel_zz1000.json").read_text(encoding="utf-8"))
    passed = d24.get("passed", [])
    out["r24_official_pass"] = {
        "n": len(passed),
        "ic": q([x.get("ic") for x in passed], "ic"),
        "icir": q([x.get("icir") for x in passed], "icir"),
    }
except Exception as e:
    out["r24_err"] = str(e)

# A3 无泄漏池 7 因子官方读数
try:
    pa = json.loads(Path("certalpha_runs/poolA_verified.json").read_text(encoding="utf-8"))
    items = pa if isinstance(pa, list) else pa.get("passed", [])
    out["poolA"] = {"n": len(items),
                    "ic": q([x.get("ic") for x in items], "ic"),
                    "icir": q([x.get("icir") for x in items], "icir")}
except Exception as e:
    out["poolA_err"] = str(e)

# 入池证书精确值
try:
    c = json.loads(Path("certalpha_runs/workspace/ws_20260905_152910_1a0022/report_snapshot.json").read_text(encoding="utf-8"))
    m = c.get("metrics", {})
    out["admitted"] = {k: m.get(k) for k in ("rankic", "icir", "wf_icir", "dsr", "pbo", "holdout_mean_ic", "sharpe", "annual_turnover") if k in m}
except Exception as e:
    out["admitted_err"] = str(e)

Path("certalpha_runs/factor_metric_ranges.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
