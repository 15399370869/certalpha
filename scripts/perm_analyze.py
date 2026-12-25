# -*- coding: utf-8 -*-
"""阶段3 置换检验汇总器 (预注册 d2_robust_v1 §5, 文档 docs/预注册_D2教师鲁棒性验证_v1.md)。

读取 K 个置换臂 exp 的 trial_ledger (每臂 1 条 fold1 catr_RA 记录),
对冻结参照 rank_ic 计算经验 p = (1 + #{IC_perm >= IC_obs}) / (K+1) 与 G3 判门。
K >= 19 才可能 p <= 0.05 (p_min = 1/(K+1))。

用法:
  python3 scripts/perm_analyze.py \
      --runs-root /gemini/data-1/robust_runs --glob 'robust_s3_perm_*' \
      --reference profiles/pku_certalpha/robust_reference_folds.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs-root", default="", help="臂 exp 目录的父路径 (空=仓库 certalpha_runs/pku_ml)")
ap.add_argument("--glob", default="robust_s3_perm_*")
ap.add_argument("--reference", required=True, help="robust_reference_folds.json 路径")
ap.add_argument("--fold", type=int, default=1)
ap.add_argument("--model-key", default="catr_RA")
ap.add_argument("--iters", type=int, default=400, help="置换臂训练轮数 (须如实登记)")
args = ap.parse_args()

root = Path(args.runs_root) if args.runs_root else \
    Path(__file__).resolve().parent.parent / "certalpha_runs" / "pku_ml"
model, featset = args.model_key.split("_")

ics, arms = [], []
for d in sorted(root.glob(args.glob)):
    lp = d / "trial_ledger.json"
    if not lp.is_file():
        continue
    ents = [e for e in json.loads(lp.read_text(encoding="utf-8"))
            if e["model"] == model and e["featset"] == featset and e["fold"] == args.fold]
    if not ents:
        continue
    ics.append(float(ents[0]["rank_ic_mean"]))
    arms.append(d.name)

ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))
ic_obs = float(ref[args.model_key][str(args.fold)]["rank_ic_mean"])
K = len(ics)
res = {"K": K, "arms": arms, "ic_obs_frozen": ic_obs, "iters_perm": args.iters}
if K < 19:
    res["error"] = f"K={K} < 19: p_min=1/(K+1)={1 / (K + 1):.3f} > 0.05, 不判门"
else:
    ics_a = np.asarray(ics)
    mean_p = float(ics_a.mean())
    p = (1 + int((ics_a >= ic_obs).sum())) / (K + 1)
    p95 = float(np.percentile(ics_a, 95))
    res.update({
        "mean_ic_perm": round(mean_p, 5),
        "std_ic_perm": round(float(ics_a.std(ddof=1)), 5),
        "max_ic_perm": round(float(ics_a.max()), 5),
        "p95_ic_perm": round(p95, 5),
        "empirical_p": round(p, 4),
        "gate_G3_1_p_le_0.05_and_abs_mean_le_0.02":
            bool(p <= 0.05 and abs(mean_p) <= 0.02),
        "gate_G3_2_p95_lt_observed": bool(p95 < ic_obs),
    })
print(json.dumps(res, ensure_ascii=False, indent=1))
