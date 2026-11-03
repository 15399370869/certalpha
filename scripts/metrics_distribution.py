# -*- coding: utf-8 -*-
"""全部挖掘因子评价指标分布表 (真实台账, 零合成).

总体:
  P1 mine1000 快速口径 4460 候选 (ic/icir/cov/to_annual/mono)
  P2 mine_r24 快速口径 929 评估 (ic/icir/cov/turn)
  P3 穷举复核 4241 被拒因子 (fast_icir vs 官方 icir/ic/cov + official_pass)
  P4 工作台 199 次运行 (rankic/icir/coverage/dsr/pbo/sharpe/turnover/max_dd)
输出: metrics_distribution.json (分位数表) 供 PPT 插入。
"""
import json
import math
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "certalpha_runs"


def qstats(vals):
    v = sorted(x for x in vals if x is not None and isinstance(x, (int, float))
               and not (isinstance(x, float) and math.isnan(x)))
    if len(v) < 5:
        return None
    def q(p):
        i = (len(v) - 1) * p
        lo, hi = int(i), min(int(i) + 1, len(v) - 1)
        return v[lo] + (v[hi] - v[lo]) * (i - lo)
    return {"n": len(v), "mean": round(sum(v) / len(v), 4),
            "min": round(v[0], 4), "p25": round(q(.25), 4), "p50": round(q(.5), 4),
            "p75": round(q(.75), 4), "p95": round(q(.95), 4), "max": round(v[-1], 4)}


def load(f):
    return [json.loads(l) for l in open(RUNS / f, encoding="utf-8") if l.strip()]


out = {}

# P1: mine1000
p1 = load("mine1000_zz1000.jsonl")
out["P1_mine1000_fast"] = {
    "n_rows": len(p1),
    "status_counts": {},
    "metrics": {k: qstats([r.get(k) for r in p1]) for k in
                ("ic", "icir", "cov", "to_annual", "mono")},
}
from collections import Counter
out["P1_mine1000_fast"]["status_counts"] = dict(Counter(r.get("status") for r in p1))

# P2: mine_r24
p2 = load("mine_r24_zz1000.jsonl")
out["P2_r24_fast"] = {
    "n_rows": len(p2),
    "metrics": {k: qstats([r.get(k) for r in p2]) for k in ("ic", "icir", "cov", "turn")},
}

# P3: fullverify (被初筛拒的 4241 个, 官方口径复核)
p3 = load("ps_fullverify.jsonl")
out["P3_fullverify4241"] = {
    "n_rows": len(p3),
    "official_pass_n": sum(1 for r in p3 if r.get("official_pass")),
    "metrics": {k: qstats([r.get(k) for r in p3]) for k in
                ("fast_icir", "ic", "icir", "cov")},
    "icir_by_pass": {"passed": qstats([r["icir"] for r in p3 if r.get("official_pass")]),
                     "rejected": qstats([r["icir"] for r in p3 if not r.get("official_pass")])},
}

# P4: workspace history (正式运行, 排除 ai_generate)
p4 = [r for r in load("workspace/history.jsonl")
      if r.get("kind") in ("prescreen", "confirm") and isinstance(r.get("metrics"), dict)]
m4 = [r["metrics"] for r in p4]
out["P4_workspace_runs"] = {
    "n_rows": len(p4),
    "kind_counts": dict(Counter(r.get("kind") for r in p4)),
    "status_counts": dict(Counter(r.get("status") for r in p4)),
    "metrics": {k: qstats([m.get(k) for m in m4]) for k in
                ("rankic", "icir", "coverage", "dsr", "pbo", "sharpe", "turnover", "max_dd")},
}
conf = [r["metrics"] for r in p4 if r.get("kind") == "confirm"]
out["P4_workspace_runs"]["confirm_only"] = {
    "n": len(conf),
    "metrics": {k: qstats([m.get(k) for m in conf]) for k in
                ("rankic", "icir", "dsr", "pbo", "sharpe")},
}

dst = RUNS / "metrics_distribution.json"
dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", dst)
# 控制台摘要
for pop, blk in out.items():
    print(f"\n== {pop} (n={blk['n_rows']})")
    ms = blk.get("metrics", {})
    for k, s in ms.items():
        if s:
            print(f"  {k:10s} n={s['n']:5d} mean={s['mean']:8.4f} p50={s['p50']:8.4f} "
                  f"p95={s['p95']:8.4f} max={s['max']:8.4f}")
