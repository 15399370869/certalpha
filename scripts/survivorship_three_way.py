# -*- coding: utf-8 -*-
"""F1 幸存者偏差三方对账: 拆解冲击成本效应 vs 幸存者池效应.

A = zz1000_rerun_results.jsonl   (09-06 旧代码, 纯幸存池1000只)
B = survivorship_results_zz1000.jsonl (今日新代码含F2冲击, 纯幸存池1000只)
C = survivorship_results.jsonl   (今日新代码含F2冲击, 合并池1237只含退市)

幸存者池净效应 = C - B (同代码, 只差池)
冲击成本效应   = B - A (同池, 代码差=F2)
"""
import json
from pathlib import Path

ROOT = Path(r"D:\Quantity Finance\ai挖掘因子\certalpha/certalpha_runs")

FIELDS = [("rankic", "RankIC", 4), ("icir", "ICIR", 4),
          ("plat_ann_ret", "平台年化", 4), ("plat_sharpe", "平台Sharpe", 3),
          ("plat_max_dd", "平台MDD", 4), ("plat_win_rate", "胜率", 3)]


def load(fp, strip_suffix=True, last_only=False):
    out = {}
    if not Path(fp).exists():
        return out
    for ln in Path(fp).read_text(encoding="utf-8").splitlines():
        d = json.loads(ln)
        fid = d.get("factor_id", "")
        if strip_suffix:
            fid = fid.replace("_SURV", "").replace("_ZZ1000", "")
        m = d.get("metrics") or {}
        # A 文件含两组: [确认段981票725日, 挖掘段1000票2253日]; 取每组最新一条
        days = (d.get("data") or {}).get("days")
        prev = out.get(fid)
        if last_only and prev is not None and (prev[1].get("days") or 0) > (days or 0):
            continue
        out[fid] = (m, d.get("data") or {})
    return out


A = load(ROOT / "zz1000_rerun/zz1000_rerun_results.jsonl", last_only=True)
B = load(ROOT / "survivorship_stress/survivorship_results_zz1000.jsonl")
C = load(ROOT / "survivorship_stress/survivorship_results_zz1000_plus_delisted_2018.jsonl")

names = ["E4_三合一复合", "B2_背离平滑10", "R20×背离复合", "复合跨风格_R24x池A_v3"]
report = []
for n in names:
    a, b, c = A.get(n, ({}, {})), B.get(n, ({}, {})), C.get(n, ({}, {}))
    am, bm, cm = a[0], b[0], c[0]
    row = {"factor": n,
           "windows": {"A": {k: a[1].get(k) for k in ("stocks", "days", "start", "end")},
                       "B": {k: b[1].get(k) for k in ("stocks", "days", "start", "end")},
                       "C": {k: c[1].get(k) for k in ("stocks", "days", "start", "end")}}}
    for f, label, _nd in FIELDS:
        va, vb, vc = am.get(f), bm.get(f), cm.get(f)
        row[f] = {"A_旧代码_幸存池": va, "B_新代码_幸存池": vb, "C_新代码_含退市": vc,
                  "幸存者净效应C-B": (round(vc - vb, 4) if None not in (vb, vc) else None),
                  "代码代际差B-A": (round(vb - va, 4) if None not in (va, vb) else None)}
    report.append(row)

for row in report:
    print("=" * 76)
    print(row["factor"], "| 窗口:", row["windows"])
    for f, label, nd in FIELDS:
        r = row[f]
        print(f"  {label:10s} A={r['A_旧代码_幸存池']}  B={r['B_新代码_幸存池']}  C={r['C_新代码_含退市']}"
              f"  | 幸存者净效应={r['幸存者净效应C-B']}  代码代际差={r['代码代际差B-A']}")

out_fp = ROOT / "survivorship_stress/三方对账.json"
out_fp.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print("\n[saved]", out_fp)
