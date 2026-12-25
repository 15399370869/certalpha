# -*- coding: utf-8 -*-
"""G3 修复后四方对账重算: 新 B(σ无前视) + 新 C + 旧 D(k=0, σ口径无关).

D 组 impact_k=0 → sig20 不进任何计算, G3 修复对其无影响, 沿用 09-07 结果。
输出: 四方对账_postG3.json + 控制台对照表。
"""
import json
from pathlib import Path

W = Path(__file__).resolve().parent.parent / "certalpha_runs" / "survivorship_stress"
NAMES = ["E4_三合一复合", "B2_背离平滑10", "R20×背离复合", "复合跨风格_R24x池A_v3"]


def load(fp, plat_key="platform_replica", metric_prefix="plat_"):
    out = {}
    for ln in (W / fp).read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        fid = r["factor_id"].replace("_SURV", "")
        if plat_key in r and r[plat_key]:
            p = r[plat_key]
            out[fid] = {"rankic": r.get("metrics", {}).get("rankic"),
                        "icir": r.get("metrics", {}).get("icir"),
                        "plat_ann_ret": p.get("ann_ret", p.get("plat_ann_ret")),
                        "plat_sharpe": p.get("sharpe", p.get("plat_sharpe")),
                        "plat_max_dd": p.get("max_dd", p.get("plat_max_dd")),
                        "plat_win_rate": p.get("win_rate", p.get("plat_win_rate")),
                        "impact_mean_bps": p.get("impact_mean_bps"),
                        "impact_worst_bps": p.get("impact_worst_bps")}
    return out


D = load("survivorship_results_zz1000_noimpact.jsonl")
B = load("survivorship_results_zz1000.jsonl")
C = load("survivorship_results_zz1000_plus_delisted_2018.jsonl")

assert set(D) >= set(NAMES) and set(B) >= set(NAMES), \
    f"D={len(D)} B={len(B)} C={len(C)}"
res = {"D_2106d_noimpact": D, "B_2106d_impact": B, "C_2106d_impact_delisted": C,
       "meta": {"note": "G3修复后(sig20 shift(2)无前视)重算; D组k=0不受影响沿用09-07",
                "date": "2026-09-08"}}
print(f"{'因子':<16} {'D无冲击':>8} {'B有冲击':>8} {'C含退市':>8} {'冲击虚增':>8} {'幸存虚增':>8}")
ia, sa = [], []
for k in NAMES:
    if k not in C:
        print(f"{k:<16} C 缺")
        continue
    d, b, c = D[k]["plat_ann_ret"], B[k]["plat_ann_ret"], C[k]["plat_ann_ret"]
    imp, surv = (d - b) * 100, (b - c) * 100
    ia.append(imp); sa.append(surv)
    print(f"{k:<16} {d*100:>+7.1f}% {b*100:>+7.1f}% {c*100:>+7.1f}% "
          f"{imp:>7.1f}p {surv:>7.1f}p")
print(f"{'平均':<16} {'':>8} {'':>8} {'':>8} {sum(ia)/len(ia):>7.1f}p {sum(sa)/len(sa):>7.1f}p")
res["summary"] = {"impact_avg_pp": round(sum(ia)/len(ia), 1),
                  "survivorship_avg_pp": round(sum(sa)/len(sa), 1)}
(W / "四方对账_postG3.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
print("[saved]", W / "四方对账_postG3.json")
