# -*- coding: utf-8 -*-
"""g1_judge — 阶段1 G1 判定器 (语义=用户裁定修订版, 用户裁定+2026-10-12)。

预注册: docs/预注册_D2教师鲁棒性验证_v1.md §3 判据表 + 状态节裁定记录。
臂清单直接 import pku_matrix.stage1_preset() (同一份机器可读预注册, 46 臂)。

判定 (阈值=建议值, 语义=裁定版):
  G1-1  翻负臂占比 = #{臂 mean_rankic <= 0} / 46            < 25%
  G1-2  扰动臂均值 mean_rankic (46 臂等权)                     >= 基线 - 0.02
  G1-3  四族聚合均值 {seed, params, features, alpha} 最差一族   > 0
  G1-4  LOFO 七臂 mean_rankic                                 全部 > 0
基线 = 参照件 _baseline_folds_1_4.mean_rankic (同折同口径, 程序化)。

fail-closed: 任一臂缺 model_oof_summary → INCOMPLETE, exit 2 (不判门)。
输出: 逐臂表 + 四门判定 + 总判定 JSON; exit 0=PASS / 1=FAIL / 2=INCOMPLETE。
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pku_matrix import stage1_preset  # noqa: E402  同一预注册清单


def arm_family(name: str) -> str:
    """robust_s1_<tag>_f<k> → 族别 (裁定口径四族)。"""
    tag = name.split("_")[2]  # robust_s1_TAG_fK
    if tag.startswith("seed"):
        return "seed"
    if tag.startswith(("depth", "trees", "lr", "l2")):
        return "params"
    if tag.startswith("a") and tag[1:].isdigit():
        return "alpha"
    return "features"  # Ronly / lofo_* / drop*


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="/gemini/data-1/robust_runs")
    ap.add_argument("--reference", default="profiles/pku_certalpha/robust_reference_folds.json")
    ap.add_argument("--src", default=str(Path(__file__).resolve().parent.parent))
    args = ap.parse_args()

    ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    baseline = float(ref["_baseline_folds_1_4"]["mean_rankic"])
    gate2_line = round(baseline - 0.02, 5)
    jobs = stage1_preset()
    assert len(jobs) == 46, f"预注册臂数变了: {len(jobs)} != 46"

    runs_root = Path(args.runs_root)
    rows, missing = [], []
    for j in jobs:
        exp = runs_root / j["name"]
        featset = ("R" if "--models" in j["args"]
                   and j["args"][j["args"].index("--models") + 1].endswith("_R")
                   else "RA")
        sp = exp / "metrics" / "model_oof_summary.json"
        if not sp.is_file():
            missing.append(j["name"])
            continue
        summ = json.loads(sp.read_text(encoding="utf-8"))
        ent = next((e for e in summ if e["model"] == "catr" and e["featset"] == featset),
                   None)
        if ent is None:
            missing.append(j["name"])
            continue
        rows.append({"name": j["name"], "family": arm_family(j["name"]),
                     "featset": featset, "mean_rankic": float(ent["mean_rankic"]),
                     "icir": ent.get("icir"), "pos": ent.get("pos_ic_share"),
                     "n_oof_days": ent.get("n_oof_days")})

    print(f"arms={len(rows)} missing={len(missing)} baseline={baseline} "
          f"gate_G1_2_line={gate2_line}")
    for r in sorted(rows, key=lambda x: x["mean_rankic"]):
        print(f"  {r['mean_rankic']:+.5f}  {r['family']:8s} {r['name']}")

    if missing:
        print("INCOMPLETE missing arms:", *missing, sep="\n  ")
        print(json.dumps({"verdict": "INCOMPLETE", "n": len(rows),
                          "missing": missing}, ensure_ascii=False))
        sys.exit(2)

    n = len(rows)
    flips = [r["name"] for r in rows if r["mean_rankic"] <= 0]
    share = len(flips) / n
    arms_mean = sum(r["mean_rankic"] for r in rows) / n
    fams = {}
    for fam in ("seed", "params", "features", "alpha"):
        vals = [r["mean_rankic"] for r in rows if r["family"] == fam]
        fams[fam] = round(sum(vals) / len(vals), 5) if vals else None
    lofo_by_fam: dict = {}
    for r in rows:
        if "_lofo_" in r["name"]:
            fam = r["name"].split("_")[3]  # robust_s1_lofo_<family>_f<k>
            lofo_by_fam.setdefault(fam, []).append(r["mean_rankic"])
    lofo_fam_mean = {f: round(sum(v) / len(v), 5) for f, v in lofo_by_fam.items()}

    g1_1 = share < 0.25
    g1_2 = round(arms_mean, 5) >= gate2_line
    g1_3 = all(v is not None and v > 0 for v in fams.values())
    # G1-4 裁定语义: LOFO 七个特征族的"单独结果"(族聚合, 每族 fold1+fold4 两臂均值) 全部 > 0
    g1_4 = len(lofo_fam_mean) == 7 and all(v > 0 for v in lofo_fam_mean.values())

    res = {
        "G1_1_flip_share": {"value": round(share, 4), "n_flip": len(flips),
                            "threshold": "<0.25", "pass": bool(g1_1),
                            "flip_arms": flips},
        "G1_2_arms_mean": {"value": round(arms_mean, 5), "baseline": baseline,
                           "threshold": f">={gate2_line}", "pass": bool(g1_2)},
        "G1_3_worst_family": {"families": fams,
                              "worst": min((k for k, v in fams.items() if v is not None),
                                           key=lambda k: fams[k]),
                              "threshold": ">0", "pass": bool(g1_3)},
        "G1_4_lofo": {"n_families": len(lofo_fam_mean), "families": lofo_fam_mean,
                      "worst_family": (min(lofo_fam_mean, key=lofo_fam_mean.get)
                                       if lofo_fam_mean else None),
                      "threshold": "7族聚合均值全>0", "pass": bool(g1_4)},
    }
    overall = g1_1 and g1_2 and g1_3 and g1_4
    res["verdict"] = "PASS" if overall else "FAIL"
    res["conclusion_if_fail"] = ("未通过" if not overall else
                                 "通过 G1 全部门槛")
    for k in ("G1_1_flip_share", "G1_2_arms_mean", "G1_3_worst_family", "G1_4_lofo"):
        v = res[k]
        print(f"{k}: pass={v['pass']} {json.dumps({kk: vv for kk, vv in v.items() if kk != 'pass'}, ensure_ascii=False)}")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()
