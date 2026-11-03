# -*- coding: utf-8 -*-
"""pku_dl_combine — DL 腿合成: 过闸因子逐日截面 pct-rank 等权平均 (机械规则).

规则来源: pku_portfolio/inputs/dl_kronos_oof_manifest.json 登记的
  "过闸因子逐日截面 pct-rank 等权平均 (机械规则, 与组合结果无关)"
该规则 2026-10-09 首次执行时未留脚本, 本文件为按登记规则重建的实现,
并以 --verify-legacy 对历史件做逐值复现校验(实现正确性门).

用法:
  # 校验实现: 用对照份(本机 CPU D3)重算, 须与历史 out_sha256 逐位一致
  .venv/Scripts/python.exe scripts/pku_dl_combine.py --verify-legacy

  # 正式合成 (裁定 A: 云上 GPU 份为正式产物)
  .venv/Scripts/python.exe scripts/pku_dl_combine.py \
      --run-dir certalpha_runs/pku_dl/kronos_run_v1 \
      --eval-report certalpha_runs/pku_dl/kronos_eval_gpu_v1/eval_report.json \
      --out certalpha_runs/pku_portfolio/inputs/dl_kronos_oof_gpu.parquet
"""
import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
ALL_FACTORS = ["DL01", "DL02", "DL03", "DL04"]
# 历史件登记值 (2026-10-09, 本机 CPU 份产物), 作实现正确性门
LEGACY_OUT_SHA = "a82249f7fba5d718141e5144f1efb72e79c08a12761aae2d77ceac172ca3a640"
LEGACY_EVAL_SHA = "b2ecbb6a56d2297f49ee38a8399dba8eeebd84d5f9334821110e3ba4f26d014a"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_panels(run_dir: Path) -> dict:
    """读宽面板 (与 pku_dl_eval.load_factor_panels 同构)."""
    panels = {}
    for c in ALL_FACTORS:
        f = run_dir / f"factor_panel_{c}.parquet"
        if f.is_file():
            panels[c] = pd.read_parquet(f)
    if panels:
        return panels
    rows = {}
    for f in sorted((run_dir / "factors").glob("anchor_*.parquet")):
        d = pd.read_parquet(f)
        dt = pd.Timestamp(f.stem[len("anchor_"):])
        for c in ALL_FACTORS:
            rows.setdefault(c, {})[dt] = d[c]
    return {c: pd.DataFrame(v).T.sort_index() for c, v in rows.items()}


def combine(panels: dict, selected: list, variant: str = "skipna") -> pd.DataFrame:
    """逐日截面 pct-rank -> 逐格等权平均 (输出与输入同形 日期x股票).

    variant:
      skipna     — np.nanmean: 某因子该格缺失时用剩余因子 (分母=非NA数)
      propagate  — sum(ranks)/k: 任一因子该格缺失则整格缺失 (NaN 传染)
    两种语义由 --verify-legacy 对历史件复现结果判定, 不凭猜测取用.
    """
    ref = panels[selected[0]]
    idx, cols = ref.index, ref.columns
    ranks = [panels[c].reindex(index=idx, columns=cols).rank(axis=1, pct=True)
             for c in selected]
    if variant == "skipna":
        stack = np.stack([r.to_numpy(dtype="float64") for r in ranks], axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # 全NA行 -> NaN
            m = np.nanmean(stack, axis=0)
        out = pd.DataFrame(m, index=idx, columns=cols)
    elif variant == "propagate":
        acc = ranks[0]
        for r in ranks[1:]:
            acc = acc.add(r)                 # 同形同索引逐格相加, NaN 传染
        out = acc / float(len(ranks))
    else:
        raise ValueError(f"unknown variant: {variant}")
    out.index.name = ref.index.name
    out.columns.name = ref.columns.name
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="certalpha_runs/pku_dl/kronos_run_v1")
    ap.add_argument("--eval-report", default="",
                    help="eval_report.json 路径; 省略则用 --selected")
    ap.add_argument("--selected", default="DL01,DL03,DL04",
                    help="过闸因子 (逗号分隔); 与 eval_report 同给时以 eval 为准")
    ap.add_argument("--out", default="certalpha_runs/pku_portfolio/inputs/dl_kronos_oof.parquet")
    ap.add_argument("--verify-legacy", action="store_true",
                    help="用对照份 cpu_d3_ref 重算并与历史 out_sha256 逐位比对 (实现门)")
    ap.add_argument("--variant", default="skipna", choices=["skipna", "propagate"],
                    help="NaN 语义变体; 由 verify-legacy 判定历史实现采用哪一种")
    ap.add_argument("--legacy-run-dir", default="certalpha_runs/pku_dl/kronos_run_v1_cpu_d3_ref")
    ap.add_argument("--legacy-eval", default="certalpha_runs/pku_dl/kronos_eval_v1/eval_report.json")
    args = ap.parse_args()

    if args.verify_legacy:
        run_dir = REPO / args.legacy_run_dir
        ev = REPO / args.legacy_eval
        sel = args.selected
        ev_sha = ""
        if ev.is_file():
            rep = json.loads(ev.read_text(encoding="utf-8"))
            sel = ",".join(rep["dl_selected"])
            ev_sha = sha256_file(ev)
            if ev_sha != LEGACY_EVAL_SHA:
                print(f"[combine] 警告: 对照 eval_report sha={ev_sha[:16]} "
                      f"!= 历史登记 {LEGACY_EVAL_SHA[:16]} (历史件可能被改)")
        selected = sel.split(",")
        print(f"[combine] verify-legacy  run_dir={args.legacy_run_dir}  "
              f"selected={selected}  variant={args.variant}")
        panels = load_panels(run_dir)
        out = combine(panels, selected, variant=args.variant)
        tmp = REPO / "certalpha_runs/pku_dl/_verify_legacy_dl_kronos_oof.parquet"
        out.to_parquet(tmp)
        h = sha256_file(tmp)
        same = (h == LEGACY_OUT_SHA)
        print(f"[combine] 重算 out_sha256={h}")
        print(f"[combine] 历史登记     ={LEGACY_OUT_SHA}")
        # 与历史件逐值比对 (文件 SHA 可能因 parquet 元数据有别, 数据必须逐位相同)
        legacy = REPO / "certalpha_runs/pku_portfolio/inputs/dl_kronos_oof.parquet"
        if legacy.is_file():
            a, b = pd.read_parquet(legacy), out
            vals_equal = a.equals(b)
            print(f"[combine] 与历史件数据 equals={vals_equal}  shape={a.shape} vs {b.shape}")
        else:
            vals_equal = False
            print("[combine] 历史件缺失")
        print("[combine] VERIFY_OK" if (same or vals_equal) else "[combine] VERIFY_FAIL")
        tmp.unlink(missing_ok=True)
        return

    # ---- 正式合成 ----
    run_dir = REPO / args.run_dir
    if args.eval_report:
        rep = json.loads((REPO / args.eval_report).read_text(encoding="utf-8"))
        selected = list(rep["dl_selected"])
        eval_sha = sha256_file(REPO / args.eval_report)
    else:
        selected = args.selected.split(",")
        eval_sha = ""
    excluded = [c for c in ALL_FACTORS if c not in selected]
    print(f"[combine] run_dir={args.run_dir}  selected={selected}  excluded={excluded}")

    panels = load_panels(run_dir)
    assert panels, f"[combine] 无因子面板: {run_dir}"
    out = combine(panels, selected, variant=args.variant)
    out_path = REPO / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path)

    manifest = {
        "rule": "过闸因子逐日截面 pct-rank 等权平均 (机械规则, 与组合结果无关)",
        "selected": selected,
        "excluded": excluded,
        "shape": [int(out.shape[0]), int(out.shape[1])],
        "anchor_dates": int(out.shape[0]),
        "sources_sha256": {c: sha256_file(run_dir / f"factor_panel_{c}.parquet")
                           for c in selected},
        "eval_report_sha256": eval_sha,
        "out_sha256": sha256_file(out_path),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "generator": "scripts/pku_dl_combine.py (按 2026-10-09 登记规则重建)",
    }
    mp = out_path.parent / (out_path.stem + "_manifest.json")
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[combine] shape={list(out.shape)} out_sha256={manifest['out_sha256']}")
    print(f"[combine] DONE -> {out_path.name}  manifest={mp.name}")


if __name__ == "__main__":
    main()
