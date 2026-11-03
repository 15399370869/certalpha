# -*- coding: utf-8 -*-
"""pku_b0_panel — B0 腿: 折内 top20 公式 Alpha 的 OOF 得分面板 (date x stock).

口径 (与 RA 选择/深圳嵌套同精神, 预注册于脚本头, 跑前固定):
  每折   = fold{k}_selected.json 的 top20 {expression, direction} (选择窗 ⊂ train, EMB purge, 无 val 前视)
  得分   = mean( cs_rank(direction * expr_value) ), 逐格除以有效表达式数
  窗口   = 该折 val 窗 (fold_manifest.json 权威), 与 B1 OOF 同窗 (872 天); 其余日期 NaN
  输出   = certalpha_runs/pku_portfolio/inputs/b0_formula_oof.parquet + b0_manifest.json
用法:
  .venv/Scripts/python.exe scripts/pku_b0_panel.py
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np
import pandas as pd

from certalpha import pku_factor_runtime as tf  # noqa: E402
from certalpha.orchestrator import compile_expression  # noqa: E402

ALPHA_DIR = REPO / "certalpha_runs" / "pku_ml" / "pku_oof_v1" / "alpha"
FOLD_MANIFEST = REPO / "certalpha_runs" / "pku_ml" / "pku_oof_v1" / "fold_manifest.json"
OUT_DIR = REPO / "certalpha_runs" / "pku_portfolio" / "inputs"
N_TOP_EXPECT = 20


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    args = ap.parse_args()  # noqa: F841
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fm = json.loads(FOLD_MANIFEST.read_text(encoding="utf-8"))
    folds = {int(f["fold"]): (f["val"][0], f["val"][1]) for f in fm["folds"]}
    assert sum(f["val_days"] for f in fm["folds"]) == 872

    print(f"[b0] panel build ...", flush=True)
    panel = tf.build_multifield_panel("train")
    # 行物理截断 dev_end (holdout 段不进因子计算; ts 窗口因果, 截断不影响 dev 值)
    from certalpha import pku_data as tm  # noqa: E402
    close_full = tm.load_panel("train", "close")
    dev_end = close_full.index[close_full.index < tm.FINAL_VAL_START][-1]
    panel = panel.loc[:dev_end].copy()
    idx = panel.index
    # 表达式输出列 = 股票代码 (panel 本体是 (field, code) MultiIndex)
    stocks = pd.Index(sorted(set(panel.columns.get_level_values(1))))
    print(f"[b0] panel T={len(idx)} N={len(stocks)} dev_end={idx[-1].date()} "
          f"({time.time() - t0:.0f}s)", flush=True)

    master = pd.DataFrame(np.nan, index=idx, columns=stocks, dtype=np.float32)
    manifest = {"rule": "mean cs_rank(direction*expr) over fold top20, val windows only (OOF)",
                "n_codes": int(len(stocks)), "dev_end": str(idx[-1].date()), "folds": {}}
    covered = np.zeros(len(idx), dtype=bool)

    for k in sorted(folds):
        v0s, v1s = folds[k]
        v0, v1 = idx.searchsorted(pd.Timestamp(v0s)), idx.searchsorted(pd.Timestamp(v1s))
        assert v0 <= v1, f"fold{k} val 窗空"
        assert not covered[v0:v1 + 1].any(), f"fold{k} val 窗与他折重叠"
        covered[v0:v1 + 1] = True
        sj = ALPHA_DIR / f"fold{k}_selected.json"
        top = json.loads(sj.read_text(encoding="utf-8"))["top"]
        assert len(top) == N_TOP_EXPECT, f"fold{k} top={len(top)} != {N_TOP_EXPECT}"
        tot = pd.DataFrame(0.0, index=idx[v0:v1 + 1], columns=stocks)
        cnt = pd.DataFrame(0.0, index=idx[v0:v1 + 1], columns=stocks)
        n_ok = 0
        for it in top:
            v = compile_expression(tf._Spec(it["expression"]), panel)(panel)
            assert v.shape == (len(idx), len(stocks)) and v.columns.equals(stocks), \
                f"fold{k} 表达式输出形状/列不符: {v.shape}"
            signed = v * float(it["direction"])
            r = signed.rank(axis=1, pct=True)
            sub = r.iloc[v0:v1 + 1]
            m = sub.notna()
            tot = tot.add(sub.fillna(0.0), fill_value=0.0)
            cnt = cnt.add(m.astype(float), fill_value=0.0)
            n_ok += 1
        score = tot / cnt.replace(0.0, np.nan)
        assert int(score.notna().sum().sum()) > 0, f"fold{k} B0 全 NaN"
        master.iloc[v0:v1 + 1] = score.to_numpy(np.float32)
        manifest["folds"][str(k)] = {
            "val": [v0s, v1s], "val_days": int(v1 - v0 + 1), "n_expr": n_ok,
            "selected_sha16": sha16(sj),
            "coverage": round(float(score.notna().sum().sum()) / score.size, 4),
        }
        print(f"[b0] fold{k} val=[{v0s}..{v1s}] n_expr={n_ok} "
              f"cov={manifest['folds'][str(k)]['coverage']}", flush=True)

    n_filled = int(master.notna().sum().sum())
    assert n_filled > 0 and int(covered.sum()) == 872, f"covered={int(covered.sum())} != 872"
    manifest["n_val_days_covered"] = int(covered.sum())
    manifest["n_scored_cells"] = n_filled
    manifest["created_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest["elapsed_s"] = round(time.time() - t0, 1)

    out = OUT_DIR / "b0_formula_oof.parquet"
    master.to_parquet(out)
    manifest["b0_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    (OUT_DIR / "b0_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[b0] DONE cells={n_filled} -> {out} ({manifest['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
