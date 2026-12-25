# -*- coding: utf-8 -*-
"""pku_dl_eval — DL01-04 RankIC/相关性预筛 + 必做测试6 (动量/波动对照).

预注册闸门 (本脚本首跑前固定 = PREREG_GATES, 结果不可回改阈值):
  G1  mean RankIC(DL_i, y5) > 0.01
  G2  |mean corr_spearman(DL_i, ret_20)| < 0.7      (与 20 日动量非冗余)
  G3  coverage >= 0.8                               (锚点日有效因子占比)
  过闸 -> eval_report.json 的 dl_selected (B2 腿); 不过 -> 留证排除, 不删数据.

口径:
  y5 = close(t+5)/close(t)-1, dev 物理截断 — 直接 import pku_ml.build_y5 同源;
  截面 = 静态池 200 票, 锚点日, label_valid 掩码, 有效数 <30 跳过 (tm 惯例);
  ret_20 = close/close.shift(20)-1;  rv_20 = close.pct_change().rolling(20).std();
  必做测试6 = 对照表 (corr vs 动量 / corr vs 波动) — 落 eval_report.json.

用法:
  .venv/Scripts/python.exe scripts/pku_dl_eval.py --run-dir certalpha_runs/pku_dl/kronos_run_v1
  .venv/Scripts/python.exe scripts/pku_dl_eval.py --run-dir certalpha_runs/pku_dl/kronos_trial --out kronos_eval_trial  # 工程试跑
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np
import pandas as pd

from certalpha import pku_data as tm
import pku_ml as pm

FACTORS = ["DL01", "DL02", "DL03", "DL04"]
PREREG_GATES = {
    "G1_rankic_mean_gt": 0.01,
    "G2_abs_corr_mom_lt": 0.7,
    "G3_coverage_ge": 0.8,
    "min_stocks_per_date": 30,
}
MIN_N = PREREG_GATES["min_stocks_per_date"]


def load_factor_panels(run_dir: Path) -> dict:
    """优先读装配宽面板; 缺失则从 factors/anchor_*.parquet 现场拼."""
    panels = {}
    for c in FACTORS:
        p = run_dir / f"factor_panel_{c}.parquet"
        if p.is_file():
            panels[c] = pd.read_parquet(p)
    if panels:
        missing = sorted(set(FACTORS) - set(panels))
        if missing:
            raise ValueError(f"DL 宽面板不完整，缺少: {missing}")
        return panels
    rows = {}
    for f in sorted((run_dir / "factors").glob("anchor_*.parquet")):
        d = pd.read_parquet(f)
        dt = pd.Timestamp(f.stem[len("anchor_"):])
        for c in FACTORS:
            rows.setdefault(c, {})[dt] = d[c]
    panels = {c: pd.DataFrame(v).T.sort_index() for c, v in rows.items()}
    if panels and set(panels) != set(FACTORS):
        raise ValueError(f"DL 锚点因子不完整: {sorted(set(FACTORS) - set(panels))}")
    return panels


def cs_spearman(a: pd.Series, b: pd.Series) -> float:
    a, b = a.align(b, join="inner")
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < MIN_N:
        return np.nan
    ra, rb = a[m].rank(), b[m].rank()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra.to_numpy(), rb.to_numpy())[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="certalpha_runs/pku_dl/kronos_run_v1")
    ap.add_argument("--out", default="kronos_eval_v1")
    args = ap.parse_args()
    run_dir = REPO / args.run_dir
    out_dir = REPO / "certalpha_runs" / "pku_dl" / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    panels = load_factor_panels(run_dir)
    assert panels, f"[dl_eval] 无因子面板: {run_dir}"

    # 市场面板统一经 pku_data 数据适配器读取，禁止业务脚本直开 parquet。
    close_full = tm.load_panel("train", "close")
    close, y5, lim = pm.build_y5(close_full)
    masks = tm.build_training_mask(close, y5, flag_limit_up=lim,
                                   universe_member=tm.load_panel("train", "universe_member").reindex_like(close),
                                   is_tradable=tm.load_panel("train", "is_tradable").reindex_like(close))
    valid = masks["eval_valid"]

    ret20 = close / close.shift(20) - 1.0
    rv20 = close.pct_change(fill_method=None).rolling(20).std()

    dates = panels[FACTORS[0]].index
    dates = dates[dates.isin(y5.index)]
    print(f"[dl_eval] anchors={len(dates)} factors={list(panels)} "
          f"y5={y5.index[0].date()}..{y5.index[-1].date()}", flush=True)

    report = {"prereg_gates": PREREG_GATES, "run_dir": args.run_dir,
              "n_anchor_dates": int(len(dates)), "factors": {}}
    table_rows = []
    for c in FACTORS:
        F = panels[c].reindex(index=dates, columns=y5.columns)
        ics, cmoms, cvols, cov_flags = [], [], [], []
        for d in dates:
            f, y = F.loc[d], y5.loc[d]
            v = valid.loc[d] if d in valid.index else None
            if v is not None:
                f = f[v]
            cov_flags.append(bool(f.notna().any()))
            ics.append(cs_spearman(f, y))
            cmoms.append(cs_spearman(f, ret20.loc[d]))
            cvols.append(cs_spearman(f, rv20.loc[d]))
        ics = pd.Series(ics, index=dates, dtype=float)
        cov = float(np.mean(cov_flags))
        n_ok = int(ics.notna().sum())
        ric_mean = float(ics.mean()) if n_ok else float("nan")
        ric_std = float(ics.std(ddof=1)) if n_ok > 1 else float("nan")
        icir = ric_mean / ric_std if ric_std and ric_std > 0 else float("nan")
        corr_mom = float(np.nanmean(cmoms)) if n_ok else float("nan")
        corr_vol = float(np.nanmean(cvols)) if n_ok else float("nan")
        g1 = bool(np.isfinite(ric_mean) and ric_mean > PREREG_GATES["G1_rankic_mean_gt"])
        g2 = bool(np.isfinite(corr_mom) and abs(corr_mom) < PREREG_GATES["G2_abs_corr_mom_lt"])
        g3 = bool(cov >= PREREG_GATES["G3_coverage_ge"])
        rec = {"rankic_mean": round(ric_mean, 5), "rankic_icir": round(icir, 4),
               "pos_share": round(float((ics > 0).mean()), 4) if n_ok else None,
               "n_dates_valid": n_ok, "coverage": round(cov, 4),
               "corr_mom_ret20_mean": round(corr_mom, 4),
               "corr_vol_rv20_mean": round(corr_vol, 4),
               "G1": g1, "G2": g2, "G3": g3, "pass": bool(g1 and g2 and g3)}
        report["factors"][c] = rec
        table_rows.append({"factor": c, **rec})
        print(f"[dl_eval] {c} {rec}", flush=True)

    report["dl_selected"] = [c for c in FACTORS if report["factors"][c]["pass"]]
    report["excluded"] = [c for c in FACTORS if not report["factors"][c]["pass"]]
    report["must_test_6"] = "corr vs ret_20 (momentum) / rv_20 (volatility) 见各因子 corr_* 字段"
    report["wall_s"] = round(time.time() - t0, 1)
    report["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out_dir / "eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(table_rows).to_csv(out_dir / "eval_table.csv", index=False)
    print(f"[dl_eval] selected={report['dl_selected']} excluded={report['excluded']}", flush=True)
    print(f"[dl_eval] DONE -> {out_dir} ({report['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
