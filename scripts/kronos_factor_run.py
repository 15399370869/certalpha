"""Kronos AI 先验因子全链体检 (R19) — 抽取 → 前视检测 → 预筛 → 报告.

把 Kronos 生成式预测接成 4 个候选因子(kronos_ret/disp/vol/voldelta),
走 certalpha 既有闸门(截断重算前视检测 + 重标定预筛), 产出因子证书。
**不绕闸门**: 本脚本不写 pool, 通过与否全由闸门数字决定。

用法:
    # 离线演示(MockKronosBackend, 确定性伪预测器 —— 结果仅证明管线连通,
    # 无 alpha 含义):
    python scripts/kronos_factor_run.py
    # 真实模型(需 torch + CERTALPHA_KRONOS_SRC 指向 Kronos 仓库根):
    CERTALPHA_KRONOS_SRC=/path/to/Kronos python scripts/kronos_factor_run.py --real

成本边界(诚实标注):
    --max-stocks 默认 30(面板前 30 只) —— Kronos 推理为逐锚点×逐股自回归,
    全池扫描是批量任务, 请自行调大并在更大算力下运行。
产出 (certalpha_runs/kronos_mock|kronos_real/):
    kronos_meta.json / kronos_prescreen.json / report.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from certalpha._paths import CACHE_DIR, RUNS_DIR
from certalpha.kronos_bridge import (FACTOR_KEYS, MockKronosBackend,
                                     RealKronosBackend, extract_kronos_factors,
                                     make_kronos_factor_fn)
from certalpha.lookahead import detect_lookahead
from certalpha.panel_loader import build_fwd_returns, build_panel
from certalpha.prescreen import (PrescreenThresholds, daily_rank_ic, prescreen)

HORIZON = 5
# 预筛阈值与 D3 Round2 重标定一致(0.01/0.05): 预筛只是垃圾过滤器
THRESHOLDS = PrescreenThresholds(min_abs_rankic=0.01, min_icir=0.05,
                                 min_coverage=0.80, max_turnover=3.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="用真实 Kronos 模型(需 torch+SRC)")
    ap.add_argument("--anchor-every", type=int, default=1,
                    help="锚点步长(1=每交易日刷新, 保证预筛覆盖率口径)")
    ap.add_argument("--lookback", type=int, default=250)
    ap.add_argument("--pred-len", type=int, default=5)
    ap.add_argument("--sample-count", type=int, default=8)
    ap.add_argument("--max-stocks", type=int, default=30)
    ap.add_argument("--lookahead-days", type=int, default=500,
                    help="前视检测所用降采样面板的日数(控制截断重算成本)")
    args = ap.parse_args()

    t0 = time.time()
    backend = RealKronosBackend() if args.real else MockKronosBackend()
    print(f"[kronos] backend = {backend.model_id}")

    bundle = build_panel(CACHE_DIR)
    panel = bundle.panel
    codes = list(panel["close"].columns[:args.max_stocks])
    col_mask = panel.columns.get_level_values(1).isin(codes)
    panel = panel.loc[:, col_mask]
    close = panel["close"]
    fwd = build_fwd_returns(close, horizon=HORIZON,
                            open_=panel["open"], timing="next_open")
    print(f"[kronos] 面板 {close.shape}(前{args.max_stocks}只成本边界), "
          f"载入 {time.time()-t0:.1f}s")

    cfg = dict(anchor_every=args.anchor_every, lookback=args.lookback,
               pred_len=args.pred_len, sample_count=args.sample_count,
               calendar=panel.index)   # 交易日历先验已知 → 截断重算锚点不变
    factors, meta = extract_kronos_factors(panel, backend, **cfg)
    print(f"[kronos] 抽取完成: {meta['n_predict_calls']} 次预测, "
          f"{meta['n_skipped_cells']} 个跳过格, {time.time()-t0:.1f}s")

    # ---- 前视检测(截断重算): 降采样面板控制成本, 检测逻辑与正式链一致 ----
    la_panel = panel.iloc[-args.lookahead_days:]
    n_la = len(la_panel)
    probes = [n_la // 2, n_la - 3, n_la - 2, n_la - 1]
    la_reports = {}
    for key in FACTOR_KEYS:
        fn = make_kronos_factor_fn(backend, key=key, **cfg)
        f_full = fn(la_panel)
        la_reports[key] = detect_lookahead(
            fn, la_panel, probe_dates=probes, f_full_precomputed=f_full)
        print(f"[kronos] lookahead[{key}]: lookahead={la_reports[key]['lookahead']} "
              f"worst={la_reports[key]['worst_diff']:.2e} "
              f"tol={la_reports[key]['tol']:.2e} probes={la_reports[key]['checked_points']}")

    # ---- 预筛(重标定阈值 0.01/0.05, 与 D3 Round2 同口径) ----
    pres: dict[str, dict] = {}
    for key in FACTOR_KEYS:
        pr = prescreen(lambda p, k=key: factors[k], panel, fwd,
                       thresholds=THRESHOLDS)
        ics = daily_rank_ic(factors[key], fwd)
        pres[key] = {
            "passed": pr.passed, "mean_rankic": pr.mean_rankic, "icir": pr.icir,
            "coverage": pr.coverage, "turnover": pr.turnover,
            "cs_autocorr": pr.cs_autocorr,
            "monthly_ic_pos_share": pr.monthly_ic_pos_share,
            "n_months": pr.n_months,
            "failures": pr.failures,
            "n_ic_days": int(len(ics)),
        }
        print(f"[kronos] prescreen[{key}]: passed={pr.passed} "
              f"rankic={pr.mean_rankic} icir={pr.icir} cov={pr.coverage}")

    out_dir = os.path.join(RUNS_DIR, "kronos_real" if args.real else "kronos_mock")
    os.makedirs(out_dir, exist_ok=True)
    meta_out = {**meta, "backend_is_mock": not args.real,
                "max_stocks": args.max_stocks, "n_stocks": len(codes),
                "codes": codes, "lookahead_reports": la_reports,
                "prescreen_thresholds": vars(THRESHOLDS)}
    with open(os.path.join(out_dir, "kronos_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_out, f, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(out_dir, "kronos_prescreen.json"), "w", encoding="utf-8") as f:
        json.dump(pres, f, ensure_ascii=False, indent=1)

    # ---- 图文报告(只组装不编造: 全部数字取自上方闸门输出) ----
    lines = [f"# Kronos AI 先验因子体检 — {meta['backend_model_id']}", ""]
    if not args.real:
        lines += ["> **诚实警示**: 本次为 MockKronosBackend 离线演示(确定性伪预测器,"
                  " 非真实模型), 结果仅证明桥接/闸门管线连通, **无 alpha 含义**。", ""]
    lines += [f"- 面板: {close.shape[0]} 日 × {len(codes)} 股(成本边界 max-stocks)",
              f"- 锚点/参数: every={args.anchor_every}, lookback={args.lookback}, "
              f"pred_len={args.pred_len}, sample_count={args.sample_count}",
              f"- 预测调用 {meta['n_predict_calls']} 次, 跳过格 "
              f"{meta['n_skipped_cells']}(历史不足/停牌, 诚实 NaN)",
              f"- 预筛阈值: |RankIC|>=0.01, ICIR>=0.05, coverage>=80%, "
              f"换手<=3.0(与 D3 Round2 重标定口径一致)", "",
              "| 因子 | 前视检测 | RankIC | ICIR | 覆盖率 | 换手 | 截面自相关 | 月度IC正号占比 | 结论 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for key in FACTOR_KEYS:
        p, la = pres[key], la_reports[key]
        lines.append(
            f"| {key} | {'通过' if not la['lookahead'] else '未通过'}"
            f"({la['checked_points']}探针) | {p['mean_rankic']} | {p['icir']} | "
            f"{p['coverage']} | {p['turnover']} | {p['cs_autocorr']} | "
            f"{p['monthly_ic_pos_share']}({p['n_months']}月) | "
            f"{'过预筛(仍须全检)' if p['passed'] else '淘汰: ' + '; '.join(p['failures'])[:60]} |")
    lines += ["", "> 幸存因子仍须走 DSR/PBO/密封 holdout 全检; 未幸存即淘汰入档。"]
    report = "\n".join(lines)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(f"[kronos] 产出 → {out_dir} (总耗时 {time.time()-t0:.1f}s)")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
