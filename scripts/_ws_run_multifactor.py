#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
多因子合成回测 CLI 运行器。

用法:
    python scripts/_ws_run_multifactor.py \\
        --factors-json '[{"factor_id":"f1","expression":"...","direction":1,"weight":1}]' \\
        --rebalance-csv certalpha_runs/multifactor/rebalance_dates.csv \\
        --workdir certalpha_runs/multifactor \\
        --top-n 30 \\
        --oos-start 2025-01-01

输出: ##WS_RESULT## + JSON
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd


def _add_project_root():
    """将项目根目录加入 sys.path (脚本可能从 scripts/ 或项目根调用)。"""
    script_dir = Path(__file__).resolve().parent
    candidate = script_dir.parent  # 项目根
    if (candidate / "certalpha").is_dir():
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        os.chdir(str(candidate))
        return candidate
    # 也可能已位于项目根
    cwd = Path.cwd()
    if (cwd / "certalpha").is_dir() and str(cwd) not in sys.path:
        sys.path.insert(0, str(cwd))
    return cwd


ROOT = _add_project_root()


def _validate_json_arg(raw: str, label: str):
    """解析并校验 JSON 参数。"""
    try:
        val = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--{label} JSON 解析失败: {exc}") from exc
    return val


def main():
    ap = argparse.ArgumentParser(description="多因子合成回测")
    ap.add_argument("--factors-json", required=True,
                    help="因子列表 JSON: [{\"factor_id\":..., \"expression\":...}]")
    ap.add_argument("--weights-json", default="",
                    help="可选权重覆盖 JSON: {\"factor_id\": weight, ...} 留空=等权")
    ap.add_argument("--rebalance-csv", required=True,
                    help="调仓日期 CSV 路径 (含 date 或 rebalance_date 列)")
    ap.add_argument("--workdir", default="certalpha_runs/multifactor",
                    help="工作目录 (含缓存)")
    ap.add_argument("--top-n", type=int, default=30,
                    help="每期选股数")
    ap.add_argument("--label-horizon", type=int, default=5,
                    help="持有期(交易日)")
    ap.add_argument("--universe", default="zz1000",
                    choices=["zz1000", "hs300", "a500", "all"],
                    help="PIT 成分桶")
    ap.add_argument("--oos-start", default="",
                    help="OOS 回放起点 YYYY-MM-DD (留空=不执行 OOS)")
    ap.add_argument("--warmup-dates", type=int, default=5,
                    help="因子预热跳过期数")
    ap.add_argument("--cost-model", action="store_true", default=True,
                    help="启用成本模型 (默认 True)")
    ap.add_argument("--no-cost-model", action="store_false", dest="cost_model",
                    help="禁用成本模型")
    ap.add_argument("--holdout-start", default="2023-09-01",
                    help="Holdout 分裂起点 (默认 2023-09-01)")
    ap.add_argument("--cache-root", default="",
                    help="缓存根目录 (缺省=workdir/cache)")
    ap.add_argument("--min-eval-dates", type=int, default=20,
                    help="最小评价期数")
    args = ap.parse_args()

    t0 = time.perf_counter()
    result = {
        "status": "ok",
        "mode": "multifactor_synth",
        "evaluated": False,
        "metrics": {},
        "records": [],
        "summary": {},
    }

    try:
        # --- 解析因子 ---
        factors = _validate_json_arg(args.factors_json, "factors-json")
        if not isinstance(factors, list):
            raise ValueError("factors-json 必须是数组")

        weights_override = {}
        if args.weights_json:
            weights_override = _validate_json_arg(args.weights_json, "weights-json")

        # --- 应用权重覆盖 ---
        for f in factors:
            fid = f["factor_id"]
            if fid in weights_override:
                f["weight"] = float(weights_override[fid])

        result["n_factors"] = len(factors)
        result["factor_ids"] = [f["factor_id"] for f in factors]

        # --- 验证 rebalance CSV ---
        rebalance_csv = Path(args.rebalance_csv)
        if not rebalance_csv.is_file():
            # 相对于 workdir 尝试
            rebalance_csv = Path(args.workdir) / args.rebalance_csv
        if not rebalance_csv.is_file():
            # 尝试绝对路径
            rebalance_csv = Path(args.rebalance_csv).resolve()
            if not rebalance_csv.is_file():
                raise FileNotFoundError(f"rebalance CSV 不存在: {args.rebalance_csv}")

        rb_df = pd.read_csv(rebalance_csv)
        col = [c for c in rb_df.columns
               if c.lower().strip() in ("date", "rebalance_date")][0]
        rebalance_dates = [str(d).strip() for d in rb_df[col]]

        result["n_rebalance_dates"] = len(rebalance_dates)
        result["rebalance_csv"] = str(rebalance_csv)
        result["rebalance_dates"] = [rebalance_dates[0], rebalance_dates[-1]]

        # --- 构造 workdir ---
        workdir = Path(args.workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        result["workdir"] = str(workdir)

        cache_root = args.cache_root or str(workdir / "cache")
        result["cache_root"] = str(cache_root)

        # --- 导入核心引擎 ---
        from certalpha.multifactor_synth import (
            FactorValueCache,
            MultifactorSpec,
            build_cost,
            build_forward_returns,
            compute_factor_on_panel,
            per_rebalance_pit_loader,
            synth_backtest,
            oos_replay,
            _zscore_normalize,
            _eligible_mask,
            _filter_stocks,
            _period_return,
            _summarize_periods,
        )

        # --- 构造 MultifactorSpec ---
        spec = MultifactorSpec(
            factors=factors,
            universe=args.universe,
            label_horizon=args.label_horizon,
            top_n=args.top_n,
            cost_model=args.cost_model,
            holdout_start=args.holdout_start,
            warmup_dates=args.warmup_dates,
            min_eval_dates=args.min_eval_dates,
        )

        # --- 缓存管理器 ---
        cache = FactorValueCache(cache_root)
        result["cache_root"] = str(cache.root)

        # --- 执行主回测 ---
        backtest_result = synth_backtest(
            spec=spec,
            rebalance_dates=rebalance_dates,
            pit_loader_func=per_rebalance_pit_loader,
            cache=cache,
        )

        result["summary"] = backtest_result
        result["records"] = backtest_result.get("records", [])

        # ── 合约守卫状态传播 ──
        bt_status = str(backtest_result.get("status", ""))
        if bt_status == "BLOCKED":
            result["status"] = "BLOCKED"
            result["evaluated"] = False
            result["execution_state"] = "static_check_failed"
            result["error_class"] = "CONTRACT_GUARD_BLOCKED"
        else:
            result["evaluated"] = True

        # --- Forward OOS (仅主回测非阻断时运行, 否则标记不执行) ---
        if args.oos_start:
            if bt_status == "BLOCKED":
                # OOS 明确不运行
                result["oos"] = {"status": "BLOCKED",
                                 "oos_start": args.oos_start,
                                 "error": "OOS not run: main backtest was BLOCKED by contract guard"}
                result["oos_start"] = args.oos_start
            else:
                oos_result = oos_replay(
                    spec=spec,
                    rebalance_dates=rebalance_dates,
                    oos_start=args.oos_start,
                    pit_loader_func=per_rebalance_pit_loader,
                    cache=cache,
                )
                result["oos"] = oos_result
                result["oos_start"] = args.oos_start

        # --- 摘要指标 (BLOCKED 时全部 NaN, 不泄露) ---
        summary = backtest_result
        result["metrics"] = {
            "n_periods": summary.get("n_evaluated", 0) if bt_status != "BLOCKED" else 0,
            "total_return": summary.get("total_net_return"),
            "ann_return": summary.get("ann_return"),
            "sharpe": summary.get("sharpe"),
            "max_drawdown": summary.get("max_drawdown"),
            "win_rate": summary.get("win_rate"),
        }
        if "holdout" in summary and summary.get("holdout") and bt_status != "BLOCKED":
            result["metrics"]["holdout_return"] = summary["holdout"].get("total_net_return")
            result["metrics"]["holdout_sharpe"] = summary["holdout"].get("sharpe")

    except Exception as exc:
        import traceback
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {str(exc)}"
        result["traceback"] = traceback.format_exc()
        result["evaluated"] = False

    # ── 退出码: BLOCKED → exit 3, 错误 → exit 1 ──
    exit_code = 0
    if result.get("status") == "error":
        exit_code = 1
    elif result.get("status") == "BLOCKED":
        exit_code = 3

    result["elapsed_s"] = round(time.perf_counter() - t0, 2)
    print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False, default=str))
    sys.exit(exit_code) if exit_code else None


if __name__ == "__main__":
    main()