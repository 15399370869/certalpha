"""Freeze then run a small real-market-data independent calculation cross-check.

Run --prepare-only first, inspect plan.json, then use --run. No network, model
training, global trial ledger, seal registry, or holdout reads are performed.

v2 (2026-10-16, 方案A: 补齐网页预筛卡全部指标的独立复算):
  * 案例 3→5: 追加两个边界案例(暖机重缺失→覆盖率拒绝; 有效截面日<20→早退分支)。
  * 信息指标逐字段对账: cs_autocorr / monthly_ic_pos_share(+n_months) /
    monotonicity_pvalue / signal_halflife_days / autocorr_lags(逐lag)。
  * 换手对账: turnover_detail 全字段(中位数/P95/零换手日/调仓日平均) +
    逐日换手序列逐日比对(atol 1e-12)。
  * 拒绝原因逐字对账: 独立推导 failures 与生产 failures 列表逐项相等。
  * 前视检测报告对账: 生产 detect_lookahead vs 独立截断重算探针,
    字段(lookahead/checked/requested/worst_diff)+违规日清单一致;
    另跑 shift(-3) 泄漏负对照 —— 生产与独立双侧都必须报警, 否则链失效。
  * 早退分支: 生产未计算的指标标记 skipped 而非制造假差异。
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from certalpha.independent_replay import (compare_panels, evaluate_expression,
    independent_metrics, next_open_labels, raw_to_panels, sha256_file, verify_files,
    independent_cs_autocorr, independent_cs_autocorr_curve,
    independent_monthly_ic_pos_share, independent_monotonicity_pvalue,
    independent_prescreen_reasons, independent_turnover_profile,
    independent_lookahead_probe)

RAW_COLUMNS = ["Stkcd", "Trddt", "Opnprc", "Clsprc", "Adjprcwd", "Dnshrtrd"]
CASES = [
    {"id": "fixed_reversal_5", "expression": "-ts_delta(close, 5) / delay(close, 5)",
     "purpose": "Fixed short-horizon reversal formula; no profitability claim.",
     "boundary": None},
    {"id": "fixed_volume_ratio", "expression": "ts_mean(volume, 5) / ts_mean(volume, 20)",
     "purpose": "Fixed relative trading-volume formula; no profitability claim.",
     "boundary": None},
    {"id": "fixed_intraday", "expression": "close / open - 1",
     "purpose": "Fixed intraday move formula; no profitability claim.",
     "boundary": None},
    {"id": "boundary_heavy_missing", "expression": "delay(close, 90) / close - 1",
     "purpose": "Boundary case: 90-day warm-up leaves ~75% of evaluation cells "
                "missing; exercises the low-coverage rejection path with >=20 "
                "valid IC days, plus non-strict group ordering. No claim.",
     "boundary": "missing_values_low_coverage"},
    {"id": "boundary_few_days", "expression": "delay(close, 100) / close - 1",
     "purpose": "Boundary case: fewer than 20 valid cross-section days; exercises "
                "the insufficient-evaluation-days early-exit branch where the "
                "production card computes no turnover/info metrics. No claim.",
     "boundary": "insufficient_evaluation_days"},
]


def dump(path: Path, value) -> None:
    def clean(item):
        if isinstance(item, dict):
            return {str(k): clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(v) for v in item]
        if isinstance(item, (float, np.floating)) and not np.isfinite(item):
            return None
        if isinstance(item, np.generic):
            return item.item()
        return item
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def same_worst(a, b, atol: float = 1e-9) -> bool:
    """worst_diff 对账: 双侧同为 inf(符号一致)或差 <= atol。"""
    a, b = float(a), float(b)
    if np.isinf(a) or np.isinf(b):
        return bool(np.isinf(a) and np.isinf(b) and np.sign(a) == np.sign(b))
    return abs(a - b) <= atol


def prepare(out: Path, source_root: Path) -> None:
    if (out / "plan.json").exists():
        raise ValueError("Frozen plan already exists; use a new output directory")
    from certalpha.holdout import MINING_END
    source_files = [source_root / f"2021_p{i:03d}.parquet" for i in (0, 1)]
    entries = [{"path": p.name, "bytes": p.stat().st_size,
                "sha256": sha256_file(p)} for p in source_files]
    code_paths = [REPO / "certalpha" / name for name in (
        "independent_replay.py", "orchestrator.py", "prescreen.py", "pipeline.py", "panel_loader.py",
        "holdout.py", "spec.py", "factor_contract.py", "lookahead.py")]
    code_paths.append(Path(__file__).resolve())
    code = [{"path": p.relative_to(REPO).as_posix(), "sha256": sha256_file(p)} for p in code_paths]
    out.mkdir(parents=True, exist_ok=True)
    plan = {
        "schema": "certalpha.scoped_independent_replay.v2", "status": "frozen_before_metrics",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Validate calculation agreement on fixed real-data examples, not Alpha effectiveness",
        "source_files": entries, "code_files": code,
        "data_csmarow": {"start": "2021-01-01", "end_inclusive": "2021-06-30"},
        "mining_end": str(MINING_END), "forbidden_on_or_after": "2023-09-01",
        "universe_rule": "First 100 lexicographically sorted security codes in the fixed raw window; not a PIT index universe",
        "security_count": 100, "evaluate_start": "2021-02-01", "label_horizon": 5,
        "label": "adjusted_close[t+5] / adjusted_open[t+1] - 1; final 5 signal dates removed before evaluation",
        "adjustment": "adjusted_close=Adjprcwd; adjusted_open=Opnprc*(Adjprcwd/Clsprc); nonpositive/nonfinite price or volume rows excluded; no fill",
        "cases": CASES, "top_n": 30, "groups": 5,
        "thresholds": {"min_abs_rankic": 0.02, "min_icir": 0.3, "min_coverage": 0.8, "max_turnover": 3.0},
        "comparison": {"panel_atol": 1e-10, "panel_rtol": 1e-10, "rounded_metrics_atol": 1e-9,
                       "daily_ic_atol": 1e-10, "daily_turnover_atol": 1e-12,
                       "turnover_detail_atol": 1e-12, "info_metrics_atol": 1e-9,
                       "reasons": "exact list-of-strings equality (raw readouts formatted by the frozen templates)",
                       "lookahead": "flag/checked/requested exact; violation date lists exact; worst_diff atol 1e-9"},
        "card_metrics_reconciled": [
            "mean_rankic", "icir", "coverage", "turnover", "annual_turnover",
            "monotonicity", "strict_monotonic", "group_means", "top_bottom_spread",
            "cs_autocorr", "monthly_ic_pos_share", "n_months", "monotonicity_pvalue",
            "signal_halflife_days", "autocorr_lags",
            "turnover_detail.mean_daily_turnover", "turnover_detail.mean_turnover_days",
            "turnover_detail.median", "turnover_detail.p95", "turnover_detail.n_valid_days",
            "turnover_detail.n_zero_days", "turnover_detail.n_rebalance_days",
            "turnover_detail.first_day_excluded", "daily_turnover_series",
            "failures", "passed", "lookahead_report"],
        "lookahead_probe": {
            "schedule": "uniform 9 inner probes over 10%..90% of factor output index + last 3 positions (12 total)",
            "tolerance": "eps_tol = max(1e-12, 64*eps64*max(|a|,|b|,1)) computed per probe row",
            "violation_classes": ["NaN position mismatch", "inf vs finite", "inf sign flip", "finite diff > tol"]},
        "negative_control": {
            "id": "leak_shift_minus3",
            "definition": "factor = close.shift(-3) - close on the close panel (future dependence injected)",
            "expected": "production detect_lookahead AND independent probe both report lookahead=true "
                        "with identical violation date lists; failure => detection chain broken, run invalid"},
        "turnover_convention": "Production implementation includes first evaluation day as zero; also report excluding-first-day sensitivity",
        "spread_convention": "Lowest factor quantile minus highest factor quantile; not a tradable portfolio return",
        "limitations": ["Vendor dataset provenance is not independently certified", "No PIT universe or survivorship claim",
            "No full confirmation, DSR/PBO, holdout, execution masks, costs, portfolio PnL, D2/D3 retraining",
            "Five fixed formulas: three primary + two boundary cases; independent AST is a small documented subset",
            "Early-exit case (valid days < 20): production computes no turnover/info metrics by contract; "
            "those fields are marked skipped, not compared",
            "Fresh evidence from current frozen files, not a retrospective attestation of historical runs"],
    }
    dump(out / "plan.json", plan)
    (out / "plan.sha256").write_text(sha256_file(out / "plan.json") + "\n", encoding="ascii")
    print(json.dumps({"prepared": str(out / "plan.json"), "plan_sha256": sha256_file(out / "plan.json")}, ensure_ascii=False))


def production_panels(raw: pd.DataFrame, symbols: list[str]) -> dict:
    # Separate vectorized path; the independent module uses explicit row placement.
    data = raw.copy()
    data["Trddt"] = pd.to_datetime(data["Trddt"])
    if data.duplicated(["Trddt", "Stkcd"]).any():
        raise ValueError("Duplicate raw records")
    cols = ["Opnprc", "Clsprc", "Adjprcwd", "Dnshrtrd"]
    ok = np.isfinite(data[cols]).all(axis=1) & (data[cols] > 0).all(axis=1)
    data["open"] = (data["Opnprc"] * (data["Adjprcwd"] / data["Clsprc"])).where(ok)
    data["close"] = data["Adjprcwd"].where(ok)
    data["volume"] = data["Dnshrtrd"].where(ok)
    dates = pd.DatetimeIndex(sorted(data["Trddt"].unique()), name="date")
    return {key: data.pivot(index="Trddt", columns="Stkcd", values=key).reindex(index=dates, columns=symbols)
            for key in ("open", "close", "volume")}


def run(out: Path, source_root: Path) -> None:
    started = time.perf_counter()
    plan_path = out / "plan.json"
    expected = (out / "plan.sha256").read_text(encoding="ascii").strip()
    if sha256_file(plan_path) != expected:
        raise ValueError("Frozen plan content changed")
    if (out / "summary.json").exists():
        raise ValueError("Evidence already exists; never overwrite a completed run")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    # A locator may move between machines; expected bytes/hashes stay frozen.
    def locate(entries, root):
        found = []
        for entry in entries:
            relative = Path(entry["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe frozen manifest path")
            found.append({**entry, "path": str(root / relative)})
        return found
    sources = locate(plan["source_files"], source_root)
    code = locate(plan["code_files"], REPO)
    verify_files(sources)
    verify_files(code)
    start, end = plan["data_csmarow"]["start"], plan["data_csmarow"]["end_inclusive"]
    if pd.Timestamp(end) > pd.Timestamp(plan["mining_end"]) or pd.Timestamp(end) >= pd.Timestamp(plan["forbidden_on_or_after"]):
        raise ValueError("Plan crosses the mining boundary")
    # Files are year-2021 partitions. The read predicate further restricts Jan-Jun.
    raw = pd.concat([pd.read_parquet(entry["path"], columns=RAW_COLUMNS,
        filters=[("Trddt", ">=", start), ("Trddt", "<=", end)]) for entry in sources], ignore_index=True)
    if raw.empty or (pd.to_datetime(raw["Trddt"]) >= pd.Timestamp(plan["forbidden_on_or_after"])).any():
        raise ValueError("Empty or sealed source data")
    symbols = sorted(raw["Stkcd"].unique())[:plan["security_count"]]
    if len(symbols) != plan["security_count"]:
        raise ValueError("Insufficient securities for frozen plan")
    raw = raw[raw["Stkcd"].isin(symbols)].sort_values(["Trddt", "Stkcd"]).reset_index(drop=True)
    raw.to_parquet(out / "raw_market_snapshot.parquet", index=False)
    independent = raw_to_panels(raw, symbols, before=plan["forbidden_on_or_after"])
    reference = production_panels(raw, symbols)
    horizon = plan["label_horizon"]
    from certalpha.orchestrator import compile_expression
    from certalpha.panel_loader import build_fwd_returns
    from certalpha.prescreen import (prescreen, PrescreenThresholds, daily_rank_ic,
                                     turnover_daily_series)
    from certalpha.lookahead import detect_lookahead
    from certalpha.spec import FactorSpec
    p_labels = build_fwd_returns(reference["close"], horizon=horizon, open_=reference["open"], timing="next_open")
    i_labels = next_open_labels(independent, horizon=horizon)
    dates = reference["close"].index[:-horizon]
    dates = dates[dates >= pd.Timestamp(plan["evaluate_start"])]
    if len(dates) < 20:
        raise ValueError("Insufficient safely purged evaluation dates")
    panels_match = {key: compare_panels(reference[key], independent[key]) for key in reference}
    labels_match = compare_panels(p_labels, i_labels)
    p_labels.to_parquet(out / "production_labels.parquet")
    i_labels.to_parquet(out / "independent_labels.parquet")
    p_panel = pd.concat(reference, axis=1)
    thresholds = PrescreenThresholds(**plan["thresholds"], turnover_n_top=plan["top_n"])
    records = []
    for case in plan["cases"]:
        case_dir = out / case["id"]
        case_dir.mkdir(exist_ok=False)
        spec = FactorSpec(factor_id=case["id"], hypothesis=case["purpose"],
                          economic_rationale=case["purpose"], expression=case["expression"])
        p_factor_fn = lambda p, _spec=spec: compile_expression(_spec, p)(p)
        i_factor_fn = lambda pans, _expr=case["expression"]: evaluate_expression(_expr, pans)
        p_factor = p_factor_fn(p_panel).loc[dates]
        i_factor = i_factor_fn(independent).loc[dates]
        p_result = prescreen(lambda _: p_factor, p_panel.loc[dates], p_labels.loc[dates], thresholds=thresholds, info_metrics=True)
        i_result = independent_metrics(i_factor, i_labels.loc[dates], n_top=plan["top_n"])
        early_exit = not p_result.icir_valid

        # ---- 基础指标对账(v1 口径; 早退时生产未计算 → 标记 skipped) ----
        comparisons = {}
        for key in ("mean_rankic", "icir", "coverage", "turnover", "annual_turnover",
                    "monotonicity", "top_bottom_spread"):
            if early_exit and key != "coverage":
                comparisons[key] = {"skipped": "production_early_exit_not_computed"}
                continue
            p_value, i_value = float(getattr(p_result, key)), float(i_result[key])
            comparisons[key] = {"production": p_value, "independent": i_value,
                                "difference": i_value - p_value, "passed": bool(abs(p_value - i_value) <= 1e-9)}

        # ---- 信息指标对账(cs_autocorr/月度IC/置换p/半衰期/衰减曲线) ----
        i_cs = independent_cs_autocorr(i_factor)
        i_curve = independent_cs_autocorr_curve(i_factor)
        i_share, i_n_months = independent_monthly_ic_pos_share(i_result["daily_ic"])
        i_pvalue = independent_monotonicity_pvalue(i_result["group_means"])
        info: dict = {"applicable": not early_exit}
        if early_exit:
            info["note"] = "production early exit: info metrics not computed by contract"
        else:
            pairs = {"cs_autocorr": (p_result.cs_autocorr, round(i_cs, 4)),
                     "monthly_ic_pos_share": (p_result.monthly_ic_pos_share, round(i_share, 4)),
                     "monotonicity_pvalue": (p_result.monotonicity_pvalue, i_pvalue),
                     "signal_halflife_days": (p_result.signal_halflife_days, i_curve["signal_halflife_days"])}
            for key, (p_v, i_v) in pairs.items():
                if p_v is None or i_v is None:
                    diff, ok = None, bool(p_v is None and i_v is None)
                else:
                    diff = float(i_v) - float(p_v)
                    ok = bool(abs(diff) <= 1e-9)
                info[key] = {"production": p_v, "independent": i_v, "difference": diff, "passed": ok}
            info["n_months"] = {"production": p_result.n_months, "independent": i_n_months,
                                "passed": bool(p_result.n_months == i_n_months)}
            p_lags, i_lags = dict(p_result.autocorr_lags or {}), dict(i_curve["autocorr_lags"] or {})
            lags_ok = bool(set(p_lags) == set(i_lags)
                           and all(abs(float(p_lags[k]) - float(i_lags[k])) <= 1e-9 for k in p_lags))
            info["autocorr_lags"] = {"production": p_lags, "independent": i_lags, "passed": lags_ok}

        # ---- 换手对账: 明细全字段 + 逐日序列逐日比对 ----
        i_profile = independent_turnover_profile(i_factor, n_top=plan["top_n"])
        if early_exit:
            turnover_recon = {"applicable": False,
                              "note": "production early exit: turnover not computed by contract",
                              "independent_profile_recorded": {k: v for k, v in i_profile.items() if k != "daily"}}
        else:
            p_detail = p_result.turnover_detail
            series_prod = turnover_daily_series(p_factor, n_top=plan["top_n"]).to_numpy(dtype=float)
            series_ind = np.asarray(i_profile["daily"], dtype=float)
            series_ok = bool(series_prod.shape == series_ind.shape
                             and np.allclose(series_prod, series_ind, atol=1e-12, rtol=0, equal_nan=True))
            float_fields = {}
            for key in ("mean_daily_turnover", "mean_turnover_days", "median", "p95"):
                p_v, i_v = p_detail.get(key), i_profile[key]
                nan_both = (isinstance(p_v, float) and np.isnan(p_v)) and (isinstance(i_v, float) and np.isnan(i_v))
                ok = bool(nan_both or (p_v is not None and abs(float(p_v) - float(i_v)) <= 1e-12))
                float_fields[key] = {"production": p_v, "independent": i_v, "passed": ok}
            int_fields = {}
            for key in ("n_valid_days", "n_zero_days", "n_rebalance_days", "first_day_excluded"):
                p_v, i_v = p_detail.get(key), i_profile[key]
                int_fields[key] = {"production": p_v, "independent": i_v, "passed": bool(p_v == i_v)}
            max_diff = float(np.nanmax(np.abs(series_prod - series_ind))) if len(series_prod) else 0.0
            turnover_recon = {"applicable": True,
                "daily_series": {"n_days": int(len(series_prod)), "production": series_prod.tolist(),
                                 "independent": series_ind.tolist(), "atol": 1e-12,
                                 "max_abs_difference": max_diff, "passed": series_ok},
                "detail_floats": float_fields, "detail_ints": int_fields,
                "passed": bool(series_ok and all(v["passed"] for v in float_fields.values())
                               and all(v["passed"] for v in int_fields.values()))}

        # ---- 拒绝原因逐字对账 + 判定一致性 ----
        i_reasons = independent_prescreen_reasons(
            n_ic_days=i_result["n_ic_days"],
            coverage_raw=float(i_factor.notna().to_numpy().mean()),
            mean_rankic_raw=i_result["raw_mean_rankic"], icir_raw=i_result["raw_icir"],
            turnover_raw=i_profile["mean_daily_turnover"],
            min_abs_rankic=thresholds.min_abs_rankic, min_icir=thresholds.min_icir,
            min_coverage=thresholds.min_coverage, max_turnover=thresholds.max_turnover,
            turnover_n_top=thresholds.turnover_n_top)
        i_pass = len(i_reasons["failures"]) == 0
        reasons_recon = {
            "production": p_result.failures, "independent": i_reasons["failures"],
            "equal": bool(p_result.failures == i_reasons["failures"]),
            "production_passed": p_result.passed, "independent_passed": bool(i_pass),
            "early_exit_agrees": bool(early_exit == i_reasons["early_exit"]),
            "icir_valid_agrees": bool(p_result.icir_valid == i_reasons["icir_valid"])}

        # ---- 前视检测报告对账(截断重算, 生产 detect_lookahead vs 独立探针) ----
        p_look = detect_lookahead(p_factor_fn, p_panel)
        i_look = independent_lookahead_probe(i_factor_fn, independent)
        p_viol_dates = [v["date"] for v in p_look["violations"]]
        i_viol_dates = [v["date"] for v in i_look["violations"]]
        look_recon = {
            "production": {k: p_look[k] for k in ("lookahead", "worst_diff", "tol", "checked_points", "requested_points")},
            "production_violations": p_look["violations"],
            "independent": {k: i_look[k] for k in ("lookahead", "worst_diff", "tol", "checked_points", "requested_points")},
            "independent_violations": i_look["violations"],
            "flag_equal": bool(p_look["lookahead"] == i_look["lookahead"]),
            "checked_equal": bool(p_look["checked_points"] == i_look["checked_points"]),
            "requested_equal": bool(p_look["requested_points"] == i_look["requested_points"]),
            "violation_dates_equal": bool(p_viol_dates == i_viol_dates),
            "worst_diff_equal": same_worst(p_look["worst_diff"], i_look["worst_diff"])}
        look_recon["passed"] = bool(look_recon["flag_equal"] and look_recon["checked_equal"]
                                    and look_recon["requested_equal"]
                                    and look_recon["violation_dates_equal"]
                                    and look_recon["worst_diff_equal"])

        # ---- 判定链其余检查 ----
        p_daily = daily_rank_ic(p_factor, p_labels.loc[dates])
        i_daily = pd.Series(i_result["daily_ic"])
        i_daily.index = pd.to_datetime(i_daily.index)
        daily_check = compare_panels(p_daily.to_frame("ic"), i_daily.to_frame("ic"))
        checks = {
            "factor_panel": compare_panels(p_factor, i_factor), "daily_rankic": daily_check,
            "group_means": None if early_exit else bool(np.allclose(p_result.group_means, i_result["group_means"], atol=1e-9, rtol=0)),
            "strict_monotonic": None if early_exit else p_result.strict_monotonic == i_result["strict_monotonic"],
            "prescreen_decision": bool(p_result.passed == i_pass),
            "early_exit_agreement": bool(early_exit == (i_result["n_ic_days"] < 20)),
        }
        bool_checks = [checks["prescreen_decision"], checks["early_exit_agreement"]]
        if not early_exit:
            bool_checks += [checks["group_means"], checks["strict_monotonic"]]
        info_ok = bool(not info["applicable"]
                       or all(v["passed"] for v in info.values() if isinstance(v, dict) and "passed" in v))
        agreement = bool(
            all(v["passed"] for v in comparisons.values() if "passed" in v)
            and checks["factor_panel"]["passed"] and daily_check["passed"]
            and all(bool_checks)
            and reasons_recon["equal"] and reasons_recon["early_exit_agrees"]
            and reasons_recon["icir_valid_agrees"]
            and (not turnover_recon.get("applicable") or turnover_recon["passed"])
            and info_ok and look_recon["passed"])

        p_factor.to_parquet(case_dir / "production_factor.parquet")
        i_factor.to_parquet(case_dir / "independent_factor.parquet")
        dump(case_dir / "production_prescreen.json", asdict(p_result))
        dump(case_dir / "independent_metrics.json", {**i_result, "turnover_profile": i_profile,
                                                     "info_metrics": {"cs_autocorr": i_cs, **i_curve,
                                                                      "monthly_ic_pos_share": i_share,
                                                                      "n_months": i_n_months,
                                                                      "monotonicity_pvalue": i_pvalue},
                                                     "reasons": i_reasons})
        dump(case_dir / "lookahead_production.json", p_look)
        dump(case_dir / "lookahead_independent.json", i_look)
        record = {**case, "early_exit": early_exit, "calculation_agreement": agreement,
                  "production_prescreen_passed": p_result.passed,
                  "production_rejection_reasons": p_result.failures,
                  "metrics": comparisons, "checks": checks, "info_metrics": info,
                  "turnover_reconciliation": turnover_recon,
                  "reasons_reconciliation": reasons_recon,
                  "lookahead_reconciliation": look_recon}
        dump(case_dir / "comparison.json", record)
        records.append(record)

    # ---- 负对照: 注入 shift(-3) 未来依赖, 生产与独立检测器都必须报警 ----
    p_leak = detect_lookahead(lambda p: p.shift(-3) - p, reference["close"])
    i_leak = independent_lookahead_probe(lambda pans: pans["close"].shift(-3) - pans["close"],
                                         {"close": independent["close"]})
    p_leak_dates = [v["date"] for v in p_leak["violations"]]
    i_leak_dates = [v["date"] for v in i_leak["violations"]]
    leak_control = {
        "purpose": "negative control: injected close.shift(-3)-close future dependence; "
                   "both detectors must flag it with identical violation dates",
        "production": {k: p_leak[k] for k in ("lookahead", "checked_points", "requested_points")},
        "production_violations": p_leak["violations"],
        "independent": {k: i_leak[k] for k in ("lookahead", "checked_points", "requested_points")},
        "independent_violations": i_leak["violations"],
        "violation_dates": {"production": p_leak_dates, "independent": i_leak_dates,
                            "equal": bool(p_leak_dates == i_leak_dates)},
        "both_flagged": bool(p_leak["lookahead"] and i_leak["lookahead"]),
        "checked_equal": bool(p_leak["checked_points"] == i_leak["checked_points"])}
    leak_control["passed"] = bool(leak_control["both_flagged"]
                                  and leak_control["violation_dates"]["equal"]
                                  and leak_control["checked_equal"] and p_leak_dates)

    # Check exact source bytes again; refuse a source mutation during evaluation.
    verify_files(sources)
    verify_files(code)
    passed = bool(all(item["calculation_agreement"] for item in records)
                  and labels_match["passed"] and all(v["passed"] for v in panels_match.values())
                  and leak_control["passed"])
    summary = {"schema": plan["schema"], "plan_sha256": expected, "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPUTATIONAL_AGREEMENT" if passed else "MISMATCH_REQUIRES_INVESTIGATION",
        "calculation_agreement": passed, "not_alpha_validity": True, "no_holdout_access": True,
        "no_global_trial_or_seal_writes": True, "source_rows": len(raw), "security_count": len(symbols), "symbols": symbols,
        "source_date_min": str(pd.Timestamp(raw["Trddt"].min()).date()), "source_date_max": str(pd.Timestamp(raw["Trddt"].max()).date()),
        "evaluation_start": str(dates.min().date()), "evaluation_end": str(dates.max().date()), "evaluation_days": len(dates),
        "label_purge_rows": horizon, "input_panel_comparison": panels_match, "label_comparison": labels_match,
        "raw_snapshot_sha256": sha256_file(out / "raw_market_snapshot.parquet"), "cases": records,
        "card_metrics_reconciled": plan["card_metrics_reconciled"],
        "boundary_cases": [{"id": c["id"], "boundary": c["boundary"], "early_exit": c["early_exit"]}
                           for c in records if c.get("boundary")],
        "lookahead_negative_control": leak_control,
        "elapsed_seconds": time.perf_counter() - started, "environment": {"python": platform.python_version(),
        "platform": platform.platform(), "pandas": pd.__version__, "numpy": np.__version__}, "limitations": plan["limitations"]}
    dump(out / "summary.json", summary)
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "artifact_manifest.json")
    dump(out / "artifact_manifest.json", {"files": [{"path": p.relative_to(out).as_posix(), "bytes": p.stat().st_size,
          "sha256": sha256_file(p)} for p in files], "note": "Artifact integrity manifest is not a digital signature or historical timestamp authority."})
    print(json.dumps({"status": summary["status"], "days": len(dates), "securities": len(symbols),
                      "seconds": summary["elapsed_seconds"], "summary": str(out / "summary.json")}, ensure_ascii=False))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=REPO / "data_csmar" / "TRD_Dalyr")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.prepare_only:
        prepare(args.output, args.source_root)
    else:
        run(args.output, args.source_root)
