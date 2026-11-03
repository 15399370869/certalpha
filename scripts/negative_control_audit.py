#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""Run the registered CertAlpha negative-control/placebo suite.

Examples
--------
Mechanism-only self-test (does not satisfy the release gate)::

    .venv\Scripts\python.exe scripts\negative_control_audit.py --selftest

Real wide-panel inputs require a production guard-evidence JSON for the four
adversarial controls.  Omitting it yields ``insufficient``, never a pass::

    .venv\Scripts\python.exe scripts\negative_control_audit.py \
      --factor factor.parquet --label label.parquet --industry industry.parquet \
      --industry-neutralization-enabled --scope scope.json \
      --guard-evidence guard_evidence.json --delay-lookahead false
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from certalpha.lookahead import detect_lookahead  # noqa: E402
from certalpha.negative_controls import (  # noqa: E402
    finalize_report,
    run_suite,
    verify_report,
)


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _frame_sha(*frames: pd.DataFrame) -> str:
    h = hashlib.sha256()
    for frame in frames:
        h.update(str(frame.shape).encode())
        h.update("\x1f".join(map(str, frame.index)).encode())
        h.update("\x1f".join(map(str, frame.columns)).encode())
        h.update(pd.util.hash_pandas_object(frame, index=True).to_numpy(np.uint64).tobytes())
    return h.hexdigest()


def _guard(fn, panel: pd.DataFrame) -> dict[str, Any]:
    try:
        report = detect_lookahead(fn, panel)
        detected = bool(report["lookahead"])
        return {"detected": detected, "stopped_before_evaluation": detected,
                "detector": "certalpha.lookahead.detect_lookahead",
                "checked_points": report.get("checked_points"),
                "violation_count": len(report.get("violations", []))}
    except (TypeError, ValueError) as exc:
        return {"detected": True, "stopped_before_evaluation": True,
                "detector": "factor-output-axis-contract",
                "exception": f"{type(exc).__name__}: {exc}"}


def _synthetic_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(20261020)
    dates = pd.bdate_range("2022-01-03", periods=320)
    stocks = pd.Index([f"S{i:03d}" for i in range(80)], name="code")
    shocks = rng.normal(0.0002, 0.018, size=(len(dates), len(stocks)))
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(shocks, axis=0)),
                         index=dates, columns=stocks)
    factor = close.pct_change(5)
    label = close.shift(-1).div(close).sub(1.0)
    groups = np.array([f"I{i % 8}" for i in range(len(stocks))], dtype=object)
    industry = pd.DataFrame(np.tile(groups, (len(dates), 1)),
                            index=dates, columns=stocks)
    return close, factor, label, industry


def _selftest_report() -> dict[str, Any]:
    close, factor, label, industry = _synthetic_inputs()

    def causal(panel: pd.DataFrame) -> pd.DataFrame:
        return panel.pct_change(5)

    def future_label(panel: pd.DataFrame) -> pd.DataFrame:
        return panel.shift(-1).div(panel).sub(1.0)

    def known_leak(panel: pd.DataFrame) -> pd.DataFrame:
        return panel.shift(-2).div(panel.shift(-1)).sub(1.0)

    def wrong_columns(panel: pd.DataFrame) -> pd.DataFrame:
        out = panel.pct_change(5).copy()
        out.columns = out.columns[::-1]
        return out

    def lead(panel: pd.DataFrame) -> pd.DataFrame:
        return causal(panel).shift(-1)

    def delay(panel: pd.DataFrame) -> pd.DataFrame:
        return causal(panel).shift(1)

    evidence = {
        "future_label_isolation": _guard(future_label, close),
        "known_leak_factor": _guard(known_leak, close),
        "data_column_misalignment": _guard(wrong_columns, close),
        "lead_one_day": _guard(lead, close),
    }
    delay_guard = _guard(delay, close)
    module_path = REPO / "certalpha" / "negative_controls.py"
    scope = {
        "universe": "synthetic_80_stocks",
        "date_start": str(close.index.min().date()),
        "date_end": str(close.index.max().date()),
        "evaluation_protocol_id": "mechanism_selftest_v1",
        "evaluation_protocol_sha256": hashlib.sha256(b"mechanism_selftest_v1").hexdigest(),
        "code_sha256": _file_sha(module_path),
        "data_sha256": _frame_sha(close, factor, label, industry),
        "market_regime": "synthetic_iid_log_returns",
        "cost_model": "not_applicable_mechanism_test",
        "sample_size": {"dates": len(close), "instruments": close.shape[1]},
    }
    report = run_suite(
        factor, label, scope=scope, industry=industry,
        industry_neutralization_enabled=True,
        detection_evidence=evidence,
        delay_lookahead=not bool(delay_guard.get("detected") is False),
        evidence_mode="mechanism_selftest",
    )
    report["mechanism_selftest_note"] = (
        "合成数据只证明控制构造、判据和拦截接线工作；不得作为真实市场误报率或因子有效性证据。")
    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    return finalize_report(report)


def _load_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, index_col=0)
    else:
        raise ValueError(f"unsupported panel format: {path.suffix}")
    frame.index = pd.to_datetime(frame.index)
    return frame.sort_index()


def _real_report(args: argparse.Namespace) -> dict[str, Any]:
    factor_path, label_path = Path(args.factor), Path(args.label)
    factor, label = _load_frame(factor_path), _load_frame(label_path)
    industry = _load_frame(Path(args.industry)) if args.industry else None
    scope = json.loads(Path(args.scope).read_text(encoding="utf-8"))
    input_paths = [factor_path, label_path] + ([Path(args.industry)] if args.industry else [])
    data_hash = hashlib.sha256(
        "".join(_file_sha(p) for p in input_paths).encode()).hexdigest()
    # A supplied data hash is allowed only if it matches the loaded inputs.
    if scope.get("data_sha256") and scope["data_sha256"] != data_hash:
        raise ValueError("scope.data_sha256 does not match loaded panel files")
    scope["data_sha256"] = data_hash
    guard = (json.loads(Path(args.guard_evidence).read_text(encoding="utf-8"))
             if args.guard_evidence else {})
    delay_value = None if args.delay_lookahead is None else args.delay_lookahead == "true"
    report = run_suite(
        factor, label, scope=scope, industry=industry,
        industry_neutralization_enabled=args.industry_neutralization_enabled,
        detection_evidence=guard, delay_lookahead=delay_value,
        evidence_mode="real_data",
    )
    report["input_files"] = [{"path": str(p.resolve()), "sha256": _file_sha(p)}
                             for p in input_paths]
    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    return finalize_report(report)


def _write_once(root: Path, report: dict[str, Any]) -> Path:
    run_id = (datetime.now().strftime("negctl_%Y%m%d_%H%M%S_")
              + report["report_sha256"][:8])
    run_dir = root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    path = run_dir / "negative_control_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "negative_control_report.json.sha256").write_text(
        _file_sha(path) + "  negative_control_report.json\n", encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description="pre-registered negative-control audit")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true")
    mode.add_argument("--factor", help="wide factor panel (.parquet/.csv)")
    ap.add_argument("--label", help="wide forward-label panel")
    ap.add_argument("--industry", help="wide point-in-time industry panel")
    ap.add_argument("--industry-neutralization-enabled", action="store_true")
    ap.add_argument("--scope", help="JSON with required scope fingerprints")
    ap.add_argument("--guard-evidence", help="production guard evidence JSON")
    ap.add_argument("--delay-lookahead", choices=("true", "false"))
    ap.add_argument("--out", default=str(REPO / "certalpha_runs" / "audits" /
                                         "negative_controls"))
    args = ap.parse_args()
    if args.selftest:
        report = _selftest_report()
    else:
        if not args.label or not args.scope:
            ap.error("real-data mode requires --label and --scope")
        report = _real_report(args)
    path = _write_once(Path(args.out), report)
    verification = verify_report(report, require_real_data=True)
    print(json.dumps({
        "report": str(path.resolve()),
        "verdict": report["verdict"],
        "evidence_mode": report["evidence_mode"],
        "release_eligible": verification["eligible"],
        "mechanism_selftest_passed": bool(
            args.selftest and report["verdict"] == "passed"),
        "verification": verification,
    }, ensure_ascii=False, indent=2))
    return 0 if report["verdict"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())

