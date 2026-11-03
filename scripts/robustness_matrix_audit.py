#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a registered 14-dimension factor robustness report."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from certalpha.robustness_matrix import build_report, verify_report  # noqa: E402


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _row(case_id: str, dimension: str, level: str, rankic: float,
         *, baseline: bool = False, passed: bool = True) -> dict[str, Any]:
    return {
        "case_id": case_id, "dimension": dimension, "level": level,
        "is_baseline": baseline, "mean_rankic": rankic,
        "icir": rankic / 0.08, "net_return": rankic * 0.35,
        "turnover": 0.18 + abs(rankic - 0.06), "passed": passed,
        "failure_reasons": [] if passed else ["synthetic_gate_failure"],
    }


def _selftest() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    levels = {
        "random_seed": ["42", "43", "44", "45"],
        "time_fold": ["fold1", "fold2", "fold3", "fold4"],
        "market_regime": ["up_or_calm", "down", "high_volatility"],
        "universe": ["primary", "large_cap", "mid_small"],
        "holding_period": ["1d", "5d", "10d"],
        "cost": ["base", "1.5x", "2.0x"],
        "missing_value_rule": ["drop", "causal_ffill_limited", "cross_section_median"],
        "winsorization": ["none", "quantile_1_99", "mad_3"],
        "neutralization": ["none", "industry", "industry_and_size"],
        "top_k": ["10", "20", "30", "50"],
        "capacity": ["10m", "50m", "100m", "500m"],
        "parameter_neighborhood": ["-20%", "-10%", "baseline", "+10%", "+20%"],
        "feature_family_ablation": ["baseline", "without_mom", "without_risk", "without_liq"],
    }
    seq = 0
    for dimension, values in levels.items():
        for j, level in enumerate(values):
            seq += 1
            # Deterministic, narrow positive range: mechanism wiring only.
            rankic = 0.052 + ((seq * 7 + j) % 13) * 0.0007
            rows.append(_row(f"selftest_{dimension}_{j}", dimension, level, rankic,
                             baseline=dimension == "random_seed" and level == "42"))
    scope = {
        "factor_id": "synthetic_factor",
        "factor_ast_hash": _sha("rank(close/lag(close,5)-1)"),
        "universe": "synthetic_80_stocks",
        "date_start": "2022-01-03", "date_end": "2023-03-24",
        "evaluation_protocol_id": "synthetic_robustness_selftest_v1",
        "evaluation_protocol_sha256": _sha("synthetic_eval"),
        "code_sha256": _sha("synthetic_code"),
        "data_sha256": _sha("synthetic_data"),
        "cost_protocol_sha256": _sha("synthetic_cost"),
        "tradability_protocol_sha256": _sha("synthetic_tradability"),
        "feature_families": ["mom", "risk", "liq"],
        "sample_size": {"dates": 320, "instruments": 80},
        "market_regime": "synthetic",
    }
    return rows, scope


def _load_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    if suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        return list(value["rows"] if isinstance(value, dict) else value)
    if suffix == ".csv":
        frame = pd.read_csv(path)
        for col in ("failure_reasons",):
            if col in frame:
                frame[col] = frame[col].map(
                    lambda x: json.loads(x) if isinstance(x, str) and x.strip() else [])
        return frame.to_dict(orient="records")
    raise ValueError("rows must be .json, .jsonl or .csv")


def _write_once(root: Path, report: dict[str, Any]) -> Path:
    run_id = (datetime.now().strftime("robust_%Y%m%d_%H%M%S_")
              + report["report_sha256"][:8])
    run_dir = root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    path = run_dir / "robustness_matrix_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    (run_dir / "robustness_matrix_report.json.sha256").write_text(
        file_sha + "  robustness_matrix_report.json\n", encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description="registered factor robustness matrix")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true")
    mode.add_argument("--rows", help="case rows (.json/.jsonl/.csv)")
    ap.add_argument("--scope", help="scope binding JSON; required with --rows")
    ap.add_argument("--out", default=str(REPO / "certalpha_runs" / "audits" /
                                         "robustness_matrix"))
    args = ap.parse_args()
    if args.selftest:
        rows, scope = _selftest()
        mode_name = "mechanism_selftest"
    else:
        if not args.scope:
            ap.error("--rows requires --scope")
        rows = _load_rows(Path(args.rows))
        scope = json.loads(Path(args.scope).read_text(encoding="utf-8"))
        mode_name = "real_data"
    report = build_report(rows, scope=scope, evidence_mode=mode_name)
    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    # generated_at is part of the signed payload, so rebuild the final hash.
    report["report_sha256"] = None
    report["report_sha256"] = hashlib.sha256(
        json.dumps(report, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":"), default=str).encode("utf-8")).hexdigest()
    path = _write_once(Path(args.out), report)
    verification = verify_report(report, require_real_data=True)
    print(json.dumps({
        "report": str(path.resolve()), "verdict": report["verdict"],
        "evidence_mode": report["evidence_mode"],
        "release_eligible": verification["eligible"],
        "mechanism_selftest_passed": bool(
            args.selftest and report["verdict"] == "passed"),
        "worst_time_fold": report["worst_time_fold"],
        "overall_failure_rate": report["overall_failure_rate"],
        "sensitive_regions": [x["label"] for x in report["sensitive_regions"]],
        "verification": verification,
    }, ensure_ascii=False, indent=2))
    return 0 if report["verdict"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())

