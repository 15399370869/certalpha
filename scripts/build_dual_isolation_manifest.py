#!/usr/bin/env python3
"""Build and verify the frozen dual-isolation split manifest.

The command reads only the panel index and optional candidate metadata.  It
does not load returns from, score, or consume the sealed holdout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from certalpha.dual_isolation import (
    build_dual_isolation_manifest,
    canonical_json,
    validate_dual_isolation_manifest,
)


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALENDAR_PANEL = ROOT / "data" / "pku_csmar_after_close_v1" / "panel_train" / "close.parquet"
DEFAULT_OUT = ROOT / "certalpha_runs" / "dual_isolation" / "dual_isolation_manifest.json"


def _calendar_from_parquet(path: Path) -> list[str]:
    panel = pd.read_parquet(path)
    if isinstance(panel.index, pd.MultiIndex):
        values = panel.index.get_level_values(0)
    else:
        values = panel.index
    dates = pd.DatetimeIndex(values).normalize().unique().sort_values()
    return [d.date().isoformat() for d in dates]


def _candidate_records(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_no}: each JSONL row must be an object")
        rows.append(value)
    return rows


def _write_artifacts(out: Path, manifest: dict[str, Any]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out.parent / "split_manifest.json").write_text(
        json.dumps(manifest["stock_date_layer"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out.parent / "candidate_isolation_manifest.json").write_text(
        json.dumps(manifest["candidate_factor_layer"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out.parent / "evidence_status.json").write_text(
        json.dumps(manifest["evidence_status"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    leakage = {
        "schema_version": "certalpha.leakage-audit/v1",
        "manifest_sha256": manifest["manifest_sha256"],
        "assertions": manifest["leakage_assertions"],
        "holdout": manifest["sealed_holdout"],
        "mechanism_result": "MECHANISM_PASS",
        "model_validation_result": manifest["evidence_status"]["model_validation_status"],
        "overall_status": manifest["evidence_status"]["overall_status"],
        "active_model_evidence_eligible": False,
        "claim_boundary": (
            "This audit proves mechanism construction only. It does not prove that a model "
            "was trained, tuned or evaluated through these splits, and it is not active "
            "model-effect evidence."
        ),
    }
    (out.parent / "leakage_audit.json").write_text(
        json.dumps(leakage, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out.parent / "holdout_access_log.json").write_text(
        json.dumps(
            {
                "schema_version": "certalpha.holdout-access-log/v1",
                "manifest_sha256": manifest["manifest_sha256"],
                "status": "sealed_unopened",
                "access_count": 0,
                "events": [],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calendar-panel", type=Path, default=DEFAULT_CALENDAR_PANEL)
    parser.add_argument("--candidate-jsonl", type=Path)
    parser.add_argument("--holdout-start", required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true", help="verify an existing manifest")
    args = parser.parse_args()

    calendar = _calendar_from_parquet(args.calendar_panel)
    records = _candidate_records(args.candidate_jsonl)
    if args.check:
        manifest = json.loads(args.out.read_text(encoding="utf-8"))
        validate_dual_isolation_manifest(
            manifest,
            calendar,
            holdout_start=args.holdout_start,
            candidate_records=records,
        )
        print(canonical_json({"status": "valid", "manifest_sha256": manifest["manifest_sha256"]}))
        return

    manifest = build_dual_isolation_manifest(
        calendar,
        holdout_start=args.holdout_start,
        candidate_records=records,
    )
    _write_artifacts(args.out, manifest)
    print(
        canonical_json(
            {
                "status": "built",
                "out": str(args.out),
                "manifest_sha256": manifest["manifest_sha256"],
                "outer_splits": len(manifest["stock_date_layer"]["outer_splits"]),
                "cpcv_combinations": manifest["stock_date_layer"]["cpcv"]["n_combinations"],
                "candidate_status": manifest["candidate_factor_layer"]["status"],
                "mechanism_status": manifest["evidence_status"]["mechanism_status"],
                "model_validation_status": manifest["evidence_status"]["model_validation_status"],
                "active_model_evidence_eligible": False,
                "holdout": "sealed_unopened",
            }
        )
    )


if __name__ == "__main__":
    main()
