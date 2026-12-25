#!/usr/bin/env python3
"""Read-only verification of a historical split manifest.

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
    RETIRED_REASON,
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calendar-panel", type=Path, default=DEFAULT_CALENDAR_PANEL)
    parser.add_argument("--candidate-jsonl", type=Path)
    parser.add_argument("--holdout-start", required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true", help="verify an existing manifest")
    args = parser.parse_args()

    if not args.check:
        parser.error(RETIRED_REASON)
    manifest = json.loads(args.out.read_text(encoding="utf-8"))
    validate_dual_isolation_manifest(
        manifest, _calendar_from_parquet(args.calendar_panel),
        holdout_start=args.holdout_start, candidate_records=_candidate_records(args.candidate_jsonl),
    )
    print(canonical_json({"status": "HISTORICAL_CHECK_OK", "manifest_sha256": manifest["manifest_sha256"]}))


if __name__ == "__main__":
    main()
