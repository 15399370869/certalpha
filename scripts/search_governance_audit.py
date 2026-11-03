#!/usr/bin/env python
"""Rebuild a multiple-testing report from complete candidate ledgers.

Example:
  python scripts/search_governance_audit.py --campaign-dir certalpha_runs/factor_v2/run \
    --budget 122880 --protocol-hash ... --code-version ... --data-version ... \
    --universe csi_a500_pit --date-range 2020-01-01:2023-08-31

An optional CSV/Parquet return matrix must have dates as rows and candidate ids
as columns.  Without it DSR/PBO/Reality Check remain explicitly insufficient.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from certalpha.search_governance import (  # noqa: E402
    build_search_governance_report,
    write_search_governance_report,
)


def _read_ledgers(root: Path) -> list[dict]:
    rows = []
    for path in sorted(root.rglob("candidate_ledger.jsonl")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"broken ledger JSON {path}:{lineno}: {exc}") from exc
            record.setdefault("ledger_source", str(path))
            rows.append(record)
    return rows


def _returns(path: str | None) -> pd.DataFrame | None:
    if not path:
        return None
    p = Path(path)
    if p.suffix.lower() in {".parquet", ".pq"}:
        out = pd.read_parquet(p)
    else:
        out = pd.read_csv(p, index_col=0)
    out.index = pd.to_datetime(out.index, errors="raise")
    return out.sort_index()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-dir", required=True)
    ap.add_argument("--budget", required=True, type=int)
    ap.add_argument("--returns", default=None)
    ap.add_argument("--holdout-state", default=None,
                    help="JSON file with access_count/authorized/selection_modified_after_access")
    ap.add_argument("--protocol-hash", required=True)
    ap.add_argument("--code-version", required=True)
    ap.add_argument("--data-version", required=True)
    ap.add_argument("--universe", required=True)
    ap.add_argument("--date-range", required=True)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    root = Path(args.campaign_dir)
    rows = _read_ledgers(root)
    holdout = {"access_count": 0}
    if args.holdout_state:
        holdout = json.loads(Path(args.holdout_state).read_text(encoding="utf-8"))
    report = build_search_governance_report(
        rows, preregistered_budget=args.budget,
        strategy_returns=_returns(args.returns), holdout_state=holdout,
        scope={
            "protocol_hash": args.protocol_hash,
            "code_version": args.code_version,
            "data_version": args.data_version,
            "universe": args.universe,
            "date_range": args.date_range,
            "campaign_dir": str(root.resolve()),
        },
    )
    target = Path(args.output) if args.output else root / "multiple_testing_report.json"
    write_search_governance_report(target, report)
    print(json.dumps({
        "status": "ok", "output": str(target),
        "attempts": report["trial_accounting"]["total_attempts"],
        "independent_hypotheses": report["trial_accounting"]["independent_hypotheses"],
        "budget_reconciled": report["budget_accounting"]["generated_attempts"] == args.budget,
        "dsr": report["deflated_sharpe_ratio"]["status"],
        "pbo": report["probability_of_backtest_overfitting"]["status"],
        "reality_check": report["bootstrap_reality_check"]["status"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

