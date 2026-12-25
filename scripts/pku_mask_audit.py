"""Audit PKU prepared-data masks without changing labels or trading signals."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from certalpha import pku_data


def audit() -> tuple[dict, pd.DataFrame]:
    close, labels = pku_data.development_forward_returns(
        pku_data.load_panel("train", "close"), horizon=5)
    member = pku_data.load_panel("train", "universe_member").reindex_like(close)
    source_trade = pku_data.load_panel("train", "is_tradable").reindex_like(close)
    limit_up = pku_data.load_panel("train", "flag_limit_up").reindex_like(close)
    masks = pku_data.build_training_mask(
        close, labels, flag_limit_up=limit_up,
        universe_member=member, is_tradable=source_trade)
    base = masks["feature_valid"] & masks["universe_valid"]
    label = masks["label_valid"]
    trade = masks["tradable"]
    daily = pd.DataFrame({
        "universe_count": masks["universe_valid"].sum(axis=1),
        "feature_valid_count": masks["feature_valid"].sum(axis=1),
        "eval_valid_count": masks["eval_valid"].sum(axis=1),
        "trade_valid_count": trade.sum(axis=1),
        "missing_label_count": (base & ~label).sum(axis=1),
        "true_zero_label_count": (base & label & labels.eq(0)).sum(axis=1),
        "nontrade_with_valid_label_count": (base & ~trade & label).sum(axis=1),
    })
    daily.index.name = "date"
    n_base = int(base.to_numpy().sum())
    n_eval = int(masks["eval_valid"].to_numpy().sum())
    n_trade = int(trade.to_numpy().sum())
    missing = int((base & ~label).to_numpy().sum())
    zeros = int((base & label & labels.eq(0)).to_numpy().sum())
    nontrade = int((base & ~trade).to_numpy().sum())
    outliers = int((masks["eval_valid"] & labels.abs().gt(0.5)).to_numpy().sum())
    report = {
        "schema": "certalpha-pku-mask-audit-v1",
        "source_provider": pku_data.provenance()["source_provider"],
        "prepared_manifest_sha256": pku_data.batch_data_manifest_hash(),
        "date_start": str(close.index.min().date()),
        "date_end": str(close.index.max().date()),
        "label": "close(t+5)/close(t)-1; development boundary only",
        "signal_trade_state": "same-day CSMAR is_tradable at t close; excludes future label state",
        "n_dates": len(close), "n_codes": len(close.columns),
        "n_universe_feature_valid": n_base,
        "n_eval_valid": n_eval,
        "n_trade_valid": n_trade,
        "missing_label_count": missing,
        "missing_label_rate_in_base": missing / n_base if n_base else None,
        "true_zero_label_count": zeros,
        "true_zero_label_rate_in_base": zeros / n_base if n_base else None,
        "nontrade_count_in_base": nontrade,
        "nontrade_rate_in_base": nontrade / n_base if n_base else None,
        "nontrade_with_valid_label_count": int((base & ~trade & label).to_numpy().sum()),
        "trade_with_missing_label_count": int((trade & ~label).to_numpy().sum()),
        "abs_label_gt_50pct_count": outliers,
        "abs_label_gt_50pct_rate_in_eval": outliers / n_eval if n_eval else None,
        "eval_cross_section_median": float(daily["eval_valid_count"].median()),
        "eval_cross_section_days_lt_30": int((daily["eval_valid_count"] < 30).sum()),
        "limitations": [
            "is_tradable is a daily state, not proof of t+1 order fill",
            "outlier threshold is diagnostic, not a factor exclusion rule",
            "factor drift requires the same factor outputs on two provider versions",
        ],
    }
    return report, daily


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path,
                    help="Write mask_audit.json and mask_audit_daily.csv")
    args = ap.parse_args()
    report, daily = audit()
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "mask_audit.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        daily.to_csv(args.out_dir / "mask_audit_daily.csv")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
