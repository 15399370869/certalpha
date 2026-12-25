"""Bind the development model replay to the strict PIT execution engine."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from certalpha.pit_data import get_corporate_actions, get_panel
from certalpha.portfolio_execution import REQUIRED_FIELDS, run_portfolio_execution


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPLAY = ROOT / "certalpha_runs/tsfresh_bound_replay_20261024/v1"
RAW = ROOT / "data/pku_csmar_after_close_dev_v6/panel_train"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bound-replay", type=Path, default=DEFAULT_REPLAY)
    parser.add_argument("--start", default="2023-05-02")
    parser.add_argument("--end", default="2023-07-24")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite portfolio replay: {args.out}")
    prior = json.loads((args.bound_replay / "replay_report.json").read_text(encoding="utf-8"))
    predictions_path = args.bound_replay / "bound_predictions.parquet"
    if (prior["status"] != "RAW_TO_PREDICTION_REPLAYED_PORTFOLIO_NOT_RUN"
            or sha256_file(predictions_path) != prior["bound_predictions_sha256"]):
        raise RuntimeError("raw-to-model replay is not bound or has changed")
    prediction = pd.read_parquet(predictions_path)
    codes = sorted(prediction["security_id"].astype(str).unique())
    signal = prediction.pivot(index="asof", columns="security_id", values="candidate")
    signal_dates = pd.DatetimeIndex(signal.index)
    in_window = signal_dates[(signal_dates >= pd.Timestamp(args.start))
                             & (signal_dates <= pd.Timestamp(args.end))]
    if len(in_window) < 2:
        raise RuntimeError("portfolio diagnostic needs at least two frozen signal dates")
    first_signal = in_window[0]
    query_start = str((pd.Timestamp(args.start) - pd.Timedelta(days=70)).date())
    pit = get_panel(
        fields=sorted(REQUIRED_FIELDS | {"limit_status_known"}),
        universe="all", start=query_start, end=args.end,
        asof_rule="after_close", adjustment="csmar_total_return",
        availability_lag=0)
    available = set(map(str, pit.data.columns.get_level_values(1)))
    if not set(codes) <= available:
        raise RuntimeError("PIT execution data lacks frozen training securities")
    pit_dates = pd.DatetimeIndex(pit.data.index)
    if first_signal not in pit_dates:
        raise RuntimeError("first frozen signal is absent from PIT calendar")
    signal_pos = int(pit_dates.get_loc(first_signal))
    if signal_pos < 20:
        raise RuntimeError("PIT window lacks 20 prior sessions for execution liquidity")
    panel = pit.data.iloc[signal_pos - 20:].loc[:, pd.IndexSlice[:, codes]]
    dates = pd.DatetimeIndex(panel.index)
    if int(dates.get_loc(first_signal)) % 5 != 0:
        raise RuntimeError("portfolio rebalance grid does not include first frozen signal")
    # The model was trained on the earlier CSMAR development snapshot.  Verify
    # that the execution feed really observes the same numerical market rows.
    market_comparison = {}
    for field in ("open", "high", "low", "close", "volume", "amount"):
        raw = pd.read_parquet(RAW / f"{field}.parquet").reindex(index=dates, columns=codes)
        execution = panel[field].reindex(index=dates, columns=codes)
        left, right = raw.to_numpy(dtype=float), execution.to_numpy(dtype=float)
        if not np.array_equal(np.isnan(left), np.isnan(right)):
            raise RuntimeError(f"market-source missing pattern drift: {field}")
        finite = np.isfinite(left) & np.isfinite(right)
        drift = float(np.max(np.abs(left[finite] - right[finite]))) if finite.any() else 0.0
        scale = float(np.max(np.abs(left[finite]))) if finite.any() else 1.0
        tolerance = max(1e-5, scale * 1e-6)
        if drift > tolerance:
            raise RuntimeError(f"market-source numerical drift: {field} {drift} > {tolerance}")
        market_comparison[field] = {"maximum_abs_difference": drift,
                                    "tolerance": tolerance,
                                    "source_sha256": sha256_file(RAW / f"{field}.parquet")}
    actions = get_corporate_actions(
        codes=codes, start=str(dates.min().date()), end=str(dates.max().date()))
    signal = signal.reindex(index=dates, columns=codes)
    if not signal.notna().any().any():
        raise RuntimeError("development replay has no signal within portfolio window")
    execution = run_portfolio_execution(
        signal, panel, corporate_actions=actions["rows"], top_n=10,
        rebalance_days=5, capital_cny=1_000_000, participation_rate=0.01)
    baseline_signal = prediction.pivot(index="asof", columns="security_id", values="baseline")
    baseline_signal = baseline_signal.reindex(index=dates, columns=codes)
    baseline_execution = run_portfolio_execution(
        baseline_signal, panel, corporate_actions=actions["rows"], top_n=10,
        rebalance_days=5, capital_cny=1_000_000, participation_rate=0.01)
    executed_turnover = float(execution["summary"]["turnover"])
    report = {
        "schema": "certalpha.tsfresh-bound-development-portfolio-replay/v1",
        "status": ("RAW_TO_PORTFOLIO_DEVELOPMENT_REPLAYED_WITH_TRADES"
                   if executed_turnover > 0 else "PORTFOLIO_COMPUTED_NO_EXECUTED_TRADES"),
        "independent_evaluation": False,
        "source_bound_predictions_sha256": prior["bound_predictions_sha256"],
        "pit_query_hash": pit.metadata["query_hash"],
        "pit_source_manifest_anchor": pit.metadata["source_manifest_anchor"],
        "market_source_comparison": market_comparison,
        "corporate_actions": actions["metadata"],
        "signal_date_count_in_window": int(signal.notna().any(axis=1).sum()),
        "rebalance_grid_first_signal": str(first_signal.date()),
        "rebalance_grid_first_signal_position": int(dates.get_loc(first_signal)),
        "execution": execution,
        "baseline_execution": baseline_execution,
        "paired_development_diagnostic": {
            "gross_return_candidate_minus_baseline": (
                execution["summary"]["gross_return"]
                - baseline_execution["summary"]["gross_return"]),
            "net_return_candidate_minus_baseline": (
                execution["summary"]["net_return"]
                - baseline_execution["summary"]["net_return"]),
            "turnover_candidate_minus_baseline": (
                execution["summary"]["turnover"]
                - baseline_execution["summary"]["turnover"]),
            "scope": "trained-on development slice; not an out-of-sample contrast",
        },
        "claim_boundary": "In-sample engineering replay on one registered historical slice; cannot establish independent model efficacy or prospective net profitability.",
    }
    args.out.mkdir(parents=True)
    (args.out / "replay_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "signal_dates": report["signal_date_count_in_window"],
                      "execution_status": execution["status"], "out": str(args.out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
