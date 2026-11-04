"""Run the conditional tail-risk benchmark from versioned daily closing prices."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import scipy

from certalpha import copula_tail_risk


def read_prices(path, *, vix=False):
    raw = Path(path).read_bytes()
    frame = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    date, close = ("DATE", "CLOSE") if vix else ("date", "close")
    if not {date, close}.issubset(frame.columns) or frame.empty:
        raise ValueError(f"{Path(path).name}: expected nonempty {date} and {close} columns")
    dates = pd.to_datetime(frame[date], format="%m/%d/%Y" if vix else "%Y-%m-%d")
    prices = pd.to_numeric(frame[close])
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError(f"{Path(path).name}: missing or duplicate session date")
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError(f"{Path(path).name}: closes must be finite and positive")
    series = pd.Series(prices.to_numpy(), index=pd.DatetimeIndex(dates)).sort_index()
    return series, {"file": Path(path).name, "sha256": hashlib.sha256(raw).hexdigest(),
                    "rows": len(series), "start": str(series.index[0].date()),
                    "end": str(series.index[-1].date())}


def align_returns(vix, assets, start=None, end=None):
    """Match each Chinese session to the latest strictly prior US session date."""
    if len(vix) < 2 or not assets:
        raise ValueError("Need at least two VIX closes and one asset")
    common_start = max(s.index[0] for s in assets.values())
    common_end = min(s.index[-1] for s in assets.values())
    prices = pd.DataFrame({code: s.loc[common_start:common_end] for code, s in assets.items()})
    if len(prices) < 2 or prices.isna().any().any():
        raise ValueError("Asset session dates differ or have no usable overlap")

    asset_returns = prices.pct_change().iloc[1:]
    vix_returns = vix.pct_change().iloc[1:]
    sessions = asset_returns.index
    # Cap the end at a date for which a subsequent US close cannot have been missed.
    sessions = sessions[(sessions > vix_returns.index[0]) &
                        (sessions <= vix_returns.index[-1] + pd.Timedelta(days=1))]
    sessions = sessions.to_series().loc[start:end].index
    source_positions = vix_returns.index.searchsorted(sessions, side="left") - 1
    source_dates = vix_returns.index[source_positions]
    if (sessions - source_dates > pd.Timedelta(days=7)).any():
        raise ValueError("VIX match older than seven calendar days; check input coverage")
    frame = asset_returns.loc[sessions].copy()
    frame.insert(0, "vix_return", vix_returns.iloc[source_positions].to_numpy())
    return frame, source_dates


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vix", required=True, help="Cboe VIX_History.csv")
    parser.add_argument("--asset", action="append", required=True, nargs=2,
                        metavar=("CODE", "CSV"), help="Repeat for each asset or date partition")
    parser.add_argument("--asset-source", required=True)
    parser.add_argument("--start", help="First modeled CN session, YYYY-MM-DD")
    parser.add_argument("--end", help="Last modeled CN session, YYYY-MM-DD")
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--block-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261104)
    args = parser.parse_args(argv)
    try:
        vix, vix_meta = read_prices(args.vix, vix=True)
        assets, metadata = {}, {}
        for code, path in args.asset:
            if code == "vix_return":
                raise ValueError("Asset code vix_return is reserved")
            series, file_meta = read_prices(path)
            assets.setdefault(code, []).append(series)
            metadata.setdefault(code, []).append(file_meta)
        for code, parts in assets.items():
            prices = pd.concat(parts).sort_index()
            if prices.index.has_duplicates:
                raise ValueError(f"{code}: asset files contain overlapping dates")
            assets[code] = prices
        returns, source_dates = align_returns(vix, assets, args.start, args.end)
        result = copula_tail_risk.estimate_tail_risk(
            returns.to_numpy(), bootstrap=args.bootstrap, block_size=args.block_size, seed=args.seed
        )
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    result.update({
        "protocol": "v3.0" if len(assets) == 1 else "v2.0",
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "pandas": pd.__version__, "scipy": scipy.__version__},
        "code_sha256": {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                        for path in (__file__, copula_tail_risk.__file__)},
        "inputs": {"vix_source": "Cboe daily VIX close", "vix": vix_meta,
                   "asset_source": args.asset_source, "assets": metadata},
        "columns": returns.columns.tolist(),
        "sample": {"start": str(returns.index[0].date()), "end": str(returns.index[-1].date()),
                   "rows": len(returns), "distinct_vix_sessions": source_dates.nunique(),
                   "reused_vix_matches": len(source_dates) - source_dates.nunique(),
                   "requested_start": args.start, "requested_end": args.end},
    })
    json.dump(result, sys.stdout, allow_nan=False, indent=2)
    print()


if __name__ == "__main__":
    main()
