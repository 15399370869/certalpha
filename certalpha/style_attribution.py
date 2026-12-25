"""Four matched, after-close score portfolios using the registered execution engine."""

from pathlib import Path

import numpy as np
import pandas as pd

from .style_exposures import exposures
from .style_evidence import for_run as for_run, load_archived as load_archived
from .csmar_loader import CSMAR_DIR
from .portfolio_execution import safe_portfolio_execution
from .trade_journal import validate_journal


def matched_scores(scores, member, size, industry):
    """Within transformation followed by single-regressor OLS (joint fixed effects)."""
    valid = np.isfinite(scores) & member.reindex_like(scores).fillna(False).astype(bool)
    common = valid & np.isfinite(size) & industry.notna()
    raw = scores.where(common)
    x = size.where(common)

    # Group by signal date as well as industry: no future dates enter any fit.
    def within(frame):
        long = frame.stack()
        groups = industry.stack().reindex(long.index)
        means = long.groupby([long.index.get_level_values(0), groups]).transform("mean")
        return (long - means).unstack().reindex_like(frame)

    def residual(y, z):
        denominator = z.pow(2).sum(axis=1)
        beta = (y * z).sum(axis=1).div(denominator.where(denominator > 1e-20)).fillna(0)
        return y - z.mul(beta, axis=0)

    ind = within(raw)
    size_only = residual(
        raw.sub(raw.mean(axis=1), axis=0), x.sub(x.mean(axis=1), axis=0)
    )
    joint = residual(ind, within(x))
    # Round-off in nearly exact OLS fits must not determine the stock ranking.
    tolerance = raw.abs().max(axis=1).mul(1e-12)

    def clean(v):
        return v.mask(v.abs().le(tolerance, axis=0), 0)

    counts = {
        "eligible": int(valid.sum().sum()),
        "matched": int(common.sum().sum()),
        "missing_industry": int((valid & industry.isna()).sum().sum()),
        "missing_size": int((valid & ~np.isfinite(size)).sum().sum()),
    }
    return {
        "raw": raw,
        "industry": clean(ind),
        "size": clean(size_only),
        "joint": clean(joint),
    }, counts


def contributions(returns):
    raw, ind, size, joint = [returns[k] for k in ("raw", "industry", "size", "joint")]
    return {
        "industry": ((raw - ind) + (size - joint)) / 2,
        "size": ((raw - size) + (ind - joint)) / 2,
        "remaining": joint,
    }


def compute(scores, panel, actions, design, original, *, history_panel=None):
    dates, codes = scores.index, list(scores.columns)
    size, industry, files = exposures(dates, codes, Path(CSMAR_DIR))
    versions, coverage = matched_scores(
        scores, panel["universe_member"], size, industry
    )
    if not coverage["matched"]:
        raise ValueError("股票池与历史行业、流通市值没有共同覆盖")
    base = original["trade_journal"]
    validate_journal(base)
    out = {
        "version": 1,
        "status": "partial",
        "coverage": coverage,
        "legs": {},
        "exposure_files": files,
        "base_journal": base["sha256"],
        "protocol": original["protocol_hash"],
        "start": str(dates[0].date()),
        "end": str(dates[-1].date()),
    }
    for key, signals in versions.items():
        if not signals.nunique(axis=1).gt(1).any():
            out["legs"][key] = {"reason": "没有可区分个股排序的截面"}
            continue
        leg = (
            original
            if signals.equals(scores)
            else safe_portfolio_execution(
                signals, panel, corporate_actions=actions, trading_design=design,
                history_panel=history_panel
            )
        )
        if leg.get("status") != "COMPUTED":
            out["legs"][key] = {"reason": leg.get("reason") or "模拟执行证据不足"}
            continue
        journal = leg["trade_journal"]
        validate_journal(journal)
        if (
            journal["dates"] != base["dates"]
            or journal["identity"]["cost_hash"] != base["identity"]["cost_hash"]
            or journal["identity"].get("liquidity_history_hash") != base["identity"].get("liquidity_history_hash")
            or leg["protocol_hash"] != out["protocol"]
            or journal["initial_cash_cents"] != base["initial_cash_cents"]
        ):
            raise ValueError("执行日期、流动性预热、成本口径、资金或协议不一致")
        nav = [1.0] + [
            d["equity_cents"] / journal["initial_cash_cents"] for d in journal["daily"]
        ]
        summary = leg["summary"]
        out["legs"][key] = {
            "net": nav[-1] - 1,
            "gross": summary["gross_return"],
            "turnover": summary["turnover"],
            "drawdown": float((1 - np.array(nav) / np.maximum.accumulate(nav)).max()),
            "rankic": leg["factor_ic"]["mean_rankic"],
            "ic_dates": leg["factor_ic"]["n_signal_dates"],
            "nav": nav,
            "journal_hash": journal["sha256"],
        }
    out["dates"] = [base["initial_date"], *base["dates"]]
    if all("net" in leg for leg in out["legs"].values()):
        out.update(
            status="computed",
            effects=contributions({k: v["net"] for k, v in out["legs"].items()}),
        )
    return out
