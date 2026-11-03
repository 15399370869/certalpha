"""Fail-closed prospective-contract checks and predeclared paired statistic.

This module never opens data or decides whether a data source is genuinely new.
The caller must bind raw source lineage and frozen inference before these
numbers can be described as independent evidence.
"""
from __future__ import annotations

from datetime import date
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


CONTRACT_ID = "tsfresh_formula_stable_v1_forward_126d"
EXPECTED_METHOD_SHA256 = "745d6828e378f3df6ca06025c72f7377910193542e6e677963459c515627b950"
FIRST_ALLOWED = date(2026, 10, 26)
REQUIRED_DATES = 126
LABEL_HORIZON = 5


class ForwardContractError(ValueError):
    """A prospective evaluation violates the frozen interval or input contract."""


def verify_contract(path: Path, *, model_dir: Path) -> dict:
    contract = json.loads(path.read_text(encoding="utf-8"))
    if contract.get("contract_id") != CONTRACT_ID or contract.get("one_shot") is not True:
        raise ForwardContractError("not the registered one-shot contract")
    core = {k: v for k, v in contract.items() if k != "contract_sha256"}
    expected = hashlib.sha256(json.dumps(core, ensure_ascii=False, sort_keys=True,
                                         separators=(",", ":"), default=str).encode()).hexdigest()
    if contract.get("contract_sha256") != expected:
        raise ForwardContractError("contract contents changed")
    for key, filename in (
        ("frozen_model_bundle_sha256", "frozen_model_bundle.json"),
        ("candidate_shortlist_sha256", "candidate_shortlist.json"),
        ("raw_preprocessing_sha256", "raw_preprocessing.parquet"),
        ("formula_preprocessing_sha256", "formula_preprocessing.parquet"),
    ):
        actual = hashlib.sha256((model_dir / filename).read_bytes()).hexdigest()
        if contract.get(key) != actual:
            raise ForwardContractError(f"frozen model input changed: {filename}")
    if contract["forward_interval"]["minimum_signal_dates"] != REQUIRED_DATES:
        raise ForwardContractError("forward sample length differs from registration")
    if contract.get("current_result") != "NOT_EVALUATED":
        raise ForwardContractError("contract already records an evaluation")
    return contract


def validate_calendar(signal_dates: Sequence, complete_label_dates: Sequence, *,
                      verified_trading_calendar: Sequence,
                      verified_eligible_dates: Sequence,
                      today: date | None = None) -> pd.DatetimeIndex:
    """Require the first 126 verified eligible dates and fully matured t+5 labels.

    `complete_label_dates` must come from a separately audited source manifest;
    a caller cannot turn a self-authored list into source authenticity evidence.
    """
    today = today or date.today()
    if today < FIRST_ALLOWED:
        raise ForwardContractError("prospective start has not occurred")
    ix = pd.DatetimeIndex(signal_dates)
    if (len(ix) != REQUIRED_DATES or ix.hasnans or ix.has_duplicates
            or not ix.is_monotonic_increasing):
        raise ForwardContractError("need exactly the first 126 increasing eligible signal dates")
    calendar = pd.DatetimeIndex(verified_trading_calendar)
    eligible = pd.DatetimeIndex(verified_eligible_dates)
    if (calendar.hasnans or calendar.has_duplicates or not calendar.is_monotonic_increasing
            or eligible.hasnans or eligible.has_duplicates
            or not eligible.is_monotonic_increasing):
        raise ForwardContractError("verified CSMAR calendars are invalid")
    post_start = calendar[calendar.date >= FIRST_ALLOWED]
    if len(post_start) < REQUIRED_DATES + LABEL_HORIZON:
        raise ForwardContractError("verified calendar lacks the mature prospective horizon")
    if len(eligible) < REQUIRED_DATES or not ix.equals(eligible[:REQUIRED_DATES]):
        raise ForwardContractError("not the first 126 eligible signal dates")
    if ix[0] != post_start[0]:
        raise ForwardContractError("first date is not the first verified post-start session")
    if ix[-1].date() > today:
        raise ForwardContractError("future signal dates cannot be evaluated")
    completed = pd.DatetimeIndex(complete_label_dates)
    if completed.hasnans or completed.has_duplicates or not completed.is_monotonic_increasing:
        raise ForwardContractError("label-completeness calendar invalid")
    if not ix.isin(completed).all():
        raise ForwardContractError("some signal dates lack complete t+5 labels")
    positions = calendar.get_indexer(ix)
    if (positions < 0).any() or (positions + LABEL_HORIZON >= len(calendar)).any():
        raise ForwardContractError("t+5 exit is missing from verified trading calendar")
    if any(calendar[pos + LABEL_HORIZON].date() > today for pos in positions):
        raise ForwardContractError("t+5 exit has not occurred yet")
    return ix


def paired_acceptance(baseline_ic: Sequence[float], candidate_ic: Sequence[float], *,
                      method: Mapping) -> dict:
    """Apply all five registered acceptance conditions without choosing direction."""
    b = np.asarray(baseline_ic, dtype=float)
    c = np.asarray(candidate_ic, dtype=float)
    if b.shape != (REQUIRED_DATES,) or c.shape != b.shape:
        raise ForwardContractError("paired daily RankIC must have exactly 126 aligned dates")
    if not np.isfinite(b).all() or not np.isfinite(c).all():
        raise ForwardContractError("missing/invalid daily RankIC cannot be dropped post hoc")
    if (method.get("schema") != "certalpha.tsfresh-forward-method-addendum/v1"
            or method.get("contract_id") != CONTRACT_ID
            or method.get("registered_before_first_forward_date") is not True):
        raise ForwardContractError("forward inference method is not preregistered")
    block = int(method["bootstrap"]["block_sessions"])
    draws = int(method["bootstrap"]["draws"])
    seed = int(method["bootstrap"]["seed"])
    if block <= 0 or draws < 999 or seed < 0:
        raise ForwardContractError("invalid frozen block-bootstrap specification")
    delta = c - b
    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=float)
    for i in range(draws):
        starts = rng.integers(0, REQUIRED_DATES, size=math.ceil(REQUIRED_DATES / block))
        positions = ((starts[:, None] + np.arange(block)) % REQUIRED_DATES).ravel()[:REQUIRED_DATES]
        means[i] = delta[positions].mean()
    lower, upper = np.quantile(means, [0.025, 0.975])
    b_blocks = np.array([part.mean() for part in np.array_split(b, 6)])
    c_blocks = np.array([part.mean() for part in np.array_split(c, 6)])
    checks = {
        "primary": bool(delta.mean() > 0),
        "bootstrap": bool(lower > 0),
        "stability": bool(c_blocks.min() >= b_blocks.min() - 0.005),
        "direction": bool((c_blocks > 0).mean() >= (b_blocks > 0).mean()),
        "absolute_quality": bool(c.mean() > 0),
    }
    return {
        "schema": "certalpha.tsfresh-forward-paired-acceptance/v1",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "baseline_mean_rankic": float(b.mean()),
        "candidate_mean_rankic": float(c.mean()),
        "paired_mean_delta": float(delta.mean()),
        "paired_block_bootstrap_95pct_ci": [float(lower), float(upper)],
        "baseline_six_block_rankic": b_blocks.tolist(),
        "candidate_six_block_rankic": c_blocks.tolist(),
        "claim_boundary": "Arithmetic contract result only; independent evidence additionally requires audited unseen data, raw-to-prediction binding and one-shot execution receipt.",
    }
