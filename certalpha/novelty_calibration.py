"""Versioned novelty-gate calibration with answer-known controls."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .evaluation_protocol import content_hash
from .factor_diversity import novelty_against_library


SCHEMA_VERSION = "certalpha-novelty-calibration/1.1.0"


def calibrate_novelty_gate(*, seed: int = 20261023, n_dates: int = 80,
                           n_stocks: int = 120,
                           thresholds: tuple[float, ...] = tuple(
                               float(round(x, 2)) for x in np.arange(0.01, 0.51, 0.01))) -> dict[str, Any]:
    """Choose a threshold from declared duplicate and novel output controls."""
    if n_dates < 20 or n_stocks < 30:
        raise ValueError("calibration panel is too small")
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_dates)
    codes = [f"S{i:04d}" for i in range(n_stocks)]
    base = pd.DataFrame(rng.normal(size=(n_dates, n_stocks)), index=dates, columns=codes)
    injected_signal = pd.DataFrame(
        rng.normal(size=base.shape) + np.linspace(-1, 1, n_stocks)[None, :],
        index=dates, columns=codes)
    injected_labels = injected_signal + pd.DataFrame(
        rng.normal(scale=.5, size=base.shape), index=dates, columns=codes)
    known_signal_rankic = float(injected_signal.rank(axis=1).corrwith(
        injected_labels.rank(axis=1), axis=1).mean())
    if not np.isfinite(known_signal_rankic) or known_signal_rankic <= .2:
        raise RuntimeError("synthetic signal positive control failed")
    controls = {
        "exact_duplicate": (base.copy(), "duplicate"),
        "affine_rank_duplicate": (2.0 * base + 1.0, "duplicate"),
        "small_parameter_proxy": (base + rng.normal(scale=.03, size=base.shape), "duplicate"),
        "random_noise": (pd.DataFrame(rng.normal(size=base.shape), index=dates, columns=codes), "novel"),
        "synthetic_true_signal": (injected_signal, "novel"),
    }
    rows = []
    for name, (frame, expected) in controls.items():
        result = novelty_against_library(frame, {"accepted_base": base},
                                         min_common_stocks=30, min_common_days=20)
        if result["status"] != "computed":
            raise RuntimeError(f"calibration control insufficient: {name}")
        rows.append({"control": name, "expected": expected,
                     "novelty": float(result["novelty"])})
    candidates = []
    for threshold in thresholds:
        false_kill = int(sum(x["expected"] == "novel" and x["novelty"] < threshold
                             for x in rows))
        false_pass = int(sum(x["expected"] == "duplicate" and x["novelty"] >= threshold
                             for x in rows))
        n_novel = sum(x["expected"] == "novel" for x in rows)
        n_dup = sum(x["expected"] == "duplicate" for x in rows)
        candidates.append({
            "threshold": threshold,
            "false_kill_rate": false_kill / n_novel,
            "duplicate_pass_rate": false_pass / n_dup,
            "total_errors": false_kill + false_pass,
        })
    chosen = min(candidates, key=lambda x: (
        x["total_errors"], abs(float(x["threshold"]) - .15), x["threshold"]))
    body = {
        "schema_version": SCHEMA_VERSION,
        "gate_version": "output-novelty-gate@1.1.0",
        "seed": seed, "n_dates": n_dates, "n_stocks": n_stocks,
        "synthetic_signal_verification": {
            "label_construction": "injected_signal + independent_gaussian_noise(scale=0.5)",
            "mean_daily_rankic": known_signal_rankic,
            "minimum_required_rankic": .2,
            "status": "verified_positive_control"},
        "controls": rows, "threshold_grid": candidates,
        "selected": chosen,
        "decision_rule": "pass when novelty >= threshold; insufficient stays insufficient",
        "claim_boundary": (
            "Calibration tests duplicate detection mechanics on answer-known synthetic "
            "controls. It does not prove a factor has predictive value."),
    }
    return {**body, "calibration_sha256": content_hash(body)}


__all__ = ["calibrate_novelty_gate"]
