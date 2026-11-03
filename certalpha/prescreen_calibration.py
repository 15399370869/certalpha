"""Controlled synthetic calibration of the registered prescreen implementation.

Diagnostic only: simulated iid samples do not calibrate A-share market data,
multiple-search false discovery or out-of-sample investment performance.
"""
from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np
import pandas as pd

from .evaluation_protocol import (default_protocol_ref, get_protocol, content_hash,
                                  bind_protocol, prescreen_thresholds_from_binding)
from .prescreen import prescreen, prescreen_evidence_state


def _wilson(k: int, n: int) -> list[float]:
    z = 1.959963984540054
    p = k / n
    d = 1 + z*z/n
    center = (p + z*z/(2*n))/d
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return [max(0.0, center-radius), min(1.0, center+radius)]


def run_synthetic_calibration() -> dict:
    """Fixed design; deliberately no adaptive tuning or configurable threshold."""
    ref = default_protocol_ref("prescreen")
    protocol = get_protocol(ref)
    dates = pd.bdate_range("2020-01-02", periods=252)
    symbols = [f"S{i:03d}" for i in range(80)]
    binding = bind_protocol(ref, universe_id="demo", universe_type="synthetic",
                            data_source="demo", date_start=str(dates[0].date()),
                            date_end=str(dates[-1].date()))
    thresholds = prescreen_thresholds_from_binding(binding)
    scenarios = [("null", 0.0), ("weak", 0.03), ("moderate", 0.10), ("strong", 0.30)]
    results = []
    for name, rho in scenarios:
        counts = {"pass": 0, "fail": 0, "insufficient": 0}
        values = []
        for seed in range(16):
            rng = np.random.default_rng(2026102200 + seed)
            x = rng.standard_normal((len(dates), len(symbols)))
            noise = rng.standard_normal(x.shape)
            y = rho*x + math.sqrt(1-rho*rho)*noise
            factor = pd.DataFrame(x, index=dates, columns=symbols)
            label = pd.DataFrame(y, index=dates, columns=symbols)
            result = prescreen(lambda _: factor, factor, label,
                               thresholds=thresholds, info_metrics=False)
            state = prescreen_evidence_state(result)
            counts[state] += 1
            values.append({"seed": 2026102200+seed, "state": state,
                           "rankic": result.mean_rankic, "icir": result.icir,
                           "coverage": result.coverage})
        k, n = counts["pass"], sum(counts.values())
        results.append({"scenario": name, "latent_pearson_correlation": rho,
                        "runs": n, "counts": counts, "pass_rate": k/n,
                        "wilson_95_percent_interval": _wilson(k, n), "observations": values})
    return {"schema": "certalpha.prescreen-calibration/v1", "evidence_mode": "synthetic_diagnostic_only",
            "protocol_ref": ref, "protocol_sha256": content_hash(protocol),
            "thresholds": asdict(thresholds), "design": {"days": len(dates), "securities": len(symbols),
                "trials_per_scenario": 16, "distribution": "iid normal; labels=rho*factor+sqrt(1-rho^2)*noise"},
            "results": results, "calibration_gate": "not_established",
            "limitations": ["not real-market evidence", "fixed small sample; confidence intervals are wide",
                "does not represent candidate selection, transaction costs, dependence, or final confirmation",
                "not a pre-registered production release criterion"]}
