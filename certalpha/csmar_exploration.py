"""Fail-closed CSMAR exploration evaluator for the LangGraph pilot.

The adapter uses the registered protocol and the prepared CSMAR panels.  It
never falls back to synthetic data.  Results are development-sample evidence
only and are deliberately unsuitable for confirmation claims.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from . import pku_data
from .evaluation_protocol import (
    assert_protocol_binding,
    bind_protocol,
    prescreen_thresholds_from_binding,
)
from .factor_diversity import novelty_against_library, predictive_behavior_profile
from .manifests import code_hash_live
from .orchestrator import compile_expression
from .pku_factor_runtime import FactorSpec, build_multifield_panel
from .prescreen import daily_rank_ic, turnover_stats


SCHEMA_VERSION = "certalpha-csmar-exploration/1.0.0"
DEFAULT_PROTOCOL_REF = "pku_csmar_exploration@1.0.0"


@dataclass(frozen=True)
class CSMARExplorationConfig:
    protocol_ref: str = DEFAULT_PROTOCOL_REF
    date_start: str = "2018-01-02"
    date_end: str = "2023-08-07"
    info_daily_ic: bool = True
    min_novelty_stocks: int = 30
    min_novelty_days: int = 20


def _finite_json(value: float | int | None) -> float | int | None:
    if value is None:
        return None
    return value if np.isfinite(value) else None


def _development_regimes(close: pd.DataFrame, labels: pd.DataFrame) -> dict[str, pd.Series]:
    """Deterministic descriptive market regimes; they are never pass/fail gates."""
    market_ret = labels.mean(axis=1, skipna=True)
    close_ret = close.pct_change().mean(axis=1, skipna=True)
    vol = close_ret.rolling(20, min_periods=10).std()
    median = float(vol.dropna().median()) if not vol.dropna().empty else np.nan
    return {
        "bull": market_ret > 0,
        "bear": market_ret <= 0,
        "high_vol": vol >= median if np.isfinite(median) else pd.Series(False, index=vol.index),
        "low_vol": vol < median if np.isfinite(median) else pd.Series(False, index=vol.index),
    }


class CSMARExplorationEvaluator:
    """Callable adapter matching ``langgraph_pilot``'s evaluator contract."""

    def __init__(self, *, config: CSMARExplorationConfig | None = None,
                 accepted_outputs: Mapping[str, pd.DataFrame] | None = None):
        self.config = config or CSMARExplorationConfig()
        self.accepted_outputs = dict(accepted_outputs or {})

    def _load(self) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame, dict]:
        cfg = self.config
        panel = build_multifield_panel("train", end=cfg.date_end).loc[cfg.date_start:cfg.date_end]
        if panel.empty:
            raise ValueError("CSMAR exploration window is empty")
        fields = {
            name: pku_data.load_panel("train", name).loc[cfg.date_start:cfg.date_end]
            for name in ("close", "universe_member", "is_tradable", "flag_limit_up")
        }
        close = fields["close"]
        for name, frame in fields.items():
            if not frame.index.equals(close.index) or not frame.columns.equals(close.columns):
                raise ValueError(f"CSMAR panel misalignment: {name}")
        _, labels = pku_data.development_forward_returns(close, horizon=5)
        labels = labels.reindex_like(close)
        binding = bind_protocol(
            cfg.protocol_ref, universe_id="pku_all_a", universe_type="point_in_time",
            data_source="pku_csmar", date_start=str(close.index.min().date()),
            date_end=str(close.index.max().date()), code_hash=code_hash_live(),
            data_hash=pku_data.batch_data_manifest_hash())
        assert_protocol_binding(binding, stage="prescreen")
        return panel, fields, labels, binding

    def __call__(self, candidate: Mapping[str, Any],
                 hypothesis: Mapping[str, Any]) -> Mapping[str, Any]:
        candidate_id = str(candidate.get("candidate_id") or "")
        expression = str(candidate.get("expression") or "").strip()
        try:
            direction = int(candidate.get("direction", 0))
            if direction not in (-1, 1):
                raise ValueError("direction must be -1 or 1")
            panel, fields, labels, binding = self._load()
            thresholds = prescreen_thresholds_from_binding(binding)
            output = compile_expression(FactorSpec(expression), panel)(panel)
            close = fields["close"]
            output = output.reindex(index=close.index, columns=close.columns)
            output = (output.astype(float) * direction).replace([np.inf, -np.inf], np.nan)
            universe = fields["universe_member"].fillna(False).astype(bool)
            tradable = fields["is_tradable"].fillna(False).astype(bool)
            no_limit_up = fields["flag_limit_up"].eq(0).fillna(False)
            eligible = universe & tradable & no_limit_up & np.isfinite(close)
            scored = output.where(eligible)
            eligible_label = eligible & np.isfinite(labels)
            denominator = int(eligible_label.to_numpy().sum())
            numerator = int((np.isfinite(scored) & eligible_label).to_numpy().sum())
            coverage = float(numerator / denominator) if denominator else np.nan
            min_stocks = int(binding["protocol"]["thresholds"]["min_cross_section_stocks"])
            daily_ic = daily_rank_ic(scored, labels, min_stocks=min_stocks).dropna()
            if len(daily_ic) < int(binding["protocol"]["thresholds"]["min_valid_days"]):
                raise RuntimeError(f"insufficient_valid_days:{len(daily_ic)}")
            mean_ic = float(daily_ic.mean())
            std_ic = float(daily_ic.std(ddof=1))
            icir = float(mean_ic / std_ic) if std_ic > 1e-12 else np.nan
            turnover = turnover_stats(scored, n_top=thresholds.turnover_n_top,
                                      universe_mask=eligible)
            failures: list[str] = []
            if abs(mean_ic) < thresholds.min_abs_rankic:
                failures.append("rank_ic_below_threshold")
            if not np.isfinite(icir) or icir < thresholds.min_icir:
                failures.append("icir_below_threshold")
            if not np.isfinite(coverage) or coverage < thresholds.min_coverage:
                failures.append("coverage_below_threshold")
            if (thresholds.max_turnover is not None and
                    float(turnover["mean_daily_turnover"]) > thresholds.max_turnover):
                failures.append("turnover_above_threshold")

            novelty = novelty_against_library(
                scored, self.accepted_outputs,
                min_common_stocks=self.config.min_novelty_stocks,
                min_common_days=self.config.min_novelty_days)
            behavior = predictive_behavior_profile(
                scored, labels, _development_regimes(close, labels),
                min_common_stocks=min_stocks, min_regime_days=20)
            metrics = {
                "mean_rankic": mean_ic,
                "icir": _finite_json(icir),
                "coverage": _finite_json(coverage),
                "mean_daily_turnover": _finite_json(float(turnover["mean_daily_turnover"])),
                "n_daily_ic": int(len(daily_ic)),
            }
            if self.config.info_daily_ic:
                metrics["daily_rankic"] = {
                    str(k.date()): float(v) for k, v in daily_ic.items()}
            return {
                "schema_version": SCHEMA_VERSION,
                "execution_status": "completed",
                "research_verdict": "passed" if not failures else "rejected",
                "reason_codes": failures,
                "candidate_id": candidate_id,
                "hypothesis_sha256": hypothesis.get("sha256"),
                "expression": expression,
                "direction": direction,
                "protocol_binding": binding,
                "metrics": metrics,
                "diversity": {"output": novelty, "behavior": behavior},
                "behavior_use": "research_navigation_only",
                "claim_boundary": (
                    "Development-sample CSMAR exploration evidence only; not independent "
                    "confirmation, forward evidence, or executable return evidence."),
            }
        except Exception as exc:  # fail closed; no synthetic or alternate source fallback
            return {
                "schema_version": SCHEMA_VERSION,
                "execution_status": "data_or_protocol_error",
                "research_verdict": "insufficient",
                "reason_codes": [f"csmar_fail_closed:{type(exc).__name__}"],
                "error": str(exc)[:500],
                "candidate_id": candidate_id,
                "expression": expression,
                "config": asdict(self.config),
                "fallback_used": False,
                "claim_boundary": "No evaluation was inferred from missing or invalid data.",
            }


__all__ = ["CSMARExplorationConfig", "CSMARExplorationEvaluator", "DEFAULT_PROTOCOL_REF"]
