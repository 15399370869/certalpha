"""PKU mine-only adapter for the two-stage development experiment.

The registered select and outer windows are never used here.  Both views are
strict subsets of the existing mine window, separated by a trading-session
embargo.  This is a new exploratory protocol, not a change to frozen v2.
"""
from __future__ import annotations

import copy
import hashlib
import math

import numpy as np
import pandas as pd

from certalpha import pku_factor_runtime as tf
from certalpha.orchestrator import compile_expression

from .failure_aware import structural_features
from .reward import gates_mine, mine_reward, stability
from .static_checks import build_probe_context, certify


def _finite(value):
    try:
        out = float(value)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def _block_mean_draw(values: np.ndarray, rng: np.random.Generator,
                     block: int) -> float:
    n = len(values)
    starts = rng.integers(0, n, size=math.ceil(n / block))
    sample = np.concatenate([values[(s + np.arange(block)) % n]
                             for s in starts])[:n]
    return float(sample.mean())


def _credible_decay(train_daily: dict, validation_daily: dict,
                    expression: str, *, draws: int = 400) -> dict:
    """Independent-window moving-block CI; never use an outer/holdout label."""
    train = np.asarray([float(x) for x in train_daily.values()], dtype=float)
    validation = np.asarray([float(x) for x in validation_daily.values()], dtype=float)
    train, validation = train[np.isfinite(train)], validation[np.isfinite(validation)]
    if len(train) < 30 or len(validation) < 30:
        return {"observed": False, "reason": "insufficient_daily_ic"}
    seed = int.from_bytes(hashlib.sha256(expression.encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    gaps = np.asarray([
        _block_mean_draw(train, rng, 10)
        - _block_mean_draw(validation, rng, 10)
        for _ in range(draws)])
    lower, upper = np.quantile(gaps, [0.025, 0.975])
    monthly = np.array_split(validation, 3)
    weaker_blocks = sum(float(block.mean()) < float(train.mean())
                        for block in monthly)
    flagged = (float(train.mean()) > 0 and lower > 0
               and weaker_blocks >= 2)
    return {"observed": True, "gap": float(train.mean() - validation.mean()),
            "ci95": [float(lower), float(upper)],
            "weaker_validation_blocks": weaker_blocks,
            "inner_validation_decay": bool(flagged),
            "bootstrap_draws": draws, "block_sessions": 10}


class MineOnlyFoldContext:
    """FEv-compatible mine context with no select/outer attributes or labels."""

    def __init__(self, fev, fold: int, close, lim, y5, valid, tradable,
                 panel, vol_ter, *, reference_expressions: tuple[str, ...]):
        train_end = pd.Timestamp(fev.TRAIN_END[fold])
        train_positions = np.flatnonzero(y5.index <= train_end)
        n_mine = int(0.6 * len(train_positions)) - int(fev.EMB)
        if n_mine < 100:
            raise ValueError("insufficient mine sessions")
        mine_end = y5.index[train_positions[n_mine - 1]]
        self.k = fold
        self.close = close.loc[:mine_end]
        self.lim = lim.loc[:mine_end]
        self.y5 = y5.loc[:mine_end]
        self.valid = valid.loc[:mine_end]
        self.tradable = tradable.loc[:mine_end]
        self.panel = panel.loc[:mine_end]
        self.vol_ter = vol_ter.loc[:mine_end]
        self.idx = self.y5.index
        self.mine_eval = np.arange(len(self.idx))
        self.s0, self.s1 = self.idx[0], self.idx[-1]
        self.in_mine = np.ones(len(self.idx), dtype=bool)
        self.mine_mask2d = self.valid.to_numpy(dtype=bool)
        self.y_mine = self.y5.where(self.mine_mask2d)
        self.trad_mine = self.tradable
        self.y_mine_slice = self.y5
        self.incumbents = [(expr, 1) for expr in reference_expressions]
        self._values: dict[str, pd.DataFrame] = {}

    def values(self, expression: str) -> pd.DataFrame:
        if expression not in self._values:
            factor = compile_expression(tf._Spec(expression), self.panel)(self.panel)
            if isinstance(factor, pd.Series):
                factor = factor.to_frame()
            factor = factor.reindex(index=self.idx, columns=self.close.columns)
            self._values[expression] = factor.where(
                np.isfinite(factor.to_numpy(copy=False))).astype(np.float32)
        return self._values[expression]

    def incumbent_values(self, expression: str) -> pd.DataFrame:
        return self.values(expression)


class PKUDevelopmentAdapter:
    """Expose common legality, cheap, strict trust, and full callbacks."""

    def __init__(self, fc, factor_evaluate_module, *, data_hash: str,
                 embargo_sessions: int = 5, cheap_fraction: float = 0.6):
        if not 0.2 <= cheap_fraction <= 0.8 or embargo_sessions < 5:
            raise ValueError("invalid mine split or insufficient label embargo")
        self.fc = fc
        self.fe = factor_evaluate_module
        positions = np.asarray(fc.mine_eval, dtype=int)
        boundary = int(len(positions) * cheap_fraction)
        cheap_positions = positions[:boundary]
        full_positions = positions[boundary + embargo_sessions:]
        if len(cheap_positions) < 30 or len(full_positions) < 30:
            raise ValueError("mine window too short for independent inner validation")
        if cheap_positions[-1] + embargo_sessions >= full_positions[0]:
            raise ValueError("mine split lacks a trading-session embargo")
        self.cheap_view = self._view(cheap_positions)
        self.full_view = self._view(full_positions)
        self.probe = build_probe_context(fc.panel, fc.idx, fc.s1, data_hash)
        self._train_daily: dict[str, dict] = {}
        self.window_manifest = {
            "cheap_start": str(fc.idx[cheap_positions[0]].date()),
            "cheap_end": str(fc.idx[cheap_positions[-1]].date()),
            "inner_start": str(fc.idx[full_positions[0]].date()),
            "inner_end": str(fc.idx[full_positions[-1]].date()),
            "embargo_sessions": embargo_sessions,
            "cheap_n_sessions": len(cheap_positions),
            "inner_n_sessions": len(full_positions),
            "registered_select_untouched": True,
            "outer_and_final_untouched": True,
        }

    def _view(self, positions):
        view = copy.copy(self.fc)
        view.mine_eval = positions
        view.in_mine = np.zeros(len(self.fc.idx), dtype=bool)
        view.in_mine[positions] = True
        view.mine_mask2d = self.fc.valid.to_numpy() & view.in_mine[:, None]
        view.y_mine = self.fc.y5.where(view.mine_mask2d)
        view.s0, view.s1 = self.fc.idx[positions[0]], self.fc.idx[positions[-1]]
        view.trad_mine = self.fc.tradable.loc[view.s0:view.s1]
        view.y_mine_slice = self.fc.y5.loc[view.s0:view.s1]
        return view

    def minimum_legality(self, expression: str, params: dict) -> dict:
        cert = certify(expression, self.probe)
        masks_aligned = (self.fc.valid.shape == self.fc.y5.shape
                         and self.fc.valid.index.equals(self.fc.y5.index)
                         and self.fc.valid.columns.equals(self.fc.y5.columns)
                         and bool(np.any(self.cheap_view.mine_mask2d)))
        if cert.get("ok") and masks_aligned:
            values = self.fc.values(expression).to_numpy(copy=False)
            data_valid = bool(np.isfinite(values[self.cheap_view.mine_mask2d]).any())
        else:
            data_valid = False
        return {"time_valid": bool(cert.get("ok")),
                "data_valid": data_valid,
                "mask_valid": masks_aligned,
                "reason": None if cert.get("ok") and masks_aligned
                else str(cert.get("verdict") or "invalid_masks")}

    def cheap_evaluate(self, expression: str, params: dict) -> dict:
        metrics = self.fe.evaluate(self.cheap_view, expression,
                                   int(params["direction"]), "mine", want_daily=True)
        daily = metrics.pop("ic_daily", {})
        self._train_daily[expression] = daily
        stab = stability(_finite(metrics.get("pos_month_share")) or 0.0,
                         _finite(metrics.get("worst_month_ic")) or 0.0,
                         _finite(metrics.get("state_consistency")) or 0.0)
        cheap = {"train_ic": metrics.get("ic_mean"),
                 "train_icir": metrics.get("icir"),
                 "train_turnover": metrics.get("turnover"),
                 "train_coverage": metrics.get("coverage"),
                 "train_stability": stab,
                 "novelty": metrics.get("novelty")}
        ic = _finite(metrics.get("ic_mean"))
        icir = _finite(metrics.get("icir"))
        novelty = _finite(metrics.get("novelty"))
        turnover = _finite(metrics.get("turnover"))
        reward = (mine_reward(ic, icir, stab, novelty, turnover,
                              int(structural_features(expression)["call_count"]), 0.0)
                  if all(v is not None for v in (ic, icir, novelty, turnover))
                  else None)
        return {"segment": "cheap_development", "cheap_metrics": cheap,
                "metrics": metrics, "reward": reward,
                "estimated_full_cost_s": max(1.0,
                    structural_features(expression)["node_count"] / 10.0)}

    def strict_trust_gate(self, cheap: dict) -> tuple[bool, str | None]:
        m = cheap["metrics"]
        values = [m.get("coverage"), m.get("ic_mean"), m.get("icir"),
                  m.get("turnover"), cheap["cheap_metrics"].get("train_stability")]
        if any(_finite(x) is None for x in values):
            return False, "nonfinite_strict_trust_metric"
        passed, reasons = gates_mine(
            True, float(m["coverage"]), int(m["n_days"]),
            float(m["ic_mean"]), float(m["icir"]),
            float(m["turnover"]),
            float(cheap["cheap_metrics"]["train_stability"]))
        return bool(passed), ";".join(reasons) or None

    def full_evaluate(self, expression: str, params: dict) -> dict:
        metrics = self.fe.evaluate(self.full_view, expression,
                                   int(params["direction"]), "mine", want_daily=True)
        daily = metrics.pop("ic_daily", {})
        decay = _credible_decay(self._train_daily.get(expression, {}),
                                daily, expression)
        stab = stability(_finite(metrics.get("pos_month_share")) or 0.0,
                         _finite(metrics.get("worst_month_ic")) or 0.0,
                         _finite(metrics.get("state_consistency")) or 0.0)
        vals = [metrics.get("coverage"), metrics.get("ic_mean"),
                metrics.get("icir"), metrics.get("turnover")]
        if any(_finite(v) is None for v in vals):
            passed, reasons = False, ["nonfinite_inner_metric"]
        else:
            passed, reasons = gates_mine(
                True, float(metrics["coverage"]), int(metrics["n_days"]),
                float(metrics["ic_mean"]), float(metrics["icir"]),
                float(metrics["turnover"]), float(stab))
        metrics["stability"] = stab
        metrics["inner_validation_decay"] = decay.get("inner_validation_decay", False)
        metrics["decay_evidence"] = decay
        return {"segment": "inner_development",
                "full_validation_passed": bool(passed),
                "rejection_reason": ";".join(reasons) or None,
                "metrics": metrics}
