# -*- coding: utf-8 -*-
"""Three-level factor diversity diagnostics for adaptive exploration.

Expression, output and predictive-behaviour diversity are kept separate.
No diversity result establishes incremental predictive value.
"""
from __future__ import annotations

import ast
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .factor_search.canonicalize import semantic_identity

SCHEMA_VERSION = "factor-diversity/1.0.0"


def _finite_corr(left: np.ndarray, right: np.ndarray) -> float | None:
    mask = np.isfinite(left) & np.isfinite(right)
    if int(mask.sum()) < 2:
        return None
    a, b = left[mask], right[mask]
    if float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
        return 1.0 if np.allclose(a, b, rtol=1e-10, atol=1e-12) else None
    value = float(np.corrcoef(a, b)[0, 1])
    return value if math.isfinite(value) else None


def _operators(expression: str) -> set[str]:
    tree = ast.parse(expression, mode="eval")
    result = {node.func.id for node in ast.walk(tree)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    result |= {type(node.op).__name__ for node in ast.walk(tree)
               if isinstance(node, (ast.BinOp, ast.UnaryOp))}
    return result


def _window_signature(expression: str) -> list[dict[str, Any]]:
    """Return literal rolling/delay windows without claiming semantic equality."""
    tree = ast.parse(expression, mode="eval")
    window_ops = {
        "delay", "ts_mean", "ts_std", "ts_delta", "corr", "ts_sum",
        "ts_max", "ts_min", "ts_quantile", "ts_count", "ema", "ts_rank",
        "idx_max", "idx_min", "resi", "rsquare", "wma", "slp",
    }
    out: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id not in window_ops or len(node.args) < 2:
            continue
        # corr(a,b,w) stores its window in the final argument; the other
        # registered rolling operators use their second argument.
        arg = node.args[-1] if node.func.id == "corr" else node.args[1]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)) \
                and not isinstance(arg.value, bool):
            out.append({"operator": node.func.id, "window": float(arg.value)})
    return sorted(out, key=lambda x: (x["operator"], x["window"]))


def expression_similarity(left: str, right: str) -> dict[str, Any]:
    """Compare semantic identities and operator-set overlap."""
    li, ri = semantic_identity(left), semantic_identity(right)
    lo, ro = _operators(left), _operators(right)
    union = lo | ro
    jaccard = len(lo & ro) / len(union) if union else 1.0
    rank_order = li["rank_semantic_hash"] == ri["rank_semantic_hash"]
    lw, rw = _window_signature(left), _window_signature(right)
    same_ops = [x["operator"] for x in lw] == [x["operator"] for x in rw]
    distances = ([abs(float(a["window"]) - float(b["window"]))
                  for a, b in zip(lw, rw)] if same_ops and len(lw) == len(rw) else [])
    near_window = bool(distances and max(distances) <= 1.0 and max(distances) > 0.0)
    return {
        "schema_version": SCHEMA_VERSION,
        "exact_duplicate": li["exact_hash"] == ri["exact_hash"],
        "algebraic_duplicate": li["algebraic_hash"] == ri["algebraic_hash"],
        "rank_order_duplicate": rank_order,
        "relative_rank_orientation": (
            int(li["rank_semantic_orientation"])
            * int(ri["rank_semantic_orientation"]) if rank_order else None),
        "operator_jaccard": float(jaccard),
        "operator_novelty": float(1.0 - jaccard),
        "left_operators": sorted(lo), "right_operators": sorted(ro),
        "left_windows": lw, "right_windows": rw,
        "window_distance_linf": max(distances) if distances else None,
        "window_neighbour": near_window,
        "claim_boundary": (
            "Formula diversity only; different syntax does not prove different "
            "information or predictive value."),
    }


def daily_cross_section_similarity(
    left: pd.DataFrame, right: pd.DataFrame, *,
    min_common_stocks: int = 30, min_common_days: int = 20,
) -> dict[str, Any]:
    """Compute mean absolute daily cross-sectional raw and rank correlations."""
    if min_common_stocks < 3 or min_common_days < 1:
        raise ValueError("minimum coverage thresholds are invalid")
    if not isinstance(left, pd.DataFrame) or not isinstance(right, pd.DataFrame):
        raise TypeError("factor outputs must be DataFrames")
    dates = left.index.intersection(right.index, sort=False)
    codes = left.columns.intersection(right.columns, sort=False)
    a = left.loc[dates, codes].to_numpy(dtype=float)
    b = right.loc[dates, codes].to_numpy(dtype=float)
    common = np.isfinite(a) & np.isfinite(b)
    n = common.sum(axis=1).astype(int)

    def row_corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        xx = np.where(common, x, 0.0)
        yy = np.where(common, y, 0.0)
        nn = n.astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            sx, sy = xx.sum(axis=1), yy.sum(axis=1)
            cov = (xx * yy).sum(axis=1) - sx * sy / nn
            vx = (xx * xx).sum(axis=1) - sx * sx / nn
            vy = (yy * yy).sum(axis=1) - sy * sy / nn
            result = cov / np.sqrt(vx * vy)
        result[(n < min_common_stocks) | (vx <= 1e-12) | (vy <= 1e-12)] = np.nan
        return result

    raw_values = row_corr(a, b)
    ar = pd.DataFrame(np.where(common, a, np.nan)).rank(
        axis=1, method="average").to_numpy(dtype=float)
    br = pd.DataFrame(np.where(common, b, np.nan)).rank(
        axis=1, method="average").to_numpy(dtype=float)
    rank_values = row_corr(ar, br)
    rows: list[dict[str, Any]] = []
    for i, date in enumerate(dates):
        raw = float(raw_values[i]) if np.isfinite(raw_values[i]) else None
        rank = float(rank_values[i]) if np.isfinite(rank_values[i]) else None
        if raw is None and rank is None:
            continue
        rows.append({"date": str(date), "n_common": int(n[i]),
                     "pearson": raw, "rank_corr": rank})
    raw_abs = [abs(float(x["pearson"])) for x in rows if x["pearson"] is not None]
    rank_abs = [abs(float(x["rank_corr"])) for x in rows
                if x["rank_corr"] is not None]
    enough = len(rank_abs) >= min_common_days
    similarity = float(np.mean(rank_abs)) if enough else None
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "computed" if enough else "insufficient",
        "n_common_dates": len(rows), "n_rank_dates": len(rank_abs),
        "min_common_stocks": int(min_common_stocks),
        "min_common_days": int(min_common_days),
        "mean_abs_cross_section_rank_corr": similarity,
        "mean_abs_cross_section_pearson": (
            float(np.mean(raw_abs)) if len(raw_abs) >= min_common_days else None),
        "novelty": None if similarity is None else float(1.0 - similarity),
        "daily": rows,
        "claim_boundary": (
            "Similarity is measured only on the declared sample. Low correlation "
            "is not proof of incremental predictive value."),
    }


def novelty_against_library(
    candidate: pd.DataFrame, accepted: Mapping[str, pd.DataFrame], *,
    min_common_stocks: int = 30, min_common_days: int = 20,
) -> dict[str, Any]:
    """Novelty is one minus the largest eligible absolute rank similarity."""
    if not accepted:
        return {"schema_version": SCHEMA_VERSION, "status": "insufficient",
                "novelty": None, "max_similarity": None,
                "nearest_factor_id": None, "n_references": 0,
                "n_comparable": 0, "comparisons": [],
                "claim_boundary": "Empty incumbent library; relative novelty is undefined."}
    comparisons = []
    for factor_id in sorted(accepted):
        result = daily_cross_section_similarity(
            candidate, accepted[factor_id],
            min_common_stocks=min_common_stocks,
            min_common_days=min_common_days)
        comparisons.append({"factor_id": str(factor_id), **result})
    usable = [x for x in comparisons if x["status"] == "computed"]
    if not usable:
        return {"schema_version": SCHEMA_VERSION, "status": "insufficient",
                "novelty": None, "max_similarity": None,
                "nearest_factor_id": None, "n_references": len(accepted),
                "n_comparable": 0, "comparisons": comparisons,
                "claim_boundary": "No incumbent had enough common observations."}
    nearest = max(usable, key=lambda x: float(
        x["mean_abs_cross_section_rank_corr"]))
    maximum = float(nearest["mean_abs_cross_section_rank_corr"])
    return {"schema_version": SCHEMA_VERSION, "status": "computed",
            "novelty": float(1.0 - maximum), "max_similarity": maximum,
            "nearest_factor_id": nearest["factor_id"],
            "n_references": len(accepted), "n_comparable": len(usable),
            "comparisons": comparisons,
            "claim_boundary": (
                "Novelty describes ranking difference on this sample; it is not "
                "an incremental-alpha test.")}


def predictive_behavior_profile(
    factor: pd.DataFrame, forward_returns: pd.DataFrame,
    regimes: Mapping[str, pd.Series], *, min_common_stocks: int = 30,
    min_regime_days: int = 20,
) -> dict[str, Any]:
    """Build B(f) from daily cross-sectional rank IC in declared regimes."""
    dates = factor.index.intersection(forward_returns.index, sort=False)
    codes = factor.columns.intersection(forward_returns.columns, sort=False)
    from .prescreen import daily_rank_ic
    daily_series = daily_rank_ic(
        factor.reindex(index=dates, columns=codes),
        forward_returns.reindex(index=dates, columns=codes),
        min_stocks=min_common_stocks).dropna()
    daily = {str(date): float(value) for date, value in daily_series.items()}
    components: dict[str, dict[str, Any]] = {}
    for name in sorted(regimes):
        mask = regimes[name].reindex(dates).fillna(False).astype(bool)
        selected = {str(date) for date, flag in mask.items() if bool(flag)}
        values = [value for date, value in daily.items() if date in selected]
        enough = len(values) >= min_regime_days
        components[str(name)] = {
            "status": "computed" if enough else "insufficient",
            "mean_rank_ic": float(np.mean(values)) if enough else None,
            "n_days": len(values), "min_days": int(min_regime_days),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "status": ("computed" if components and all(
            x["status"] == "computed" for x in components.values())
            else "insufficient"),
        "components": components, "n_daily_ic": len(daily),
        "min_common_stocks": int(min_common_stocks),
        "claim_boundary": (
            "Regime IC differences are descriptive and require adequate samples; "
            "they do not establish regime-specific efficacy."),
    }


def compare_behavior_profiles(left: Mapping[str, Any],
                              right: Mapping[str, Any], *,
                              min_common_regimes: int = 2) -> dict[str, Any]:
    """Compare B(f) vectors over adequately observed common regimes."""
    lc, rc = left.get("components", {}), right.get("components", {})
    common = sorted(k for k in set(lc) & set(rc)
                    if lc[k].get("status") == rc[k].get("status") == "computed")
    if len(common) < min_common_regimes:
        return {"schema_version": SCHEMA_VERSION, "status": "insufficient",
                "common_regimes": common, "cosine_similarity": None,
                "euclidean_distance": None}
    a = np.asarray([lc[k]["mean_rank_ic"] for k in common], dtype=float)
    b = np.asarray([rc[k]["mean_rank_ic"] for k in common], dtype=float)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return {"schema_version": SCHEMA_VERSION, "status": "computed",
            "common_regimes": common,
            "cosine_similarity": None if denom <= 1e-15 else float(np.dot(a, b) / denom),
            "euclidean_distance": float(np.linalg.norm(a - b)),
            "claim_boundary": (
                "Behaviour-vector distance is descriptive, not proof of complementarity.")}


def predictive_behavior_group_profile(
    factor: pd.DataFrame, forward_returns: pd.DataFrame,
    groups: Mapping[str, pd.DataFrame], *, min_common_stocks: int = 30,
    min_group_days: int = 20, block_length: int = 5,
    bootstrap_draws: int = 500, seed: int = 20261023,
) -> dict[str, Any]:
    """Cell-level group IC profile with block-bootstrap p-values and BH-FDR."""
    dates = factor.index.intersection(forward_returns.index, sort=False)
    codes = factor.columns.intersection(forward_returns.columns, sort=False)
    rng = np.random.default_rng(seed)
    components: dict[str, dict[str, Any]] = {}
    for name in sorted(groups):
        mask = groups[name].reindex(index=dates, columns=codes, fill_value=False)
        # Reuse the vectorized, pairwise-NaN-safe implementation used by the
        # unified factor evaluator; this also keeps group and overall IC
        # semantics identical.
        from .prescreen import daily_rank_ic
        daily = daily_rank_ic(
            factor.reindex(index=dates, columns=codes).where(mask),
            forward_returns.reindex(index=dates, columns=codes),
            min_stocks=min_common_stocks).dropna().astype(float).tolist()
        enough = len(daily) >= min_group_days
        pvalue = None
        if enough and len(daily) >= block_length * 3:
            values = np.asarray(daily, dtype=float)
            observed = abs(float(values.mean()))
            centered = values - values.mean()
            starts = np.arange(0, len(values) - block_length + 1)
            null_means = []
            for _ in range(bootstrap_draws):
                sample: list[float] = []
                while len(sample) < len(values):
                    pos = int(rng.choice(starts))
                    sample.extend(centered[pos:pos + block_length])
                null_means.append(abs(float(np.mean(sample[:len(values)]))))
            pvalue = float((1 + sum(x >= observed for x in null_means)) /
                           (bootstrap_draws + 1))
        components[str(name)] = {
            "status": "computed" if enough else "insufficient",
            "mean_rank_ic": float(np.mean(daily)) if enough else None,
            "n_days": len(daily), "min_days": int(min_group_days),
            "block_bootstrap_pvalue": pvalue, "bh_fdr_qvalue": None,
        }
    eligible = [(name, row["block_bootstrap_pvalue"])
                for name, row in components.items()
                if row["block_bootstrap_pvalue"] is not None]
    if eligible:
        ordered = sorted(eligible, key=lambda x: float(x[1]))
        m = len(ordered)
        adjusted = [min(1.0, float(p) * m / (i + 1))
                    for i, (_, p) in enumerate(ordered)]
        for i in range(m - 2, -1, -1):
            adjusted[i] = min(adjusted[i], adjusted[i + 1])
        for (name, _), q in zip(ordered, adjusted):
            components[name]["bh_fdr_qvalue"] = float(q)
    return {
        "schema_version": SCHEMA_VERSION,
        "status": ("computed" if components and all(
            row["status"] == "computed" for row in components.values()) else "insufficient"),
        "components": components,
        "multiplicity": {"method": "BH-FDR", "family_size": len(eligible),
                         "raw_test": "centered moving-block bootstrap"},
        "claim_boundary": (
            "Group profiles guide exploration only. A subgroup q-value does not establish "
            "environmental complementarity or independent predictive value."),
    }


__all__ = ["SCHEMA_VERSION", "compare_behavior_profiles",
           "daily_cross_section_similarity", "expression_similarity",
           "novelty_against_library", "predictive_behavior_group_profile",
           "predictive_behavior_profile"]
