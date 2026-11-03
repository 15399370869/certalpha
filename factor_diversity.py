# -*- coding: utf-8 -*-
"""Versioned factor-diversity diagnostics for adaptive *exploration*.

The module separates three questions:

1. expression diversity: are formula identities/operator families different?
2. output diversity: do two factors produce different daily cross-sectional ranks?
3. predictive-behaviour diversity: do their rank IC profiles differ by regime?

None of the three establishes incremental predictive value.  That requires a
frozen, independently evaluated comparison against an incumbent model.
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
    names = {
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    names |= {type(node.op).__name__ for node in ast.walk(tree)
              if isinstance(node, (ast.BinOp, ast.UnaryOp))}
    return names


def expression_similarity(left: str, right: str) -> dict[str, Any]:
    """Compare immutable semantic identities and operator-set overlap."""
    li, ri = semantic_identity(left), semantic_identity(right)
    lo, ro = _operators(left), _operators(right)
    union = lo | ro
    jaccard = len(lo & ro) / len(union) if union else 1.0
    exact = li["exact_hash"] == ri["exact_hash"]
    algebraic = li["algebraic_hash"] == ri["algebraic_hash"]
    rank_order = li["rank_semantic_hash"] == ri["rank_semantic_hash"]
    return {
        "schema_version": SCHEMA_VERSION,
        "exact_duplicate": bool(exact),
        "algebraic_duplicate": bool(algebraic),
        "rank_order_duplicate": bool(rank_order),
        "relative_rank_orientation": (
            int(li["rank_semantic_orientation"])
            * int(ri["rank_semantic_orientation"]) if rank_order else None),
        "operator_jaccard": float(jaccard),
        "operator_novelty": float(1.0 - jaccard),
        "left_operators": sorted(lo),
        "right_operators": sorted(ro),
        "claim_boundary": (
            "Formula/operator diversity only; different syntax does not prove "
            "different information or predictive value."),
    }


def daily_cross_section_similarity(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    min_common_stocks: int = 30,
    min_common_days: int = 20,
) -> dict[str, Any]:
    """Average absolute daily cross-sectional Pearson and rank correlations.

    The primary similarity is the rank correlation because CertAlpha consumes
    factors mainly as cross-sectional rankings.  Every eligible date is kept in
    ``daily`` so the aggregate is reproducible and cannot hide sparse coverage.
    """
    if min_common_stocks < 3 or min_common_days < 1:
        raise ValueError("minimum coverage thresholds are invalid")
    if not isinstance(left, pd.DataFrame) or not isinstance(right, pd.DataFrame):
        raise TypeError("factor outputs must be DataFrames")
    dates = left.index.intersection(right.index, sort=False)
    codes = left.columns.intersection(right.columns, sort=False)
    rows: list[dict[str, Any]] = []
    for date in dates:
        a = left.loc[date, codes].to_numpy(dtype=float)
        b = right.loc[date, codes].to_numpy(dtype=float)
        common = np.isfinite(a) & np.isfinite(b)
        n = int(common.sum())
        if n < min_common_stocks:
            continue
        raw = _finite_corr(a[common], b[common])
        ar = pd.Series(a[common]).rank(method="average").to_numpy(dtype=float)
        br = pd.Series(b[common]).rank(method="average").to_numpy(dtype=float)
        rank = _finite_corr(ar, br)
        if raw is None and rank is None:
            continue
        rows.append({
            "date": str(date), "n_common": n,
            "pearson": raw, "rank_corr": rank,
        })
    rank_abs = [abs(float(x["rank_corr"])) for x in rows
                if x["rank_corr"] is not None]
    raw_abs = [abs(float(x["pearson"])) for x in rows
               if x["pearson"] is not None]
    enough = len(rank_abs) >= min_common_days
    similarity = float(np.mean(rank_abs)) if enough else None
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "computed" if enough else "insufficient",
        "n_common_dates": len(rows),
        "n_rank_dates": len(rank_abs),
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
    candidate: pd.DataFrame,
    accepted: Mapping[str, pd.DataFrame],
    *,
    min_common_stocks: int = 30,
    min_common_days: int = 20,
) -> dict[str, Any]:
    """Novelty = 1 - maximum eligible mean absolute rank correlation."""
    if not accepted:
        return {
            "schema_version": SCHEMA_VERSION, "status": "computed",
            "novelty": 1.0, "max_similarity": 0.0, "nearest_factor_id": None,
            "n_references": 0, "n_comparable": 0, "comparisons": [],
            "claim_boundary": "Empty incumbent library; novelty is defined as 1.",
        }
    comparisons = []
    for factor_id in sorted(accepted):
        result = daily_cross_section_similarity(
            candidate, accepted[factor_id],
            min_common_stocks=min_common_stocks,
            min_common_days=min_common_days)
        comparisons.append({"factor_id": str(factor_id), **result})
    usable = [x for x in comparisons if x["status"] == "computed"]
    if not usable:
        return {
            "schema_version": SCHEMA_VERSION, "status": "insufficient",
            "novelty": None, "max_similarity": None, "nearest_factor_id": None,
            "n_references": len(accepted), "n_comparable": 0,
            "comparisons": comparisons,
            "claim_boundary": "No incumbent had enough common dates and stocks.",
        }
    nearest = max(usable, key=lambda x: float(
        x["mean_abs_cross_section_rank_corr"]))
    maximum = float(nearest["mean_abs_cross_section_rank_corr"])
    return {
        "schema_version": SCHEMA_VERSION, "status": "computed",
        "novelty": float(1.0 - maximum), "max_similarity": maximum,
        "nearest_factor_id": nearest["factor_id"],
        "n_references": len(accepted), "n_comparable": len(usable),
        "comparisons": comparisons,
        "claim_boundary": (
            "Novelty describes cross-sectional ranking difference on this sample; "
            "it is not an incremental-alpha test."),
    }


def predictive_behavior_profile(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    regimes: Mapping[str, pd.Series],
    *,
    min_common_stocks: int = 30,
    min_regime_days: int = 20,
) -> dict[str, Any]:
    """Build B(f) from daily cross-sectional rank IC in declared regimes."""
    dates = factor.index.intersection(forward_returns.index, sort=False)
    codes = factor.columns.intersection(forward_returns.columns, sort=False)
    daily: dict[str, float] = {}
    for date in dates:
        a = factor.loc[date, codes].to_numpy(dtype=float)
        b = forward_returns.loc[date, codes].to_numpy(dtype=float)
        common = np.isfinite(a) & np.isfinite(b)
        if int(common.sum()) < min_common_stocks:
            continue
        ar = pd.Series(a[common]).rank(method="average").to_numpy(dtype=float)
        br = pd.Series(b[common]).rank(method="average").to_numpy(dtype=float)
        corr = _finite_corr(ar, br)
        if corr is not None:
            daily[str(date)] = corr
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
        "components": components,
        "n_daily_ic": len(daily),
        "min_common_stocks": int(min_common_stocks),
        "claim_boundary": (
            "Regime IC differences are descriptive and require adequate samples; "
            "they do not establish regime-specific efficacy."),
    }


def compare_behavior_profiles(left: Mapping[str, Any],
                              right: Mapping[str, Any], *,
                              min_common_regimes: int = 2) -> dict[str, Any]:
    """Compare B(f) vectors without turning the distance into an efficacy claim."""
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
    cosine = None if denom <= 1e-15 else float(np.dot(a, b) / denom)
    return {
        "schema_version": SCHEMA_VERSION, "status": "computed",
        "common_regimes": common, "cosine_similarity": cosine,
        "euclidean_distance": float(np.linalg.norm(a - b)),
        "claim_boundary": "Behaviour-vector distance is descriptive, not proof of complementarity.",
    }


__all__ = [
    "SCHEMA_VERSION", "compare_behavior_profiles",
    "daily_cross_section_similarity", "expression_similarity",
    "novelty_against_library", "predictive_behavior_profile",
]
