# -*- coding: utf-8 -*-
"""Three-layer factor de-duplication.

Layer 1 is the immutable historical AST identity.  Layer 2 adds conservative
algebraic and rank-order equivalence.  Layer 3 compares behaviour on one fixed,
versioned sample.  Behavioural similarity is evidence of redundancy, never a
claim of mathematical equality.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from .canonicalize import semantic_identity

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def behavior_sample_sha256(index: Iterable[Any], columns: Iterable[Any],
                           *, data_version: str) -> str:
    """Bind an ordered frozen sample to its labels and upstream data version."""
    payload = {
        "schema": "behavior-sample-v1",
        "data_version": str(data_version),
        "index": [str(x) for x in index],
        "columns": [str(x) for x in columns],
    }
    return hashlib.sha256(json.dumps(
        payload, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class BehaviorThresholds:
    min_common: int = 500
    output_abs_corr: float = 0.995
    rank_abs_corr: float = 0.995
    top_k_overlap: float = 0.90
    observed_mask_jaccard: float = 0.99

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "BehaviorThresholds":
        return cls(**{key: values[key] for key in cls.__dataclass_fields__
                      if key in values})


@dataclass(frozen=True)
class BehaviorFingerprint:
    candidate_id: str
    sample_id: str
    sample_sha256: str
    data_version: str
    index: tuple[str, ...]
    columns: tuple[str, ...]
    values: np.ndarray
    observed: np.ndarray
    ranks: np.ndarray

    @classmethod
    def from_frame(cls, candidate_id: str, frame: pd.DataFrame, *,
                   sample_id: str, sample_sha256: str,
                   data_version: str) -> "BehaviorFingerprint":
        if not str(candidate_id).strip():
            raise ValueError("candidate_id is required")
        if not str(sample_id).strip():
            raise ValueError("sample_id is required")
        if not _HEX64.fullmatch(str(sample_sha256)):
            raise ValueError("sample_sha256 must be 64 lowercase hex")
        if not str(data_version).strip():
            raise ValueError("data_version is required")
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError("behaviour output must be a non-empty DataFrame")
        if frame.index.has_duplicates or frame.columns.has_duplicates:
            raise ValueError("behaviour output labels must be unique")
        recomputed = behavior_sample_sha256(
            frame.index, frame.columns, data_version=str(data_version))
        if recomputed != str(sample_sha256):
            raise ValueError("sample_sha256 does not match frame labels and data_version")
        values = frame.to_numpy(dtype=float, copy=True)
        values[~np.isfinite(values)] = np.nan
        observed = np.isfinite(values)
        rank_frame = pd.DataFrame(values).rank(axis=1, method="average", pct=True)
        ranks = rank_frame.to_numpy(dtype=float)
        values.setflags(write=False)
        observed.setflags(write=False)
        ranks.setflags(write=False)
        return cls(
            candidate_id=str(candidate_id), sample_id=str(sample_id),
            sample_sha256=str(sample_sha256),
            data_version=str(data_version),
            index=tuple(map(str, frame.index)),
            columns=tuple(map(str, frame.columns)), values=values,
            observed=observed, ranks=ranks,
        )

    def audit_summary(self) -> dict[str, Any]:
        return {
            "schema_version": "behavior-fingerprint-v1",
            "candidate_id": self.candidate_id,
            "sample_id": self.sample_id,
            "sample_sha256": self.sample_sha256,
            "data_version": self.data_version,
            "shape": [int(self.values.shape[0]), int(self.values.shape[1])],
            "n_observed": int(self.observed.sum()),
            "missing_rate": round(1.0 - float(self.observed.mean()), 8),
        }


def _corr(left: np.ndarray, right: np.ndarray, common: np.ndarray) -> float | None:
    if int(common.sum()) < 2:
        return None
    a, b = left[common], right[common]
    if float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
        return 1.0 if np.allclose(a, b, rtol=1e-10, atol=1e-12) else None
    value = float(np.corrcoef(a, b)[0, 1])
    return value if math.isfinite(value) else None


def _top_k_overlap(candidate: BehaviorFingerprint,
                   reference: BehaviorFingerprint, top_k: int,
                   orientation: int) -> tuple[float | None, int]:
    overlaps: list[float] = []
    for row in range(candidate.values.shape[0]):
        common = candidate.observed[row] & reference.observed[row]
        positions = np.flatnonzero(common)
        k = min(int(top_k), len(positions))
        if k <= 0:
            continue
        cand_values = candidate.values[row, positions]
        ref_values = reference.values[row, positions]
        cand_top = set(positions[np.argsort(cand_values, kind="stable")[-k:]])
        if orientation >= 0:
            ref_pick = set(positions[np.argsort(ref_values, kind="stable")[-k:]])
        else:
            ref_pick = set(positions[np.argsort(ref_values, kind="stable")[:k]])
        overlaps.append(len(cand_top & ref_pick) / float(k))
    return ((float(np.mean(overlaps)) if overlaps else None), len(overlaps))


def compare_behavior(candidate: BehaviorFingerprint,
                     reference: BehaviorFingerprint, *, top_k: int,
                     thresholds: BehaviorThresholds) -> dict[str, Any]:
    if (candidate.sample_id != reference.sample_id
            or candidate.sample_sha256 != reference.sample_sha256
            or candidate.data_version != reference.data_version
            or candidate.index != reference.index
            or candidate.columns != reference.columns):
        raise ValueError("behaviour fingerprints are not bound to the same frozen sample")
    common = candidate.observed & reference.observed
    n_common = int(common.sum())
    union = candidate.observed | reference.observed
    mask_jaccard = (float((candidate.observed & reference.observed).sum()) /
                    float(union.sum())) if union.any() else 1.0
    mask_agreement = float(np.mean(candidate.observed == reference.observed))
    output_corr = _corr(candidate.values, reference.values, common)
    rank_common = np.isfinite(candidate.ranks) & np.isfinite(reference.ranks)
    rank_corr = _corr(candidate.ranks, reference.ranks, rank_common)
    basis = rank_corr if rank_corr is not None else output_corr
    orientation = -1 if basis is not None and basis < 0 else 1
    overlap, overlap_days = _top_k_overlap(
        candidate, reference, top_k, orientation)
    duplicate = bool(
        n_common >= thresholds.min_common
        and output_corr is not None
        and abs(output_corr) >= thresholds.output_abs_corr
        and rank_corr is not None
        and abs(rank_corr) >= thresholds.rank_abs_corr
        and overlap is not None and overlap >= thresholds.top_k_overlap
        and mask_jaccard >= thresholds.observed_mask_jaccard
    )
    return {
        "duplicate": duplicate,
        "orientation": orientation,
        "n_common": n_common,
        "output_corr": output_corr,
        "output_abs_corr": None if output_corr is None else abs(output_corr),
        "rank_corr": rank_corr,
        "rank_abs_corr": None if rank_corr is None else abs(rank_corr),
        "top_k_overlap": overlap,
        "top_k_overlap_days": overlap_days,
        "observed_mask_jaccard": mask_jaccard,
        "observed_mask_agreement": mask_agreement,
    }


class SemanticDeduplicator:
    """Append-only symbolic and behavioural registry for one campaign."""

    def __init__(self, *, thresholds: BehaviorThresholds | None = None,
                 top_k: int = 30):
        self.thresholds = thresholds or BehaviorThresholds()
        self.top_k = int(top_k)
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        self._exact: dict[str, str] = {}
        self._algebraic: dict[str, str] = {}
        self._rank: dict[str, tuple[str, int]] = {}
        self._behavior: list[BehaviorFingerprint] = []

    def check_and_register_symbolic(self, candidate_id: str,
                                    expression: str) -> dict[str, Any]:
        identity = semantic_identity(expression)
        exact = str(identity["exact_hash"])
        algebraic = str(identity["algebraic_hash"])
        rank_key = str(identity["rank_semantic_hash"])
        orientation = int(identity["rank_semantic_orientation"])
        if exact in self._exact:
            return self._decision(True, "ast_exact", self._exact[exact], 1, identity)
        if algebraic in self._algebraic:
            return self._decision(True, "algebraic", self._algebraic[algebraic],
                                  1, identity)
        if rank_key in self._rank:
            prior_id, prior_orientation = self._rank[rank_key]
            relative = orientation * prior_orientation
            return self._decision(True, "rank_order", prior_id, relative, identity)
        cid = str(candidate_id)
        self._exact[exact] = cid
        self._algebraic[algebraic] = cid
        self._rank[rank_key] = (cid, orientation)
        return self._decision(False, None, None, 1, identity)

    @staticmethod
    def _decision(duplicate: bool, layer: str | None,
                  duplicate_of: str | None, orientation: int,
                  identity: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "schema_version": "semantic-dedup-decision-v1",
            "duplicate": bool(duplicate), "layer": layer,
            "duplicate_of": duplicate_of, "orientation": int(orientation),
            "identity": dict(identity),
            "claim_boundary": (
                "ast_exact/algebraic are formula identities; rank_order is only "
                "order equivalence for rank-based evaluation"),
        }

    def check_and_register_behavior(self, fingerprint: BehaviorFingerprint) -> dict[str, Any]:
        best: tuple[float, BehaviorFingerprint, dict[str, Any]] | None = None
        for reference in self._behavior:
            metrics = compare_behavior(fingerprint, reference, top_k=self.top_k,
                                       thresholds=self.thresholds)
            score = float(metrics.get("rank_abs_corr") or -1.0)
            if best is None or score > best[0]:
                best = (score, reference, metrics)
        if best is not None and best[2]["duplicate"]:
            _, reference, metrics = best
            return {
                "schema_version": "semantic-dedup-decision-v1",
                "duplicate": True, "layer": "behavior_similarity",
                "duplicate_of": reference.candidate_id,
                "orientation": metrics["orientation"], "metrics": metrics,
                "sample": fingerprint.audit_summary(),
                "thresholds": self.thresholds.__dict__,
                "claim_boundary": (
                    "similar only on the frozen sample; not mathematical equivalence "
                    "and not evidence of future performance"),
            }
        self._behavior.append(fingerprint)
        return {
            "schema_version": "semantic-dedup-decision-v1",
            "duplicate": False, "layer": None, "duplicate_of": None,
            "orientation": 1,
            "nearest": (None if best is None else {
                "candidate_id": best[1].candidate_id, "metrics": best[2]}),
            "sample": fingerprint.audit_summary(),
            "thresholds": self.thresholds.__dict__,
            "claim_boundary": (
                "similarity evaluated only on the frozen sample; not independent OOS"),
        }


__all__ = [
    "BehaviorFingerprint", "BehaviorThresholds", "SemanticDeduplicator",
    "behavior_sample_sha256", "compare_behavior",
]
