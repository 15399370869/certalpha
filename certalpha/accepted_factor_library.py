"""Immutable accepted-factor catalogue with verified daily standardized outputs."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .evaluation_protocol import assert_protocol_binding, content_hash
from .factor_search.canonicalize import semantic_identity


SCHEMA_VERSION = "certalpha-accepted-factor/1.0.0"
STANDARDIZATION = "daily_cross_section_rank_zscore@1.0.0"
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def daily_standardize(output: pd.DataFrame) -> pd.DataFrame:
    """Rank each date then z-score within that date; NaNs remain missing."""
    if not isinstance(output, pd.DataFrame) or output.empty:
        raise ValueError("factor output must be a non-empty DataFrame")
    if output.index.has_duplicates or output.columns.has_duplicates:
        raise ValueError("factor output contains duplicate dates or securities")
    if not isinstance(output.index, pd.DatetimeIndex) or not output.index.is_monotonic_increasing:
        raise ValueError("factor output index must be an increasing DatetimeIndex")
    clean = output.astype(float).replace([np.inf, -np.inf], np.nan)
    ranks = clean.rank(axis=1, method="average", pct=True)
    centered = ranks.sub(ranks.mean(axis=1), axis=0)
    scale = ranks.std(axis=1, ddof=0).replace(0.0, np.nan)
    return centered.div(scale, axis=0).astype("float32")


class AcceptedFactorLibrary:
    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root)
        self.cards = self.root / "cards"
        self.outputs = self.root / "daily_outputs"
        self.cards.mkdir(parents=True, exist_ok=True)
        self.outputs.mkdir(parents=True, exist_ok=True)

    def register(self, *, factor_id: str, expression: str, direction: int,
                 protocol_binding: Mapping[str, Any], raw_output: pd.DataFrame,
                 data_version: str, code_version: str,
                 source_candidate_id: str | None = None,
                 acceptance_evidence: Mapping[str, Any] | None = None,
                 trading_design: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if trading_design is not None:
            from .trading_design import validate_design
            trading_design = validate_design(trading_design)
        if not _ID.fullmatch(factor_id):
            raise ValueError("invalid factor_id")
        if direction not in (-1, 1):
            raise ValueError("direction must be -1 or 1")
        if not data_version or not code_version:
            raise ValueError("data_version and code_version are required")
        evidence = dict(acceptance_evidence or {})
        if (evidence.get("decision_status") != "accepted" or
                not evidence.get("decision_id") or
                evidence.get("evidence_track") not in ("development", "independent_history", "forward")):
            raise ValueError("explicit accepted decision, decision_id and evidence_track are required")
        assert_protocol_binding(protocol_binding)
        runtime = protocol_binding["runtime"]
        if runtime.get("data_hash") != data_version or runtime.get("code_hash") != code_version:
            raise ValueError("protocol binding versions do not match supplied versions")
        standardized = daily_standardize(raw_output * direction)
        expected_start = str(standardized.index.min().date())
        expected_end = str(standardized.index.max().date())
        if (runtime.get("date_start"), runtime.get("date_end")) != (expected_start, expected_end):
            raise ValueError("output date range does not match protocol binding")

        out_path = self.outputs / f"{factor_id}.parquet"
        card_path = self.cards / f"{factor_id}.json"
        if out_path.exists() or card_path.exists():
            existing = self.get_card(factor_id, verify=True)
            proposed_core = {
                "factor_id": factor_id, "expression": expression,
                "direction": direction, "protocol_binding_hash": protocol_binding["binding_hash"],
                "data_version": data_version, "code_version": code_version,
                "trading_design": trading_design,
            }
            existing_core = {k: existing.get(k) for k in proposed_core}
            if existing_core == proposed_core:
                prior = self.load_output(factor_id)
                if (not prior.index.equals(standardized.index) or
                        not prior.columns.equals(standardized.columns) or
                        not np.array_equal(prior.to_numpy(), standardized.to_numpy(),
                                           equal_nan=True) or
                        existing.get("acceptance_evidence") != evidence):
                    raise FileExistsError(f"accepted factor output or decision changed: {factor_id}")
                return existing
            raise FileExistsError(f"accepted factor is immutable: {factor_id}")

        tmp = out_path.with_suffix(".parquet.tmp")
        standardized.to_parquet(tmp)
        os.replace(tmp, out_path)
        identity = semantic_identity(expression)
        body = {
            "schema_version": SCHEMA_VERSION,
            "factor_id": factor_id,
            "source_candidate_id": source_candidate_id,
            "expression": expression,
            "trading_design": trading_design,
            "direction": direction,
            "protocol_ref": protocol_binding["protocol_ref"],
            "protocol_binding_hash": protocol_binding["binding_hash"],
            "protocol_binding": dict(protocol_binding),
            "data_version": data_version,
            "date_range": [expected_start, expected_end],
            "code_version": code_version,
            "standardization": STANDARDIZATION,
            "daily_output_relpath": out_path.relative_to(self.root).as_posix(),
            "daily_output_sha256": _sha256_file(out_path),
            "n_dates": int(len(standardized.index)),
            "n_securities": int(len(standardized.columns)),
            "finite_observations": int(np.isfinite(standardized.to_numpy()).sum()),
            "semantic_identity": identity,
            "acceptance_evidence": evidence,
            "registered_at_utc": datetime.now(timezone.utc).isoformat(),
            "claim_boundary": (
                "Accepted means admitted to the bound output library. It does not by itself "
                "establish independent predictive validity."),
        }
        card = {**body, "card_sha256": content_hash(body)}
        tmp_card = card_path.with_suffix(".json.tmp")
        tmp_card.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_card, card_path)
        return card

    def get_card(self, factor_id: str, *, verify: bool = True) -> dict[str, Any]:
        if not _ID.fullmatch(factor_id):
            raise ValueError("invalid factor_id")
        path = self.cards / f"{factor_id}.json"
        card = json.loads(path.read_text(encoding="utf-8"))
        if verify:
            body = {k: v for k, v in card.items() if k != "card_sha256"}
            if card.get("card_sha256") != content_hash(body):
                raise RuntimeError(f"factor card hash mismatch: {factor_id}")
            assert_protocol_binding(card["protocol_binding"])
            out = self.root / card["daily_output_relpath"]
            if not out.is_file() or _sha256_file(out) != card["daily_output_sha256"]:
                raise RuntimeError(f"factor output hash mismatch: {factor_id}")
        return card

    def load_output(self, factor_id: str) -> pd.DataFrame:
        card = self.get_card(factor_id, verify=True)
        return pd.read_parquet(self.root / card["daily_output_relpath"])

    def load_all_outputs(self) -> dict[str, pd.DataFrame]:
        return {p.stem: self.load_output(p.stem) for p in sorted(self.cards.glob("*.json"))}


__all__ = ["AcceptedFactorLibrary", "SCHEMA_VERSION", "STANDARDIZATION", "daily_standardize"]
