"""Fail-closed cross-source data validation.

This module never supplies values to the production factor pipeline.  It only
compares immutable observations exported from CSMAR, native JQData, AKShare
upstreams and authoritative filings/exchanges.  Sources sharing the same
upstream provider do not count as independent corroboration and disagreements
are quarantined instead of majority-voted or averaged.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROTOCOL = (ROOT / "profiles" / "pku_certalpha" /
                    "data_cross_validation_protocol_v1.json")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class CrossValidationError(RuntimeError):
    """The cross-source evidence is malformed or violates the frozen policy."""


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str).encode("utf-8")


def content_hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _aware_timestamp(value: str, field: str) -> str:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError as exc:
        raise CrossValidationError(f"{field} must be ISO-8601: {value!r}") from exc
    if parsed.tzinfo is None:
        raise CrossValidationError(f"{field} must include a timezone")
    return parsed.isoformat()


def load_protocol(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path or DEFAULT_PROTOCOL)
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise CrossValidationError(f"cannot load cross-source protocol: {p}: {exc}") from exc
    if doc.get("schema") != "certalpha.data-cross-validation-protocol/v1":
        raise CrossValidationError("unsupported cross-source protocol schema")
    if doc.get("status") != "registered":
        raise CrossValidationError("cross-source protocol is not registered")
    if doc.get("resolution_policy") != "fail_closed_no_majority_vote":
        raise CrossValidationError("cross-source conflicts must fail closed")
    sources = doc.get("sources")
    fields = doc.get("fields")
    if not isinstance(sources, dict) or not sources:
        raise CrossValidationError("protocol sources must be a non-empty object")
    if not isinstance(fields, dict) or not fields:
        raise CrossValidationError("protocol fields must be a non-empty object")
    for source, spec in sources.items():
        if not spec.get("upstream_provider") or not spec.get("role"):
            raise CrossValidationError(f"source {source!r} lacks upstream/role")
        if spec.get("usage") != "validation_only":
            raise CrossValidationError(f"source {source!r} may only be validation_only")
    doc["_protocol_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return doc


@dataclass(frozen=True)
class SourceObservation:
    observation_id: str
    source: str
    upstream_provider: str
    source_endpoint: str
    security_id: str
    field: str
    effective_at: str
    available_at: str
    query_asof: str
    retrieved_at_utc: str
    normalized_value: Any
    unit: str
    adjustment: str
    report_period: str | None
    revision_id: str | None
    source_vintage_id: str | None
    vintage_evidence_kind: str
    raw_response_sha256: str
    adapter_code_sha256: str
    immutable_snapshot: bool
    authoritative: bool = False
    usage: str = "validation_only"

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], *,
                     protocol: Mapping[str, Any]) -> "SourceObservation":
        required = [f for f in cls.__dataclass_fields__
                    if f not in {"authoritative", "usage"}]
        missing = [key for key in required if key not in raw]
        if missing:
            raise CrossValidationError(f"observation missing fields: {missing}")
        source = str(raw["source"])
        if source not in protocol["sources"]:
            raise CrossValidationError(f"unregistered source: {source!r}")
        source_spec = protocol["sources"][source]
        upstream = str(raw["upstream_provider"])
        if upstream != str(source_spec["upstream_provider"]):
            raise CrossValidationError(
                f"source upstream mismatch: {source} expected "
                f"{source_spec['upstream_provider']!r}, got {upstream!r}")
        field = str(raw["field"])
        if field not in protocol["fields"]:
            raise CrossValidationError(f"unregistered comparison field: {field!r}")
        unit = str(raw["unit"])
        expected_unit = str(protocol["fields"][field]["unit"])
        if unit != expected_unit:
            raise CrossValidationError(
                f"field {field!r} must be normalized to {expected_unit!r}, got {unit!r}")
        usage = str(raw.get("usage", "validation_only"))
        if usage != "validation_only":
            raise CrossValidationError("cross-source observations cannot feed production")
        for hash_field in ("raw_response_sha256", "adapter_code_sha256"):
            if not _HEX64.fullmatch(str(raw[hash_field])):
                raise CrossValidationError(f"{hash_field} must be 64 lowercase hex")
        authoritative = bool(raw.get("authoritative", False))
        if authoritative and not bool(source_spec.get("authoritative", False)):
            raise CrossValidationError(f"source {source!r} is not an authoritative anchor")
        vintage_kind = str(raw["vintage_evidence_kind"])
        allowed_vintage = set(protocol["vintage_evidence_kinds"])
        if vintage_kind not in allowed_vintage:
            raise CrossValidationError(f"unknown vintage evidence kind: {vintage_kind!r}")
        return cls(
            observation_id=str(raw["observation_id"]), source=source,
            upstream_provider=upstream,
            source_endpoint=str(raw["source_endpoint"]),
            security_id=str(raw["security_id"]), field=field,
            effective_at=_aware_timestamp(str(raw["effective_at"]), "effective_at"),
            available_at=_aware_timestamp(str(raw["available_at"]), "available_at"),
            query_asof=_aware_timestamp(str(raw["query_asof"]), "query_asof"),
            retrieved_at_utc=_aware_timestamp(str(raw["retrieved_at_utc"]),
                                              "retrieved_at_utc"),
            normalized_value=raw["normalized_value"], unit=unit,
            adjustment=str(raw["adjustment"]),
            report_period=(None if raw["report_period"] is None
                           else str(raw["report_period"])),
            revision_id=(None if raw["revision_id"] is None
                         else str(raw["revision_id"])),
            source_vintage_id=(None if raw["source_vintage_id"] is None
                               else str(raw["source_vintage_id"])),
            vintage_evidence_kind=vintage_kind,
            raw_response_sha256=str(raw["raw_response_sha256"]),
            adapter_code_sha256=str(raw["adapter_code_sha256"]),
            immutable_snapshot=bool(raw["immutable_snapshot"]),
            authoritative=authoritative, usage=usage,
        )

    def comparison_key(self) -> tuple[str, ...]:
        return (
            self.security_id, self.field, self.effective_at,
            self.query_asof, self.report_period or "", self.revision_id or "",
            self.unit, self.adjustment,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _numeric_equal(left: Any, right: Any, *, atol: float, rtol: float) -> bool:
    try:
        a, b = float(left), float(right)
    except (TypeError, ValueError):
        return False
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return math.isclose(a, b, abs_tol=atol, rel_tol=rtol)


def _values_equal(left: Any, right: Any, rule: Mapping[str, Any]) -> bool:
    if rule["comparison"] == "exact":
        return left == right
    if rule["comparison"] == "numeric":
        return _numeric_equal(left, right, atol=float(rule.get("atol", 0.0)),
                              rtol=float(rule.get("rtol", 0.0)))
    raise CrossValidationError(f"unsupported comparison={rule['comparison']!r}")


def _has_vintage_evidence(obs: SourceObservation,
                          protocol: Mapping[str, Any]) -> bool:
    accepted = set(protocol["accepted_historical_vintage_evidence"])
    return bool(
        obs.immutable_snapshot
        and obs.source_vintage_id
        and obs.vintage_evidence_kind in accepted
        and _HEX64.fullmatch(obs.raw_response_sha256)
    )


def compare_observation_group(observations: Iterable[SourceObservation], *,
                              protocol: Mapping[str, Any]) -> dict[str, Any]:
    rows = list(observations)
    if not rows:
        raise CrossValidationError("empty observation group")
    key = rows[0].comparison_key()
    if any(row.comparison_key() != key for row in rows):
        raise CrossValidationError("observation group contains different comparison keys")
    if len({row.observation_id for row in rows}) != len(rows):
        raise CrossValidationError("duplicate observation_id")
    rule = protocol["fields"][rows[0].field]
    independent_upstreams = sorted({row.upstream_provider for row in rows})
    authoritative = [row for row in rows if row.authoritative]
    reference = authoritative[0] if authoritative else rows[0]
    authoritative_conflict = any(
        not _values_equal(reference.normalized_value, row.normalized_value, rule)
        for row in authoritative[1:])
    mismatches = [row.observation_id for row in rows
                  if not _values_equal(reference.normalized_value,
                                       row.normalized_value, rule)]
    minimum = int(protocol["minimum_independent_upstreams"])
    enough_independence = len(independent_upstreams) >= minimum
    all_match = not mismatches and not authoritative_conflict
    vintage_sources = sorted({row.upstream_provider for row in rows
                              if _has_vintage_evidence(row, protocol)})
    vintage_required = int(protocol["minimum_vintage_evidence_upstreams"])
    vintage_complete = len(vintage_sources) >= vintage_required
    if authoritative_conflict or mismatches:
        decision = "DISAGREEMENT_QUARANTINED"
    elif not enough_independence:
        decision = "INSUFFICIENT_INDEPENDENCE"
    elif vintage_complete:
        decision = "MATCH_WITH_VINTAGE_EVIDENCE"
    else:
        decision = "MATCH_CURRENT_VALUES_ONLY"
    return {
        "schema": "certalpha.cross-source-comparison/v1",
        "comparison_key": list(key),
        "field": rows[0].field,
        "sources": sorted({row.source for row in rows}),
        "upstream_providers": independent_upstreams,
        "independent_upstream_count": len(independent_upstreams),
        "authoritative_observation_ids": [row.observation_id for row in authoritative],
        "reference_observation_id": reference.observation_id,
        "mismatch_observation_ids": mismatches,
        "current_values_match": all_match,
        "vintage_evidence_upstreams": vintage_sources,
        "historical_vintage_evidence_complete": vintage_complete,
        "decision": decision,
        "production_value_selected": False,
        "claim_boundary": (
            "Cross-source corroboration only. No value is majority-voted, averaged, "
            "or injected into the CSMAR production panel."),
    }


def build_validation_report(observations: Iterable[SourceObservation], *,
                            protocol: Mapping[str, Any]) -> dict[str, Any]:
    rows = list(observations)
    if not rows:
        raise CrossValidationError("no observations supplied")
    by_key: dict[tuple[str, ...], list[SourceObservation]] = {}
    for row in rows:
        by_key.setdefault(row.comparison_key(), []).append(row)
    comparisons = [compare_observation_group(group, protocol=protocol)
                   for _, group in sorted(by_key.items())]
    disagreements = [c for c in comparisons
                     if c["decision"] == "DISAGREEMENT_QUARANTINED"]
    insufficient = [c for c in comparisons
                    if c["decision"] == "INSUFFICIENT_INDEPENDENCE"]
    current_pass = not disagreements and not insufficient
    vintage_pass = bool(current_pass and all(
        c["historical_vintage_evidence_complete"] for c in comparisons))
    report = {
        "schema": "certalpha.data-cross-validation-report/v1",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol["_protocol_sha256"],
        "status": "PASS" if current_pass else "BLOCKED",
        "current_cross_source_consistency": "PASS" if current_pass else "BLOCKED",
        "authenticated_historical_vintages": "PASS" if vintage_pass else "NOT_CERTIFIED",
        "production_use_allowed": False,
        "observation_count": len(rows),
        "comparison_count": len(comparisons),
        "disagreement_count": len(disagreements),
        "insufficient_independence_count": len(insufficient),
        "comparisons": comparisons,
        "source_snapshot_hashes": sorted({row.raw_response_sha256 for row in rows}),
        "claim_boundary": (
            "PASS means registered fields agree across the required independent "
            "upstreams for this supplied scope. Historical PIT is certified only "
            "when every group also has accepted immutable vintage evidence."),
    }
    report["report_sha256"] = content_hash(report)
    return report


def verify_report(report: Mapping[str, Any]) -> None:
    doc = dict(report)
    stored = str(doc.pop("report_sha256", ""))
    if not _HEX64.fullmatch(stored) or content_hash(doc) != stored:
        raise CrossValidationError("cross-source report hash mismatch")
    if report.get("production_use_allowed") is not False:
        raise CrossValidationError("cross-source report cannot authorize production values")


def load_observations_jsonl(path: str | Path, *,
                            protocol: Mapping[str, Any]) -> list[SourceObservation]:
    observations: list[SourceObservation] = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CrossValidationError(f"invalid JSONL line {line_no}: {exc}") from exc
        observations.append(SourceObservation.from_mapping(raw, protocol=protocol))
    return observations


__all__ = [
    "CrossValidationError", "SourceObservation", "build_validation_report",
    "compare_observation_group", "content_hash", "load_observations_jsonl",
    "load_protocol", "verify_report",
]
