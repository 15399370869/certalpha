"""Typed exploration feedback. Never render final/holdout results into prompts."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math

from .decision_feedback import DELTA_FIELDS, FAILURE_CATEGORIES, finite, reject_sealed, interval_record
DELTA_METRICS = frozenset(DELTA_FIELDS)

ALLOWED_METRICS = frozenset({"ic", "rankic", "rankic_mean", "icir", "coverage", "n_days", "net_return", "gross_return", "turnover", "commission", "stamp_tax"})


@dataclass
class ResearchFeedback:
    candidate_id: str
    expression: str = ""
    stage: str = "implementation"
    failure_type: str = ""
    reason: str = ""
    partition: str = "unknown"
    metrics: dict = field(default_factory=dict)
    scope: dict = field(default_factory=dict)
    evidence_ids: list[str] = field(default_factory=list)

    failure_stage: str = ""
    observed_metrics: dict = field(default_factory=dict)
    baseline_id: str = ""
    delta_metrics: dict = field(default_factory=dict)
    uncertainty: dict = field(default_factory=dict)
    baseline_pool_hash: str = ""
    failure_category: str = ""
    confidence_interval: dict = field(default_factory=dict)
    metric_definitions: dict = field(default_factory=dict)
    cost_evidence: dict = field(default_factory=dict)
    suggested_next_action: str = ""
    research_hypothesis: str = ""
    error_location: dict = field(default_factory=dict)
    operator_usage: list[str] = field(default_factory=list)
    implementation_status: str = "unknown"
    research_status: str = "not_evaluated"
    branch_feedback: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.metrics and self.observed_metrics and self.metrics != self.observed_metrics:
            raise ValueError("Conflicting metric aliases")
        self.metrics = self.observed_metrics or self.metrics
        self.observed_metrics = self.metrics
        self.failure_stage = self.failure_stage or self.stage
        if not self.failure_category:
            self.failure_category = {
                'parse':'technical_error', 'arguments':'technical_error', 'execution':'technical_error',
                'data_insufficiency':'data_insufficient', 'data_insufficient':'data_insufficient',
                'statistical_insufficiency':'statistical_insufficient', 'statistical_insufficient':'statistical_insufficient',
                'economic_increment_insufficient':'economic_increment_insufficient',
            }.get(self.failure_type, '')

    def prompt_record(self) -> dict:
        # Deny by default: even reason text can reveal holdout outcomes.
        if self.partition not in {"implementation", "exploration"}:
            raise ValueError("Only implementation/exploration feedback may enter prompts")
        body = asdict(self)
        # Unknown scalar metric names are dropped by the numeric allowlist.
        # Nested objects still undergo provenance checks before being discarded.
        for name in ('metrics', 'observed_metrics', 'delta_metrics'):
            body[name] = {k:v for k,v in body[name].items() if isinstance(v, (dict,list))}
        reject_sealed(body)
        if self.failure_category and self.failure_category not in FAILURE_CATEGORIES:
            raise ValueError('Unknown failure category')
        if self.partition == "exploration":
            from .kb_indexer import _feedback_eligible
            required = ("data_source", "data_start", "data_end", "metric_start", "metric_end", "universe",
                        "protocol_name", "protocol_version", "protocol_hash", "code_version", "data_version",
                        "phase", "exploration_cutoff")
            missing = [key for key in required if not self.scope.get(key)]
            if missing or self.scope.get("holdout_touched") is not False or self.scope.get("feedback_allowed") is not True or not _feedback_eligible(self.scope, missing):
                raise ValueError("Exploration feedback lacks a complete permitted scope")
            if not (self.scope["data_start"] <= self.scope["metric_start"] <=
                    self.scope["metric_end"] <= self.scope["data_end"]):
                raise ValueError("Invalid feedback metric interval")
        if set(self.delta_metrics) & DELTA_METRICS:
            if (self.partition != 'exploration' or not self.baseline_id or len(self.evidence_ids) < 3
                    or len(self.baseline_pool_hash) != 64
                    or any(len(str(x)) != 64 for x in self.evidence_ids)
                    or not all(self.metric_definitions.get(k) for k in ('utility','utility_unit','turnover','turnover_unit','cost','cost_unit','risk','risk_unit','difference'))):
                raise ValueError('Net increment requires exploration, pool and paired journal evidence')
        intervals = {}
        for k, v in self.confidence_interval.items():
            if k in DELTA_METRICS and self.partition == 'exploration':
                if self.delta_metrics.get(k) is None and v.get('status') == 'estimated':
                    raise ValueError('Interval has no matching estimate')
                intervals[k] = interval_record(v, k)
        uncertainty = {}
        if self.partition == 'exploration':
            for k, v in self.uncertainty.items():
                if k in ALLOWED_METRICS and isinstance(v, dict):
                    uncertainty[k] = {f:x for f,x in v.items() if f in {'low','high','n_days','block_days','draws','seed'} and finite(x)}
        metrics = {}
        for key, value in self.metrics.items():
            if self.partition == "exploration" and key in ALLOWED_METRICS and finite(value):
                metrics[key] = value
        return {
            "schema_version": "controlled-exploration-feedback/v1",
            "candidate_id": self.candidate_id, "expression": self.expression[:2000],
            "stage": self.stage, "failure_stage": self.failure_stage, "failure_type": self.failure_type,
            "baseline_id": self.baseline_id,
            **({"branch_feedback":self.branch_feedback} if self.partition=="exploration" and self.branch_feedback else {}),
            "baseline_pool_hash": self.baseline_pool_hash,
            "failure_category": self.failure_category,
            "metric_definitions": self.metric_definitions if self.partition == 'exploration' else {},
            "confidence_interval": intervals,
            "cost_evidence": self.cost_evidence if self.partition == "exploration" else {},
            "missing_metrics": {k:'not_computed_or_not_preselected' for k in DELTA_METRICS if self.delta_metrics.get(k) is None} if self.partition == 'exploration' else {},
            "delta_metrics": {k: v for k, v in self.delta_metrics.items() if self.partition == "exploration"
                              and self.baseline_id and k in (ALLOWED_METRICS | DELTA_METRICS) and not isinstance(v, bool) and isinstance(v, (int,float)) and math.isfinite(v)},
            "uncertainty": uncertainty,
            "suggested_next_action": self.suggested_next_action[:1000],
            "suggestion_authority": "advisory_only",
            "research_hypothesis": self.research_hypothesis,
            "error_location": self.error_location, "operator_usage": self.operator_usage,
            "implementation_status": self.implementation_status,
            "research_status": self.research_status,
            "reason": self.reason[:1000], "partition": self.partition,
            "observed_metrics": metrics, "scope": self.scope,
            "evidence_ids": self.evidence_ids,
            "interpretation": "仅适用于所记录实验条件；缺失条件待补全；不代表认证通过",
        }


def render_feedback(records: list[ResearchFeedback], max_records: int = 8, *,
                    query: str = "", pool_hash: str = "") -> str:
    permitted = []
    for record in records:
        try:
            payload = record.prompt_record()
            json.dumps(payload, ensure_ascii=False, allow_nan=False)
            permitted.append(payload)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            continue  # Unknown, final and incomplete observations are quarantined.
    selected = permitted[-max_records:] if max_records > 0 else []
    if (query and pool_hash and len(permitted) > max_records >= 3
            and all((row["baseline_pool_hash"] or row["baseline_id"] or pool_hash) == pool_hash
                    for row in selected)):
        from .rag_discovery import concepts
        wanted = concepts(query)
        relevant = []
        for row in reversed(permitted[:-max_records]):
            if row["partition"] != "exploration" or not row["failure_category"]:
                continue
            if row["baseline_pool_hash"] != pool_hash or not row["evidence_ids"]:
                continue
            overlap = wanted & concepts(f'{row["research_hypothesis"]} {row["reason"]}')
            if overlap:
                relevant.append((len(overlap), row))
        relevant.sort(key=lambda pair: -pair[0])
        older = [row for _, row in relevant[:2]]
        selected = older + selected[len(older):]
    return json.dumps(selected, ensure_ascii=False, allow_nan=False)
