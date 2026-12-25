"""Historical replay of the stock/date and candidate protocol retired 2026-12-13.

The stock/date layer supplies three deterministic split families:

* expanding Purged Walk-Forward for the primary deployment simulation;
* inner Purged K-Fold for selection using outer-train data only;
* CPCV for a secondary distributional robustness readout.

The candidate layer prevents a later campaign from sharing semantic/parent
components with training candidates and excludes labels that were not yet
available at the start of the validation campaign.

This module never reads the sealed holdout.  It only proves that every
development split ends before the configured holdout boundary.  Actual
one-shot consumption remains centralized in :mod:`certalpha.holdout`.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass
from datetime import datetime
from math import comb
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


RETIRED_REASON = "DUAL_ISOLATION_RETIRED: historical verification only (2026-12-13)"
SCHEMA_VERSION = "certalpha.dual-isolation-manifest/v1"
PROTOCOL_SCHEMA = "certalpha.dual-isolation-protocol/v1"
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROTOCOL_PATH = (
    ROOT / "profiles" / "pku_certalpha" / "dual_isolation_protocol_v1.json"
)


class IsolationError(ValueError):
    """Fail-closed validation error for split or candidate isolation."""


def canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def content_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _iso_day(value: Any, field: str = "date") -> str:
    if hasattr(value, "date") and not isinstance(value, str):
        value = value.date().isoformat()
    text = str(value)[:10]
    try:
        parsed = datetime.strptime(text, "%Y-%m-%d").date().isoformat()
    except ValueError as exc:
        raise IsolationError(f"{field} must be YYYY-MM-DD: {value!r}") from exc
    return parsed


def _iso_time(value: Any, field: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise IsolationError(f"{field} is required")
    normalized = text.replace("Z", "+00:00")
    try:
        datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise IsolationError(f"{field} must be ISO-8601: {value!r}") from exc
    return text


def normalize_calendar(values: Sequence[Any]) -> list[str]:
    dates = [_iso_day(v, "trading_date") for v in values]
    if not dates:
        raise IsolationError("trading calendar is empty")
    for prev, cur in zip(dates, dates[1:]):
        if cur <= prev:
            raise IsolationError(
                f"trading calendar must be strictly increasing: {cur} <= {prev}"
            )
    return dates


def load_protocol(path: str | Path | None = None, *, historical: bool = False) -> dict[str, Any]:
    """No live defaults. Historical callers opt in to the original frozen bytes."""
    if not historical:
        raise IsolationError(RETIRED_REASON)
    p = Path(path or DEFAULT_PROTOCOL_PATH)
    try:
        protocol = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IsolationError(f"cannot load dual-isolation protocol: {p}: {exc}") from exc
    if protocol.get("schema_version") != PROTOCOL_SCHEMA:
        raise IsolationError(f"unsupported protocol schema: {protocol.get('schema_version')!r}")
    stock = protocol.get("stock_date_layer") or {}
    candidate = protocol.get("candidate_factor_layer") or {}
    holdout = protocol.get("sealed_holdout") or {}
    states = protocol.get("evidence_state_machine") or {}
    if stock.get("group_unit") != "trading_date":
        raise IsolationError("stock/date split unit must be trading_date")
    if not stock.get("all_securities_same_date_same_fold"):
        raise IsolationError("all securities on one date must remain in the same fold")
    if int(stock.get("label", {}).get("horizon_trading_days", 0)) <= 0:
        raise IsolationError("label horizon must be positive")
    if candidate.get("sample_unit") != "candidate_id":
        raise IsolationError("candidate split unit must be candidate_id")
    if not holdout.get("one_shot") or holdout.get("feedback_to_search_or_model") is not False:
        raise IsolationError("sealed holdout must be one-shot with feedback disabled")
    _iso_day(holdout.get("start"), "sealed_holdout.start")
    _iso_day(holdout.get("end"), "sealed_holdout.end")
    if holdout["start"] >= holdout["end"]:
        raise IsolationError("sealed holdout start must precede end")
    required_states = {
        "mechanism_ready_status",
        "model_incomplete_status",
        "model_complete_status",
        "mechanism_only_overall_status",
        "model_validated_overall_status",
        "required_model_execution_evidence",
        "allowed_mechanism_claim",
        "forbidden_until_model_complete",
    }
    missing_states = sorted(required_states - set(states))
    if missing_states:
        raise IsolationError(f"evidence state machine is incomplete: {missing_states}")
    if states.get("active_evidence_requires_model_complete") is not True:
        raise IsolationError("active model evidence must require completed isolation validation")
    return protocol


def _partition_contiguous(items: Sequence[int], n_groups: int) -> list[list[int]]:
    if n_groups < 2:
        raise IsolationError("n_groups must be at least 2")
    if len(items) < n_groups:
        raise IsolationError(f"not enough observations for {n_groups} groups")
    base, remainder = divmod(len(items), n_groups)
    sizes = [base + (1 if i >= n_groups - remainder else 0) for i in range(n_groups)]
    groups: list[list[int]] = []
    cursor = 0
    for size in sizes:
        groups.append(list(items[cursor : cursor + size]))
        cursor += size
    return groups


def _pairwise_cpcv_paths(
    n_groups: int, split_id_by_groups: Mapping[tuple[int, int], str]
) -> list[dict[str, Any]]:
    """Build the explicit CPCV path decomposition for ``k=2``.

    With eight time groups the 28 pairwise test combinations are the edges of
    ``K8``.  A one-factorization partitions those edges into seven paths; each
    path contains four splits and covers every time group exactly once.  This
    makes the advertised CPCV paths executable rather than a derived count.
    """
    if n_groups < 2 or n_groups % 2:
        raise IsolationError("pairwise CPCV path construction requires even n_groups")
    rotation = list(range(n_groups))
    paths: list[dict[str, Any]] = []
    used_pairs: list[tuple[int, int]] = []
    for path_no in range(1, n_groups):
        pairs = [
            tuple(sorted((rotation[i], rotation[n_groups - 1 - i])))
            for i in range(n_groups // 2)
        ]
        try:
            split_ids = [split_id_by_groups[pair] for pair in pairs]
        except KeyError as exc:
            raise IsolationError(f"CPCV path references a missing split: {exc.args[0]}") from exc
        coverage = sorted(group for pair in pairs for group in pair)
        if coverage != list(range(n_groups)):
            raise IsolationError(f"cpcv_path_{path_no}: time-group coverage is not exact")
        path = {
            "path_id": f"cpcv_path_{path_no}",
            "split_ids": split_ids,
            "test_group_pairs": [list(pair) for pair in pairs],
            "group_coverage": coverage,
            "n_oos_segments": n_groups,
        }
        path["path_sha256"] = content_hash(path)
        paths.append(path)
        used_pairs.extend(pairs)
        rotation = [rotation[0], rotation[-1], *rotation[1:-1]]

    expected_pairs = sorted(itertools.combinations(range(n_groups), 2))
    if sorted(used_pairs) != expected_pairs:
        raise IsolationError("CPCV paths do not partition every pairwise split exactly once")
    return paths


def _merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted(intervals)
    merged: list[list[int]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


@dataclass(frozen=True)
class PurgedPositions:
    train: tuple[int, ...]
    purged: tuple[int, ...]
    embargoed: tuple[int, ...]
    test_information_intervals: tuple[tuple[int, int], ...]


def purge_positions(
    train_positions: Sequence[int],
    test_positions: Sequence[int],
    *,
    horizon: int,
    embargo_days: int,
    calendar_size: int,
) -> PurgedPositions:
    """Remove training events overlapping test information, then embargo.

    A sample at position ``p`` consumes information interval ``[p, p+horizon]``.
    Test intervals are merged before overlap checks, so disjoint CPCV test groups
    remain independent while adjacent test dates form one information block.
    """
    if horizon <= 0:
        raise IsolationError("horizon must be positive")
    if embargo_days < 0:
        raise IsolationError("embargo_days cannot be negative")
    test = sorted(set(int(p) for p in test_positions))
    train = sorted(set(int(p) for p in train_positions))
    if not test:
        raise IsolationError("test positions are empty")
    if set(test) & set(train):
        raise IsolationError("raw train and test positions overlap")
    if min(test + train) < 0 or max(test + train) >= calendar_size:
        raise IsolationError("split position is outside the trading calendar")

    test_info = _merge_intervals(
        (p, min(p + horizon, calendar_size - 1)) for p in test
    )
    embargo_intervals = [
        (end + 1, min(end + embargo_days, calendar_size - 1))
        for _, end in test_info
        if end + 1 < calendar_size and embargo_days > 0
    ]

    kept: list[int] = []
    purged: list[int] = []
    embargoed: list[int] = []
    for p in train:
        event = (p, min(p + horizon, calendar_size - 1))
        if any(event[0] <= end and event[1] >= start for start, end in test_info):
            purged.append(p)
        elif any(start <= p <= end for start, end in embargo_intervals):
            embargoed.append(p)
        else:
            kept.append(p)
    return PurgedPositions(
        tuple(kept), tuple(purged), tuple(embargoed), tuple(test_info)
    )


def _dates(calendar: Sequence[str], positions: Sequence[int]) -> list[str]:
    return [calendar[p] for p in positions]


def _split_payload(
    split_id: str,
    calendar: Sequence[str],
    result: PurgedPositions,
    test_positions: Sequence[int],
    **extra: Any,
) -> dict[str, Any]:
    train_dates = _dates(calendar, result.train)
    test_dates = _dates(calendar, sorted(test_positions))
    if not train_dates or not test_dates:
        raise IsolationError(f"{split_id}: empty train or test after purging")
    payload = {
        "split_id": split_id,
        "train_dates": train_dates,
        "test_dates": test_dates,
        "purged_dates": _dates(calendar, result.purged),
        "embargoed_dates": _dates(calendar, result.embargoed),
        "test_information_intervals": [
            {"start": calendar[start], "end": calendar[end]}
            for start, end in result.test_information_intervals
        ],
        "n_train_dates": len(train_dates),
        "n_test_dates": len(test_dates),
        "n_purged_dates": len(result.purged),
        "n_embargoed_dates": len(result.embargoed),
        **extra,
    }
    payload["split_sha256"] = content_hash(payload)
    return payload


def _eligible_development_positions(
    calendar: Sequence[str], holdout_start: str, horizon: int
) -> tuple[list[int], list[int], int]:
    boundary = _iso_day(holdout_start, "holdout_start")
    boundary_pos = next((i for i, d in enumerate(calendar) if d >= boundary), len(calendar))
    if boundary_pos == len(calendar):
        raise IsolationError("holdout_start is after the available trading calendar")
    eligible = [p for p in range(boundary_pos) if p + horizon < boundary_pos]
    boundary_purged = [p for p in range(boundary_pos) if p + horizon >= boundary_pos]
    if not eligible:
        raise IsolationError("no label-complete development dates before holdout")
    return eligible, boundary_purged, boundary_pos


def build_stock_date_layer(
    trading_calendar: Sequence[Any],
    *,
    holdout_start: str,
    protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    protocol = dict(protocol or load_protocol(historical=True))
    registered_holdout = _iso_day(protocol["sealed_holdout"]["start"], "sealed_holdout.start")
    requested_holdout = _iso_day(holdout_start, "holdout_start")
    if requested_holdout != registered_holdout:
        raise IsolationError(
            f"holdout_start must match the registered sealed boundary: "
            f"{requested_holdout} != {registered_holdout}"
        )
    calendar = normalize_calendar(trading_calendar)
    stock = protocol["stock_date_layer"]
    horizon = int(stock["label"]["horizon_trading_days"])
    eligible, boundary_purged, boundary_pos = _eligible_development_positions(
        calendar, holdout_start, horizon
    )

    primary = stock["primary"]
    n_outer = int(primary["n_outer_splits"])
    min_train = int(primary["min_train_days"])
    # Reserve one label horizon before the first outer test.  Otherwise an
    # apparently valid ``min_train`` prefix loses ``horizon`` rows during the
    # mandatory overlap purge and silently violates the registered minimum.
    outer_test_pool = eligible[min_train + horizon :]
    outer_groups = _partition_contiguous(outer_test_pool, n_outer)
    outer_splits: list[dict[str, Any]] = []
    inner_splits: dict[str, list[dict[str, Any]]] = {}
    inner_cfg = stock["inner_selection"]

    for fold_no, test in enumerate(outer_groups, start=1):
        raw_train = [p for p in eligible if p < test[0]]
        result = purge_positions(
            raw_train,
            test,
            horizon=horizon,
            embargo_days=int(primary["embargo_trading_days"]),
            calendar_size=len(calendar),
        )
        if len(result.train) < min_train:
            raise IsolationError(
                f"outer_{fold_no}: only {len(result.train)} train dates after purge; "
                f"minimum is {min_train}"
            )
        outer = _split_payload(
            f"outer_{fold_no}", calendar, result, test, method="purged_walk_forward"
        )
        outer_splits.append(outer)

        outer_train_positions = list(result.train)
        inner_groups = _partition_contiguous(
            outer_train_positions, int(inner_cfg["n_splits"])
        )
        per_outer: list[dict[str, Any]] = []
        for inner_no, validation in enumerate(inner_groups, start=1):
            raw_inner_train = [p for p in outer_train_positions if p not in set(validation)]
            inner_result = purge_positions(
                raw_inner_train,
                validation,
                horizon=horizon,
                embargo_days=int(inner_cfg["embargo_trading_days"]),
                calendar_size=len(calendar),
            )
            per_outer.append(
                _split_payload(
                    f"outer_{fold_no}_inner_{inner_no}",
                    calendar,
                    inner_result,
                    validation,
                    method="purged_kfold",
                    parent_outer_split=outer["split_id"],
                )
            )
        inner_splits[outer["split_id"]] = per_outer

    robust = stock["robustness"]
    n_groups = int(robust["n_time_groups"])
    n_test_groups = int(robust["n_test_groups"])
    groups = _partition_contiguous(eligible, n_groups)
    cpcv_splits: list[dict[str, Any]] = []
    for split_no, chosen in enumerate(itertools.combinations(range(n_groups), n_test_groups), 1):
        test = sorted(p for group_id in chosen for p in groups[group_id])
        test_set = set(test)
        raw_train = [p for p in eligible if p not in test_set]
        result = purge_positions(
            raw_train,
            test,
            horizon=horizon,
            embargo_days=int(robust["embargo_trading_days"]),
            calendar_size=len(calendar),
        )
        cpcv_splits.append(
            _split_payload(
                f"cpcv_{split_no:02d}",
                calendar,
                result,
                test,
                method="cpcv",
                test_group_ids=list(chosen),
            )
        )

    expected_combinations = comb(n_groups, n_test_groups)
    expected_paths = comb(n_groups - 1, n_test_groups - 1)
    if len(cpcv_splits) != expected_combinations:
        raise IsolationError("CPCV combination count mismatch")
    if int(robust["expected_combinations"]) != expected_combinations:
        raise IsolationError("protocol expected_combinations is inconsistent")
    if int(robust["expected_paths"]) != expected_paths:
        raise IsolationError("protocol expected_paths is inconsistent")
    if n_test_groups != 2:
        raise IsolationError("protocol v1 supports executable CPCV paths only for k=2")
    split_id_by_groups = {
        tuple(split["test_group_ids"]): split["split_id"] for split in cpcv_splits
    }
    cpcv_paths = _pairwise_cpcv_paths(n_groups, split_id_by_groups)
    if len(cpcv_paths) != expected_paths:
        raise IsolationError("CPCV executable path count mismatch")

    holdout_dates = calendar[boundary_pos:]
    development_dates = _dates(calendar, eligible)
    payload = {
        "schema_version": "certalpha.stock-date-isolation/v1",
        "calendar_sha256": content_hash(calendar),
        "group_unit": "trading_date",
        "all_securities_same_date_same_fold": True,
        "label_horizon_trading_days": horizon,
        "holdout_start": _iso_day(holdout_start, "holdout_start"),
        "holdout_status": "sealed_unopened",
        "holdout_dates_in_splits": 0,
        "development_start": development_dates[0],
        "development_end": development_dates[-1],
        "n_development_dates": len(development_dates),
        "boundary_label_purged_dates": _dates(calendar, boundary_purged),
        "holdout_calendar_start": holdout_dates[0],
        "holdout_calendar_end": holdout_dates[-1],
        "outer_splits": outer_splits,
        "inner_splits": inner_splits,
        "cpcv": {
            "n_time_groups": n_groups,
            "n_test_groups": n_test_groups,
            "n_combinations": expected_combinations,
            "n_paths": expected_paths,
            "groups": [
                {
                    "group_id": i,
                    "start": calendar[g[0]],
                    "end": calendar[g[-1]],
                    "n_dates": len(g),
                }
                for i, g in enumerate(groups)
            ],
            "splits": cpcv_splits,
            "paths": cpcv_paths,
        },
    }
    payload["layer_sha256"] = content_hash(payload)
    return payload


class _UnionFind:
    def __init__(self, values: Iterable[str]):
        self.parent = {v: v for v in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def build_candidate_factor_layer(
    records: Sequence[Mapping[str, Any]],
    *,
    protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    protocol = dict(protocol or load_protocol(historical=True))
    cfg = protocol["candidate_factor_layer"]
    required = {
        "candidate_id",
        cfg["campaign_key"],
        cfg["time_key"],
        cfg["feature_snapshot_key"],
        cfg["label_availability_key"],
        "similarity_cluster",
        "parent_candidates",
    }
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in records:
        missing = sorted(k for k in required if k not in raw)
        if missing:
            raise IsolationError(f"candidate record missing fields: {missing}")
        candidate_id = str(raw["candidate_id"]).strip()
        if not candidate_id or candidate_id in seen:
            raise IsolationError(f"candidate_id is empty or duplicated: {candidate_id!r}")
        seen.add(candidate_id)
        created = _iso_time(raw[cfg["time_key"]], cfg["time_key"])
        feature_at = _iso_time(raw[cfg["feature_snapshot_key"]], cfg["feature_snapshot_key"])
        if datetime.fromisoformat(feature_at.replace("Z", "+00:00")) > datetime.fromisoformat(
            created.replace("Z", "+00:00")
        ):
            raise IsolationError(f"{candidate_id}: feature snapshot is later than candidate creation")
        label_raw = raw[cfg["label_availability_key"]]
        label_ready = (
            _iso_time(label_raw, cfg["label_availability_key"])
            if str(label_raw or "").strip()
            else None
        )
        normalized.append(
            {
                "candidate_id": candidate_id,
                "campaign_id": str(raw[cfg["campaign_key"]]),
                "created_at": created,
                "feature_snapshot_at": feature_at,
                "label_ready_at": label_ready,
                "similarity_cluster": str(raw["similarity_cluster"]),
                "parent_candidates": sorted(set(map(str, raw["parent_candidates"] or []))),
                "outcome_class": str(raw.get("outcome_class") or ""),
            }
        )
    if not normalized:
        return {
            "schema_version": "certalpha.candidate-factor-isolation/v1",
            "status": "not_built_no_candidate_records",
            "n_records": 0,
            "layer_sha256": content_hash({"n_records": 0}),
        }

    campaign_first: dict[str, str] = {}
    for row in normalized:
        campaign_first[row["campaign_id"]] = min(
            campaign_first.get(row["campaign_id"], row["created_at"]), row["created_at"]
        )
    campaigns = sorted(campaign_first, key=lambda c: (campaign_first[c], c))
    n_validation = int(cfg["validation_campaigns"])
    if len(campaigns) <= n_validation:
        raise IsolationError("candidate isolation requires training and validation campaigns")
    validation_campaigns = campaigns[-n_validation:]
    train_campaigns = campaigns[:-n_validation]
    validation_start = min(campaign_first[c] for c in validation_campaigns)

    uf = _UnionFind(seen)
    cluster_anchor: dict[str, str] = {}
    for row in normalized:
        cid = row["candidate_id"]
        cluster = row["similarity_cluster"]
        if cluster in cluster_anchor:
            uf.union(cid, cluster_anchor[cluster])
        else:
            cluster_anchor[cluster] = cid
        for parent in row["parent_candidates"]:
            if parent in seen:
                uf.union(cid, parent)

    validation_rows = [r for r in normalized if r["campaign_id"] in validation_campaigns]
    validation_components = {uf.find(r["candidate_id"]) for r in validation_rows}
    training_rows = [r for r in normalized if r["campaign_id"] in train_campaigns]
    semantic_parent_purged = [
        r for r in training_rows if uf.find(r["candidate_id"]) in validation_components
    ]
    semantic_parent_purged_ids = {r["candidate_id"] for r in semantic_parent_purged}
    label_not_ready = [
        r
        for r in training_rows
        if r["candidate_id"] not in semantic_parent_purged_ids
        and (
            r["label_ready_at"] is None
            or datetime.fromisoformat(r["label_ready_at"].replace("Z", "+00:00"))
            >= datetime.fromisoformat(validation_start.replace("Z", "+00:00"))
        )
    ]
    label_not_ready_ids = {r["candidate_id"] for r in label_not_ready}
    engineering_censored = [
        r
        for r in training_rows
        if r["outcome_class"] in {"ENGINEERING_INVALID", "EVALUATION_CENSORED"}
    ]
    engineering_censored_ids = {r["candidate_id"] for r in engineering_censored}
    eligible_train = [
        r
        for r in training_rows
        if r["candidate_id"] not in semantic_parent_purged_ids
        and r["candidate_id"] not in label_not_ready_ids
        and r["candidate_id"] not in engineering_censored_ids
    ]

    train_ids = sorted(r["candidate_id"] for r in eligible_train)
    validation_ids = sorted(r["candidate_id"] for r in validation_rows)
    if set(train_ids) & set(validation_ids):
        raise IsolationError("candidate train and validation IDs overlap")
    if {uf.find(cid) for cid in train_ids} & {uf.find(cid) for cid in validation_ids}:
        raise IsolationError("candidate semantic/parent components cross the split")

    payload = {
        "schema_version": "certalpha.candidate-factor-isolation/v1",
        "status": "built",
        "campaign_order": campaigns,
        "training_campaigns": train_campaigns,
        "validation_campaigns": validation_campaigns,
        "validation_start": validation_start,
        "training_candidate_ids": train_ids,
        "validation_candidate_ids": validation_ids,
        "semantic_parent_purged_ids": sorted(semantic_parent_purged_ids),
        "label_not_ready_ids": sorted(label_not_ready_ids),
        "engineering_censored_ids": sorted(engineering_censored_ids),
        "n_records": len(normalized),
        "n_training": len(train_ids),
        "n_validation": len(validation_ids),
        "n_semantic_parent_purged": len(semantic_parent_purged_ids),
        "n_label_not_ready": len(label_not_ready_ids),
        "n_engineering_censored": len(engineering_censored_ids),
        "component_assignments": {
            cid: uf.find(cid) for cid in sorted(seen)
        },
        "rules": list(cfg["rules"]),
    }
    payload["layer_sha256"] = content_hash(payload)
    return payload


def build_dual_isolation_manifest(
    trading_calendar: Sequence[Any],
    *,
    holdout_start: str,
    candidate_records: Sequence[Mapping[str, Any]] = (),
    protocol_path: str | Path | None = None,
) -> dict[str, Any]:
    protocol = load_protocol(protocol_path, historical=True)
    stock_layer = build_stock_date_layer(
        trading_calendar, holdout_start=holdout_start, protocol=protocol
    )
    candidate_layer = build_candidate_factor_layer(candidate_records, protocol=protocol)
    states = protocol["evidence_state_machine"]
    required_execution = list(states["required_model_execution_evidence"])
    satisfied_execution: list[str] = []
    if candidate_layer.get("status") == "built":
        satisfied_execution.append("candidate_factor_layer.status=built")
    missing_execution = [
        item for item in required_execution if item not in satisfied_execution
    ]
    evidence_status = {
        "schema_version": "certalpha.isolation-evidence-status/v1",
        "mechanism_status": states["mechanism_ready_status"],
        "model_validation_status": states["model_incomplete_status"],
        "overall_status": states["mechanism_only_overall_status"],
        "active_model_evidence_eligible": False,
        "allowed_claim": states["allowed_mechanism_claim"],
        "forbidden_claims": list(states["forbidden_until_model_complete"]),
        "required_model_execution_evidence": required_execution,
        "satisfied_model_execution_evidence": satisfied_execution,
        "missing_model_execution_evidence": missing_execution,
        "promotion_rule": (
            "Only an independent execution-evidence verifier may promote this status to "
            f"{states['model_complete_status']}; split construction alone can never promote it."
        ),
    }
    evidence_status["status_sha256"] = content_hash(evidence_status)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "protocol_ref": f"{protocol['protocol_id']}@{protocol['protocol_version']}",
        "protocol_sha256": content_hash(protocol),
        "stock_date_layer": stock_layer,
        "candidate_factor_layer": candidate_layer,
        "sealed_holdout": {
            **protocol["sealed_holdout"],
            "holdout_start": _iso_day(holdout_start, "holdout_start"),
            "access_count": 0,
            "opened": False,
        },
        "evidence_status": evidence_status,
        "leakage_assertions": {
            "stock_date_grouping": "pass",
            "train_test_information_overlap": "zero_by_construction",
            "candidate_component_overlap": "zero_by_construction",
            "candidate_label_maturity": "enforced",
            "holdout_in_development_splits": 0,
            "holdout_feedback": 0,
        },
    }
    payload["manifest_sha256"] = content_hash(payload)
    return payload


def require_model_isolation_validated(
    manifest: Mapping[str, Any],
    promotion_certificate: Mapping[str, Any] | None = None,
    *,
    historical: bool = False,
) -> None:
    """Check archived evidence integrity only. Never confer current eligibility."""
    if not historical:
        raise IsolationError(RETIRED_REASON)
    if promotion_certificate is None:
        raise IsolationError(
            "model isolation validation is incomplete; mechanism readiness is not "
            "model-validation evidence"
        )
    certificate = dict(promotion_certificate)
    got = str(certificate.pop("certificate_sha256", ""))
    if not got or got != content_hash(certificate):
        raise IsolationError("model-isolation promotion certificate hash mismatch")
    if promotion_certificate.get("status") != "MODEL_ISOLATION_VALIDATED":
        raise IsolationError("promotion certificate does not validate model isolation")
    if promotion_certificate.get("mechanism_manifest_sha256") != manifest.get("manifest_sha256"):
        raise IsolationError("promotion certificate is bound to another mechanism manifest")
    items = promotion_certificate.get("eight_evidence_items") or []
    if len(items) != 8 or any(item.get("status") != "PASS" for item in items):
        raise IsolationError("promotion certificate does not pass all eight evidence items")


def validate_dual_isolation_manifest(
    manifest: Mapping[str, Any],
    trading_calendar: Sequence[Any],
    *,
    holdout_start: str,
    candidate_records: Sequence[Mapping[str, Any]] = (),
    protocol_path: str | Path | None = None,
) -> None:
    body = dict(manifest)
    got = str(body.pop("manifest_sha256", ""))
    if not got or got != content_hash(body):
        raise IsolationError("dual-isolation manifest hash mismatch")
    rebuilt = build_dual_isolation_manifest(
        trading_calendar,
        holdout_start=holdout_start,
        candidate_records=candidate_records,
        protocol_path=protocol_path,
    )
    if canonical_json(rebuilt) != canonical_json(dict(manifest)):
        raise IsolationError("dual-isolation manifest does not match deterministic rebuild")


__all__ = [
    "IsolationError",
    "PurgedPositions",
    "build_candidate_factor_layer",
    "build_dual_isolation_manifest",
    "build_stock_date_layer",
    "canonical_json",
    "content_hash",
    "load_protocol",
    "normalize_calendar",
    "purge_positions",
    "require_model_isolation_validated",
    "validate_dual_isolation_manifest",
]
