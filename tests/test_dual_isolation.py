from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from certalpha.dual_isolation import (
    IsolationError,
    build_candidate_factor_layer,
    build_dual_isolation_manifest,
    build_stock_date_layer,
    content_hash,
    load_protocol,
    require_model_isolation_validated,
    validate_dual_isolation_manifest,
)


def _calendar(n: int = 1800) -> list[str]:
    days: list[str] = []
    current = date(2018, 1, 1)
    while len(days) < n:
        if current.weekday() < 5:
            days.append(current.isoformat())
        current += timedelta(days=1)
    return days


def _records() -> list[dict]:
    return [
        {
            "candidate_id": "a",
            "campaign_id": "c1",
            "created_at": "2020-01-02T09:00:00",
            "feature_snapshot_at": "2020-01-02T08:00:00",
            "label_ready_at": "2020-02-01T00:00:00",
            "similarity_cluster": "momentum",
            "parent_candidates": [],
            "outcome_class": "OUTER_REJECTED",
        },
        {
            "candidate_id": "b",
            "campaign_id": "c1",
            "created_at": "2020-01-03T09:00:00",
            "feature_snapshot_at": "2020-01-03T08:00:00",
            "label_ready_at": "2022-02-01T00:00:00",
            "similarity_cluster": "volatility",
            "parent_candidates": [],
            "outcome_class": "SELECT_REJECTED",
        },
        {
            "candidate_id": "c",
            "campaign_id": "c1",
            "created_at": "2020-01-04T09:00:00",
            "feature_snapshot_at": "2020-01-04T08:00:00",
            "label_ready_at": "2020-03-01T00:00:00",
            "similarity_cluster": "liquidity",
            "parent_candidates": [],
            "outcome_class": "ENGINEERING_INVALID",
        },
        {
            "candidate_id": "d",
            "campaign_id": "c2",
            "created_at": "2021-01-02T09:00:00",
            "feature_snapshot_at": "2021-01-02T08:00:00",
            "label_ready_at": "2021-02-01T00:00:00",
            "similarity_cluster": "range",
            "parent_candidates": [],
            "outcome_class": "PORTFOLIO_REJECTED",
        },
        {
            "candidate_id": "e",
            "campaign_id": "c2",
            "created_at": "2021-01-03T09:00:00",
            "feature_snapshot_at": "2021-01-03T08:00:00",
            "label_ready_at": "2021-02-01T00:00:00",
            "similarity_cluster": "value",
            "parent_candidates": [],
            "outcome_class": "OUTER_REJECTED",
        },
        {
            "candidate_id": "v1",
            "campaign_id": "c3",
            "created_at": "2022-01-02T09:00:00",
            "feature_snapshot_at": "2022-01-02T08:00:00",
            "label_ready_at": None,
            "similarity_cluster": "momentum",
            "parent_candidates": [],
        },
        {
            "candidate_id": "v2",
            "campaign_id": "c3",
            "created_at": "2022-01-03T09:00:00",
            "feature_snapshot_at": "2022-01-03T08:00:00",
            "label_ready_at": None,
            "similarity_cluster": "new_family",
            "parent_candidates": ["e"],
        },
    ]


def _assert_no_information_overlap(layer: dict, split: dict) -> None:
    calendar = _calendar()
    position = {d: i for i, d in enumerate(calendar)}
    horizon = layer["label_horizon_trading_days"]
    intervals = [
        (position[item["start"]], position[item["end"]])
        for item in split["test_information_intervals"]
    ]
    for day in split["train_dates"]:
        start = position[day]
        end = min(start + horizon, len(calendar) - 1)
        assert not any(start <= right and end >= left for left, right in intervals)


def test_stock_layer_builds_purged_walk_forward_inner_and_cpcv():
    calendar = _calendar()
    holdout_start = "2023-08-08"
    boundary = calendar.index(holdout_start)
    layer = build_stock_date_layer(calendar, holdout_start=holdout_start)

    assert len(layer["outer_splits"]) == 4
    assert len(layer["inner_splits"]["outer_1"]) == 5
    assert layer["cpcv"]["n_combinations"] == 28
    assert layer["cpcv"]["n_paths"] == 7
    assert len(layer["cpcv"]["splits"]) == 28
    assert len(layer["cpcv"]["paths"]) == 7
    path_split_ids = []
    for path in layer["cpcv"]["paths"]:
        assert path["group_coverage"] == list(range(8))
        assert len(path["split_ids"]) == 4
        assert path["n_oos_segments"] == 8
        path_split_ids.extend(path["split_ids"])
    assert len(path_split_ids) == len(set(path_split_ids)) == 28
    assert layer["holdout_status"] == "sealed_unopened"
    assert layer["holdout_dates_in_splits"] == 0
    assert layer["boundary_label_purged_dates"] == calendar[boundary - 5:boundary]

    for split in layer["outer_splits"]:
        assert max(split["test_dates"]) < holdout_start
        assert max(split["train_dates"]) < min(split["test_dates"])
        _assert_no_information_overlap(layer, split)
    for splits in layer["inner_splits"].values():
        for split in splits:
            _assert_no_information_overlap(layer, split)
    for split in layer["cpcv"]["splits"]:
        assert max(split["test_dates"]) < holdout_start
        _assert_no_information_overlap(layer, split)


def test_candidate_layer_purges_similarity_parent_late_and_engineering_records():
    layer = build_candidate_factor_layer(_records())
    assert layer["training_campaigns"] == ["c1", "c2"]
    assert layer["validation_campaigns"] == ["c3"]
    assert layer["validation_candidate_ids"] == ["v1", "v2"]
    assert layer["training_candidate_ids"] == ["d"]
    assert set(layer["semantic_parent_purged_ids"]) == {"a", "e"}
    assert layer["label_not_ready_ids"] == ["b"]
    assert layer["engineering_censored_ids"] == ["c"]
    train_components = {
        layer["component_assignments"][cid] for cid in layer["training_candidate_ids"]
    }
    validation_components = {
        layer["component_assignments"][cid] for cid in layer["validation_candidate_ids"]
    }
    assert train_components.isdisjoint(validation_components)


def test_candidate_snapshot_after_creation_fails_closed():
    rows = _records()
    rows[0] = {**rows[0], "feature_snapshot_at": "2020-01-02T10:00:00"}
    with pytest.raises(IsolationError, match="feature snapshot"):
        build_candidate_factor_layer(rows)


def test_manifest_rebuild_and_tamper_guard():
    calendar = _calendar()
    holdout_start = "2023-08-08"
    manifest = build_dual_isolation_manifest(
        calendar, holdout_start=holdout_start, candidate_records=_records()
    )
    validate_dual_isolation_manifest(
        manifest, calendar, holdout_start=holdout_start, candidate_records=_records()
    )
    status = manifest["evidence_status"]
    assert status["mechanism_status"] == "MECHANISM_READY"
    assert status["model_validation_status"] == "MODEL_ISOLATION_NOT_VALIDATED"
    assert status["overall_status"] == "MECHANISM_ONLY"
    assert status["active_model_evidence_eligible"] is False
    assert status["satisfied_model_execution_evidence"] == [
        "candidate_factor_layer.status=built"
    ]
    with pytest.raises(IsolationError, match="mechanism readiness"):
        require_model_isolation_validated(manifest, historical=True)
    certificate = {
        "status": "MODEL_ISOLATION_VALIDATED",
        "mechanism_manifest_sha256": manifest["manifest_sha256"],
        "eight_evidence_items": [
            {"item": i, "status": "PASS"} for i in range(1, 9)
        ],
    }
    certificate["certificate_sha256"] = content_hash(certificate)
    with pytest.raises(IsolationError, match="DUAL_ISOLATION_RETIRED"):
        require_model_isolation_validated(manifest, certificate)
    require_model_isolation_validated(manifest, certificate, historical=True)
    certificate["eight_evidence_items"][0]["status"] = "FAIL"
    with pytest.raises(IsolationError, match="hash mismatch"):
        require_model_isolation_validated(manifest, certificate, historical=True)
    manifest["stock_date_layer"]["outer_splits"][0]["n_train_dates"] += 1
    with pytest.raises(IsolationError, match="hash mismatch"):
        validate_dual_isolation_manifest(
            manifest, calendar, holdout_start=holdout_start, candidate_records=_records()
        )


def test_calendar_and_holdout_guards_fail_closed():
    calendar = _calendar()
    with pytest.raises(IsolationError, match="strictly increasing"):
        build_stock_date_layer(calendar[:20] + [calendar[19]] + calendar[20:],
                               holdout_start="2023-08-08")
    with pytest.raises(IsolationError, match="registered sealed boundary"):
        build_stock_date_layer(calendar, holdout_start="2030-01-01")


def test_archived_protocol_bound_the_one_shot_holdout_guard():
    protocol = load_protocol(historical=True)
    holdout = protocol["sealed_holdout"]
    assert holdout["one_shot"] is True
    assert holdout["guard"] == "certalpha.holdout.ensure_seal"
    assert holdout["feedback_to_search_or_model"] is False
    assert "candidate_shortlist_hash" in holdout["required_frozen_bindings"]
    states = protocol["evidence_state_machine"]
    assert states["active_evidence_requires_model_complete"] is True
    assert "模型已经通过双层隔离验证" in states["forbidden_until_model_complete"]


def test_retired_protocol_has_no_current_default():
    with pytest.raises(IsolationError, match="DUAL_ISOLATION_RETIRED"):
        load_protocol()


def test_current_inventory_has_no_retired_isolation_entrypoints():
    from scripts.audit_project_lookahead_certification import MODEL_CHAINS
    assert "dual_isolation_Ridge" not in MODEL_CHAINS
    assert "scripts/run_ordered_validation.py" in MODEL_CHAINS["candidate_selection"]
    retired = {"scripts/run_candidate_isolation_campaign.py", "scripts/run_dual_isolation_ridge.py"}
    assert retired.isdisjoint(path for paths in MODEL_CHAINS.values() for path in paths)
