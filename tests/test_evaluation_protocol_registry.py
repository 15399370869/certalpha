from __future__ import annotations

import copy

import pandas as pd
import pytest

from certalpha.evaluation_protocol import (
    ProtocolRegistryError,
    REQUIRED_FIELDS,
    STAGES,
    assert_protocol_binding,
    bind_protocol,
    default_protocol_ref,
    get_protocol,
    list_protocols,
    protocol_differences,
    registry_summary,
)


def test_registry_covers_all_stages_and_required_fields():
    summary = registry_summary()
    assert set(summary["defaults"]) == set(STAGES)
    assert len(summary["registry_hash"]) == 64
    refs = set()
    for proto in summary["protocols"]:
        assert set(REQUIRED_FIELDS).issubset(proto)
        assert proto["status"] == "registered"
        assert len(proto["protocol_hash"]) == 64
        assert proto["protocol_ref"] not in refs
        refs.add(proto["protocol_ref"])
    assert set(summary["defaults"].values()).issubset(refs)


def test_stage_defaults_are_explicit_versions():
    for stage in STAGES:
        ref = default_protocol_ref(stage)
        assert "@" in ref
        assert get_protocol(ref)["stage"] == stage


def test_protocol_binding_rejects_tampering_and_stage_mismatch():
    binding = bind_protocol(
        default_protocol_ref("prescreen"),
        universe_id="hs300", universe_type="snapshot_padded",
        data_source="static", date_start="2020-01-01", date_end="2023-08-31",
        code_hash="a" * 64, data_hash="b" * 64,
    )
    assert_protocol_binding(binding, stage="prescreen", actuals={
        "universe_id": "hs300", "date_end": "2023-08-31",
    })
    changed = copy.deepcopy(binding)
    changed["protocol"]["top_k"]["value"] = 999
    with pytest.raises(ProtocolRegistryError, match="协议快照"):
        assert_protocol_binding(changed, stage="prescreen")
    with pytest.raises(ProtocolRegistryError, match="评价阶段"):
        assert_protocol_binding(binding, stage="confirm")
    with pytest.raises(ProtocolRegistryError, match="运行名实不符"):
        assert_protocol_binding(binding, actuals={"universe_id": "zz1000"})


def test_binding_rejects_unregistered_universe_and_date_escape():
    ref = default_protocol_ref("prescreen")
    with pytest.raises(ProtocolRegistryError, match="不允许 universe_id"):
        bind_protocol(ref, universe_id="made_up", universe_type="none",
                      data_source="static", date_start="2020-01-01",
                      date_end="2020-12-31")
    with pytest.raises(ProtocolRegistryError, match="运行终点越界"):
        bind_protocol(ref, universe_id="hs300", universe_type="snapshot_padded",
                      data_source="static", date_start="2020-01-01",
                      date_end="2023-09-01")


def test_a500_descriptive_exception_is_explicit_not_silent_override():
    ref = default_protocol_ref("prescreen")
    binding = bind_protocol(
        ref, universe_id="a500", universe_type="post_launch_descriptive",
        data_source="csmar", date_start="2024-09-23", date_end="2026-10-20",
    )
    assert binding["runtime"]["universe_id"] == "a500"
    assert "描述性" in binding["protocol"]["date_range"]["exceptions"][0]["rule"]


def test_protocol_difference_matrix_exposes_semantic_differences():
    rows = protocol_differences()
    by_field = {r["field"]: r for r in rows}
    assert by_field["top_k"]["same"] is False
    assert by_field["cost_model"]["same"] is False
    assert by_field["entry_time"]["same"] is False


def test_prescreen_turnover_receives_the_same_universe_mask(monkeypatch):
    from certalpha import prescreen as ps

    dates = pd.date_range("2020-01-01", periods=30, freq="B")
    cols = [f"S{i:02d}" for i in range(40)]
    row = list(range(40, 0, -1))
    factor = pd.DataFrame([row] * len(dates), index=dates, columns=cols)
    returns = pd.DataFrame([[x / 1000 for x in row]] * len(dates),
                           index=dates, columns=cols)
    mask = pd.DataFrame([[False] * 5 + [True] * 35] * len(dates),
                        index=dates, columns=cols)
    seen = {}

    def fake_turnover(_factor, n_top=30, universe_mask=None):
        seen["mask"] = universe_mask
        return {"mean_daily_turnover": 0.0, "mean_turnover_days": 0.0,
                "median": 0.0, "p95": 0.0, "n_valid_days": 29,
                "n_zero_days": 29, "n_rebalance_days": 0,
                "first_day_excluded": 1}

    monkeypatch.setattr(ps, "turnover_stats", fake_turnover)
    ps.prescreen(lambda _p: factor, factor, returns,
                 thresholds=ps.PrescreenThresholds(min_abs_rankic=0.0,
                                                   min_icir=-1.0,
                                                   min_coverage=0.0),
                 info_metrics=False, universe_mask=mask)
    assert seen["mask"] is mask


def test_all_protocols_can_roundtrip_from_list():
    for proto in list_protocols():
        ref = f"{proto['protocol_id']}@{proto['protocol_version']}"
        assert get_protocol(ref) == proto
