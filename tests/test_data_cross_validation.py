from __future__ import annotations

import copy
import hashlib

import pytest

from certalpha.data_cross_validation import (
    CrossValidationError, SourceObservation, build_validation_report,
    compare_observation_group, load_protocol, verify_report,
)


H = hashlib.sha256(b"fixture").hexdigest()


def _raw(source: str, upstream: str, value, *, obs_id: str,
         authoritative: bool = False, vintage: str = "current_query"):
    return {
        "observation_id": obs_id,
        "source": source,
        "upstream_provider": upstream,
        "source_endpoint": "fixture",
        "security_id": "600000.SH",
        "field": "close",
        "effective_at": "2020-01-02T15:00:00+08:00",
        "available_at": "2020-01-02T15:00:00+08:00",
        "query_asof": "2020-01-02T15:00:00+08:00",
        "retrieved_at_utc": "2026-10-23T10:00:00+00:00",
        "normalized_value": value,
        "unit": "CNY_PER_SHARE",
        "adjustment": "raw",
        "report_period": None,
        "revision_id": None,
        "source_vintage_id": "snap-1" if vintage != "current_query" else None,
        "vintage_evidence_kind": vintage,
        "raw_response_sha256": H,
        "adapter_code_sha256": H,
        "immutable_snapshot": vintage != "current_query",
        "authoritative": authoritative,
        "usage": "validation_only",
    }


def _obs(raw, protocol):
    return SourceObservation.from_mapping(raw, protocol=protocol)


def test_independent_sources_match_but_current_queries_do_not_certify_vintage():
    protocol = load_protocol()
    rows = [
        _obs(_raw("CSMAR_LOCAL", "CSMAR", 10.0, obs_id="c"), protocol),
        _obs(_raw("JOINQUANT_NATIVE", "JQDATA", 10.004, obs_id="j"), protocol),
    ]
    report = build_validation_report(rows, protocol=protocol)
    assert report["status"] == "PASS"
    assert report["current_cross_source_consistency"] == "PASS"
    assert report["authenticated_historical_vintages"] == "NOT_CERTIFIED"
    assert report["production_use_allowed"] is False
    verify_report(report)


def test_joinquant_gta_is_not_independent_from_csmar():
    protocol = load_protocol()
    rows = [
        _obs(_raw("CSMAR_LOCAL", "CSMAR", 10.0, obs_id="c"), protocol),
        _obs(_raw("JOINQUANT_GTA", "CSMAR", 10.0, obs_id="g"), protocol),
    ]
    decision = compare_observation_group(rows, protocol=protocol)
    assert decision["independent_upstream_count"] == 1
    assert decision["decision"] == "INSUFFICIENT_INDEPENDENCE"


def test_disagreement_is_quarantined_not_majority_voted():
    protocol = load_protocol()
    rows = [
        _obs(_raw("CSMAR_LOCAL", "CSMAR", 10.0, obs_id="c"), protocol),
        _obs(_raw("JOINQUANT_NATIVE", "JQDATA", 11.0, obs_id="j"), protocol),
        _obs(_raw("AKSHARE_EASTMONEY", "EASTMONEY", 11.0, obs_id="a"), protocol),
    ]
    report = build_validation_report(rows, protocol=protocol)
    assert report["status"] == "BLOCKED"
    assert report["disagreement_count"] == 1
    assert report["comparisons"][0]["decision"] == "DISAGREEMENT_QUARANTINED"
    assert report["comparisons"][0]["production_value_selected"] is False


def test_authoritative_anchor_wins_only_by_explicit_evidence_not_vote():
    protocol = load_protocol()
    rows = [
        _obs(_raw("CSMAR_LOCAL", "CSMAR", 10.0, obs_id="c"), protocol),
        _obs(_raw("JOINQUANT_NATIVE", "JQDATA", 10.0, obs_id="j"), protocol),
        _obs(_raw("AKSHARE_SSE", "SSE", 9.0, obs_id="s", authoritative=True,
                  vintage="official_filing"), protocol),
    ]
    decision = compare_observation_group(rows, protocol=protocol)
    assert decision["reference_observation_id"] == "s"
    assert decision["decision"] == "DISAGREEMENT_QUARANTINED"
    assert set(decision["mismatch_observation_ids"]) == {"c", "j"}


def test_immutable_official_evidence_can_certify_supplied_scope_vintage():
    protocol = load_protocol()
    rows = [
        _obs(_raw("CSMAR_LOCAL", "CSMAR", 10.0, obs_id="c"), protocol),
        _obs(_raw("AKSHARE_SSE", "SSE", 10.0, obs_id="s", authoritative=True,
                  vintage="official_filing"), protocol),
    ]
    report = build_validation_report(rows, protocol=protocol)
    assert report["authenticated_historical_vintages"] == "PASS"
    assert report["comparisons"][0]["decision"] == "MATCH_WITH_VINTAGE_EVIDENCE"


def test_source_cannot_spoof_upstream_or_enter_production():
    protocol = load_protocol()
    bad = _raw("JOINQUANT_GTA", "JQDATA", 10.0, obs_id="x")
    with pytest.raises(CrossValidationError, match="upstream mismatch"):
        _obs(bad, protocol)
    bad = _raw("JOINQUANT_NATIVE", "JQDATA", 10.0, obs_id="x")
    bad["usage"] = "production"
    with pytest.raises(CrossValidationError, match="cannot feed production"):
        _obs(bad, protocol)


def test_unit_timezone_hash_and_report_tampering_fail_closed():
    protocol = load_protocol()
    for key, value, message in [
        ("unit", "CNY", "normalized"),
        ("effective_at", "2020-01-02", "timezone"),
        ("raw_response_sha256", "bad", "64 lowercase hex"),
    ]:
        raw = _raw("CSMAR_LOCAL", "CSMAR", 10.0, obs_id=key)
        raw[key] = value
        with pytest.raises(CrossValidationError, match=message):
            _obs(raw, protocol)
    rows = [
        _obs(_raw("CSMAR_LOCAL", "CSMAR", 10.0, obs_id="c"), protocol),
        _obs(_raw("JOINQUANT_NATIVE", "JQDATA", 10.0, obs_id="j"), protocol),
    ]
    report = build_validation_report(rows, protocol=protocol)
    tampered = copy.deepcopy(report)
    tampered["status"] = "BLOCKED"
    with pytest.raises(CrossValidationError, match="hash mismatch"):
        verify_report(tampered)
