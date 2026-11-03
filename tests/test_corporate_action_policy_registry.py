from pathlib import Path

from certalpha import pit_data


def test_fractional_policy_registry_is_local_hashed_evidence():
    path = pit_data.CORPORATE_ACTION_POLICY_REGISTRY
    assert path.is_file()
    assert path.parent == Path(__file__).resolve().parents[1] / "docs" / "evidence" / "corporate_action_rounding_v1"


def test_300015_csmar_action_binds_event_specific_policy():
    payload = pit_data.get_corporate_actions(
        codes=["300015"], start="2022-07-11", end="2022-07-11")
    row = next(x for x in payload["rows"] if x["instrument"] == "300015")
    assert row["fractional_policy"] == "market_tail_floor_lower_bound"
    assert row["source_ref"] == "300015-2022-068-p3-tail-allocation"
    assert len(row["source_sha256"]) == 64
    assert "cash_in_lieu_price_cents" not in row


def test_002049_csmar_action_binds_event_specific_policy():
    payload = pit_data.get_corporate_actions(
        codes=["002049"], start="2022-08-24", end="2022-08-24")
    row = next(x for x in payload["rows"] if x["instrument"] == "002049")
    assert row["fractional_policy"] == "market_tail_floor_lower_bound"
    assert row["source_ref"] == "002049-2022-distribution-b095-tail-allocation"
    assert row["split_numerator"] == 699999
    assert row["split_denominator"] == 500000
