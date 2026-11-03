import json
from datetime import datetime, timezone

import pytest

from certalpha import prospective_log as p


def sample():
    return {"candidate_id": "demo", "expression": "close", "hypothesis": "test only",
            "expected_direction": "positive", "universe": "test", "data_source": "CSMAR",
            "label_definition": {"horizon": 5}, "signal_timing": "after_close",
            "entry_time": "next_open", "exit_time": "t+5_close", "preprocessing": "none",
            "cost_tradability": "test", "metrics_thresholds": {"metric": "test"},
            "failure_criteria": ["test"], "trial_budget": 1, "code_sha256": "a" * 64,
            "protocol_sha256": "b" * 64, "data_policy": "test", "start_date": "2026-10-23",
            "end_date": "2026-11-30", "random_seed": 0}


def test_freeze_then_same_day_and_immutable(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "_now", lambda: datetime(2026, 10, 22, 8, tzinfo=timezone.utc))
    contract = sample()
    p.freeze(tmp_path, contract)
    with pytest.raises(FileExistsError):
        p.freeze(tmp_path, contract)
    artifact = tmp_path / "signal.json"
    artifact.write_text('{"000001": 1.0}', encoding="utf-8")
    monkeypatch.setattr(p, "_now", lambda: datetime(2026, 10, 23, 8, tzinfo=timezone.utc))
    p.record_signal(tmp_path, artifact, "2026-10-23", "2026-10-23", "a" * 64, "b" * 64)
    with pytest.raises(FileExistsError):
        p.record_signal(tmp_path, artifact, "2026-10-23", "2026-10-23", "a" * 64, "b" * 64)
    report = p.status(tmp_path)
    assert report["historical"]["metrics"] is None
    assert report["prospective"]["metrics"] is None
    assert report["prospective"]["observations"][0]["status"] == "UNVERIFIED_OBSERVATION"


def test_rejects_retroactive_future_data_and_mismatched_bindings(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "_now", lambda: datetime(2026, 10, 22, 8, tzinfo=timezone.utc))
    old = sample()
    old["start_date"] = "2026-10-22"
    with pytest.raises(p.TrackingError):
        p.freeze(tmp_path, old)
    p.freeze(tmp_path, sample())
    artifact = tmp_path / "signal.json"
    artifact.write_text('{"000001": 1.0}', encoding="utf-8")
    monkeypatch.setattr(p, "_now", lambda: datetime(2026, 10, 23, 8, tzinfo=timezone.utc))
    for args in [("2026-10-22", "2026-10-22", "a" * 64),
                 ("2026-10-23", "2026-10-24", "a" * 64),
                 ("2026-10-23", "2026-10-23", "c" * 64)]:
        with pytest.raises(p.TrackingError):
            p.record_signal(tmp_path, artifact, *args, "b" * 64)


def test_contract_tampering_and_nonfinite_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "_now", lambda: datetime(2026, 10, 22, 8, tzinfo=timezone.utc))
    p.freeze(tmp_path, sample())
    artifact = tmp_path / "signal.json"
    artifact.write_text('{"000001": NaN}', encoding="utf-8")
    monkeypatch.setattr(p, "_now", lambda: datetime(2026, 10, 23, 8, tzinfo=timezone.utc))
    with pytest.raises(p.TrackingError):
        p.record_signal(tmp_path, artifact, "2026-10-23", "2026-10-23", "a" * 64, "b" * 64)
    path = tmp_path / "contract.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["contract"]["expression"] = "changed"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(p.TrackingError):
        p.status(tmp_path)


def test_rejects_before_close_and_detects_signal_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "_now", lambda: datetime(2026, 10, 22, 8, tzinfo=timezone.utc))
    p.freeze(tmp_path, sample())
    assert p.status(tmp_path)["prospective"]["status"] == "NOT_STARTED"
    artifact = tmp_path / "signal.json"
    artifact.write_text('{"000001": 1}', encoding="utf-8")
    monkeypatch.setattr(p, "_now", lambda: datetime(2026, 10, 23, 6, tzinfo=timezone.utc))
    with pytest.raises(p.TrackingError):
        p.record_signal(tmp_path, artifact, "2026-10-23", "2026-10-23", "a" * 64, "b" * 64)
    monkeypatch.setattr(p, "_now", lambda: datetime(2026, 10, 23, 8, tzinfo=timezone.utc))
    p.record_signal(tmp_path, artifact, "2026-10-23", "2026-10-23", "a" * 64, "b" * 64)
    path = tmp_path / "signals" / "2026-10-23.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["signals"]["000001"] = 100
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(p.TrackingError):
        p.status(tmp_path)
