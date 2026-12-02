"""Automation gates: cumulative returns follow maturity, never pending data."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime

import pytest

from certalpha import forward_oos_automation as a
from certalpha import forward_oos_validation as v
from test_forward_oos_validation import campaign, sessions


def snapshots(root):
    path = root / a.SNAPSHOT
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_immature_campaign_writes_transparent_zero_snapshot(tmp_path):
    days = sessions()
    prices = {day: {"000001": 10.0 + i} for i, day in enumerate(days[:3])}
    root = campaign(tmp_path, days, prices, signal_days=[days[0]])
    result = a.refresh(root)
    assert result["status"] == "UPDATED"
    assert result["matured_now"] == 0 and result["pending"] == 1
    body = snapshots(root)[0]
    assert body["accounts"]["f1"]["cumulative_net_return"] is None
    assert body["includes_pending"] is False
    assert body["backfill_excluded"] is True
    assert body["labels"]["pending"] == 1


def test_cumulative_updates_only_after_maturity_and_is_idempotent(tmp_path):
    days = sessions()
    prices = {day: {"000001": 10.0 + i} for i, day in enumerate(days)}
    root = campaign(tmp_path, days, prices, signal_days=[days[0]], cost_bps=20.0)
    a.refresh(root)
    assert a.refresh(root)["status"] == "NO_CHANGE"
    assert len(snapshots(root)) == 1
    expected = (15.0 / 10.0 - 1.0) - 0.0020
    body = snapshots(root)[0]
    assert body["accounts"]["f1"]["matured_signal_days"] == 1
    assert abs(body["accounts"]["f1"]["cumulative_net_return"] - expected) < 1e-12
    assert body["includes_pending"] is False


def test_missing_session_keeps_cumulative_unchanged_and_is_recorded(tmp_path):
    days = sessions()
    prices = {day: {"000001": 10.0 + i} for i, day in enumerate(days)}
    prices.pop(days[3])
    root = campaign(tmp_path, days, prices, signal_days=[days[0]])
    result = a.refresh(root)
    assert result["matured_now"] == 0 and result["missing_now"] == 1
    body = snapshots(root)[0]
    assert body["missing_input"] == 1
    assert body["accounts"]["f1"]["cumulative_net_return"] is None
    assert any(f["code"] == "MISSING_SESSION" for f in v.summary(root)["recent_failures"])


def test_backfill_collection_never_moves_the_forward_curve(tmp_path):
    days = sessions()
    prices = {day: {"000001": 10.0 + i} for i, day in enumerate(days[:4])}
    root = campaign(tmp_path, days, prices, signal_days=[days[0]])
    a.refresh(root)
    before = snapshots(root)[0]["accounts"]["f1"]["cumulative_net_return"]
    v.record_collection(root, kind=v.BACKFILL, day=days[1], source="vendor", payload={"x": 1},
                        backfill_reason="audit replay",
                        captured_at=datetime.fromisoformat("2022-02-01T10:00:00+08:00"))
    a.refresh(root)
    after = snapshots(root)[0]["accounts"]["f1"]["cumulative_net_return"]
    assert before == after


def test_two_matured_days_compound_in_date_order(tmp_path):
    days = sessions()
    prices = {day: {"000001": 10.0 + 2 * i} for i, day in enumerate(days)}
    root = campaign(tmp_path, days, prices, signal_days=[days[0], days[1]], cost_bps=0.0)
    a.refresh(root)
    body = snapshots(root)[0]
    curve = body["curves"]["f1"]
    assert [point["day"] for point in curve] == [days[0], days[1]]
    r1 = 20.0 / 10.0 - 1.0
    r2 = 22.0 / 12.0 - 1.0
    assert abs(curve[0]["cumulative"] - r1) < 1e-12
    assert abs(curve[1]["cumulative"] - ((1 + r1) * (1 + r2) - 1)) < 1e-12


def test_snapshot_file_is_append_only_and_locked_during_run(tmp_path):
    days = sessions()
    prices = {day: {"000001": 10.0 + i} for i, day in enumerate(days)}
    root = campaign(tmp_path, days, prices, signal_days=[days[0]])
    with a._Lock(root / a.LOCK):
        assert a.refresh(root)["status"] == "ANOTHER_REFRESH_RUNNING"
    a.refresh(root)
    lines = len(snapshots(root))
    a.refresh(root)
    assert len(snapshots(root)) == lines
    with closing(sqlite3.connect(root / v.STORE_NAME)) as db:
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("DELETE FROM label_events WHERE status='MATURED'")
