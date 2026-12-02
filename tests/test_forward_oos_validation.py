"""Maturity, provenance and walk-forward gates for real forward OOS validation."""
import io
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from certalpha import forward_oos_validation as v
from certalpha.forward_oos_validation import content_hash


def _panel(day, prices):
    columns = pd.MultiIndex.from_tuples([("close", stock) for stock in prices])
    return pd.DataFrame([[price for price in prices.values()]],
                        index=[pd.Timestamp(day)], columns=columns)


def _receipt(day, raw):
    core = {"day": day, "stored_panel_sha256": v.sha_bytes(raw)}
    core["sha256"] = content_hash(core)
    return core


def campaign(tmp_path, sessions, prices, signal_days=(), factors=("f1",), horizon=5,
             cost_bps=20.0):
    root = tmp_path / "campaign"
    root.mkdir()
    contract = {
        "schema": "single-factor-forward-accounts/v1",
        "sessions": list(sessions),
        "first_signal_date": sessions[0],
        "factors": [{"id": ident, "expression": "$close", "direction": 1} for ident in factors],
        "label_horizon": horizon,
        "execution": {"top_n": 2, "round_trip_cost_bps": cost_bps},
    }
    contract["sha256"] = content_hash(contract)
    (root / "contract.json").write_text(json.dumps(contract), encoding="utf-8")
    db = sqlite3.connect(root / "accounts.sqlite3")
    db.executescript(
        "CREATE TABLE inputs(day TEXT PRIMARY KEY, receipt TEXT NOT NULL, panel BLOB NOT NULL,"
        " history BLOB NOT NULL, actions TEXT NOT NULL);"
        "CREATE TABLE signals(day TEXT, account TEXT, body TEXT NOT NULL, PRIMARY KEY(day,account));"
    )
    for day in sessions:
        if day not in prices:
            continue
        raw = io.BytesIO()
        _panel(day, prices[day]).to_parquet(raw)
        payload = raw.getvalue()
        db.execute("INSERT INTO inputs VALUES(?,?,?,?,?)",
                   (day, json.dumps(_receipt(day, payload)), payload, payload, "[]"))
    for day in signal_days:
        for ident in factors:
            body = {"day": day, "account": ident, "status": "SIGNAL_SEALED",
                    "scores": {stock: 1.0 for stock in prices[day]}}
            body["sha256"] = content_hash(body)
            db.execute("INSERT INTO signals VALUES(?,?,?)", (day, ident, json.dumps(body)))
    db.commit()
    db.close()
    return root


def sessions(start="2022-01-03", n=8):
    return [(datetime.fromisoformat(start) + timedelta(days=i)).date().isoformat()
            for i in range(n)]


@pytest.fixture
def mature_campaign(tmp_path):
    days = sessions()
    prices = {day: {"000001": 10.0 + i, "000002": 20.0 + i} for i, day in enumerate(days)}
    return campaign(tmp_path, days, prices, signal_days=[days[0]])


def test_labels_stay_pending_before_horizon_session(tmp_path):
    days = sessions()
    prices = {day: {"000001": 10.0 + i, "000002": 20.0 + i} for i, day in enumerate(days[:3])}
    root = campaign(tmp_path, days, prices, signal_days=[days[0]])
    assert v.plan_labels(root)["created"] == 2
    result = v.settle_matured(root)
    assert result["matured"] == 0 and result["pending"] == 2
    assert v.summary(root)["labels"]["matured_through"] is None


def test_label_settles_only_after_maturity_with_cost(mature_campaign):
    v.plan_labels(mature_campaign)
    result = v.settle_matured(mature_campaign)
    assert result["matured"] == 2, result
    gross = (15.0 / 10.0 - 1.0)
    with closing(sqlite3.connect(mature_campaign / v.STORE_NAME)) as db:
        rows = [dict(zip(("status", "gross", "net", "maturity"), r)) for r in db.execute(
            "SELECT status,gross_return,net_return,maturity_day FROM label_events "
            "WHERE seq IN (SELECT MAX(seq) FROM label_events GROUP BY key)")]
    assert all(row["status"] == "MATURED" for row in rows)
    assert all(row["maturity"] == sessions()[5] for row in rows)
    assert any(abs(row["net"] - (gross - 0.0020)) < 1e-12 for row in rows)


def test_missing_session_blocks_and_is_recorded(tmp_path):
    days = sessions()
    prices = {day: {"000001": 10.0 + i} for i, day in enumerate(days)}
    prices.pop(days[3])  # real gap inside the label window
    root = campaign(tmp_path, days, prices, signal_days=[days[0]])
    v.plan_labels(root)
    result = v.settle_matured(root)
    assert result["matured"] == 0 and result["missing"] == 1
    summary = v.summary(root)
    assert summary["labels"]["missing_input"] == 1
    assert any(f["code"] == "MISSING_SESSION" for f in summary["recent_failures"])
    assert summary["gaps"]


def test_missing_price_is_not_carried_forward(tmp_path):
    days = sessions()
    prices = {day: {"000001": 10.0 + i} for i, day in enumerate(days)}
    prices[days[5]]["000001"] = None
    root = campaign(tmp_path, days, prices, signal_days=[days[0]])
    v.plan_labels(root)
    result = v.settle_matured(root)
    assert result["matured"] == 0 and result["missing"] == 1
    assert any(f["code"] == "MISSING_PRICE"
               for f in v.summary(root)["recent_failures"])


def test_backdated_live_capture_is_refused(mature_campaign):
    days = sessions()
    with pytest.raises(ValueError, match="own session"):
        v.record_collection(mature_campaign, kind=v.LIVE, day=days[0], source="test",
                            payload={"x": 1},
                            captured_at=datetime.fromisoformat(days[1] + "T16:00:00+08:00"))


def test_backfill_is_recorded_but_never_counted_as_forward(mature_campaign, monkeypatch):
    days = sessions()
    v.record_collection(mature_campaign, kind=v.BACKFILL, day=days[0], source="vendor",
                        payload={"rows": 2}, backfill_reason="historical catch-up for audit",
                        captured_at=datetime.fromisoformat("2022-02-01T10:00:00+08:00"))
    monkeypatch.setattr(v, "capture_before_close", lambda stamp: False)
    today = v.utcnow().astimezone(v.TZ).date().isoformat()
    if today in days:
        v.record_collection(mature_campaign, kind=v.LIVE, day=today, source="test",
                            payload={"rows": 1})
    summary = v.summary(mature_campaign)
    assert summary["historical_backfill_records"] == 1
    assert summary["forward_as_of"] != days[0]
    assert summary["backfill_is_not_forward_evidence"] is True


def test_backfill_requires_reason(mature_campaign):
    days = sessions()
    with pytest.raises(ValueError, match="explicit reason"):
        v.record_collection(mature_campaign, kind=v.BACKFILL, day=days[0], source="vendor",
                            payload={}, captured_at=datetime.fromisoformat("2022-02-01T10:00:00+08:00"))


def test_folds_keep_purge_and_embargo_boundary(tmp_path):
    days = sessions(n=40)
    prices = {day: {"000001": 10.0} for day in days}
    built = campaign(tmp_path, days, prices)
    expanding = v.plan_folds(built, mode="expanding", prediction_days=[days[20]],
                             purge_sessions=1, embargo_sessions=2, horizon=5, cost_bps=15.0)
    fold = expanding["folds"][0]
    assert expanding["gap"] == 8
    assert days.index(fold["prediction_day"]) - days.index(fold["train_end"]) == 9
    assert days.index(fold["train_end"]) + 5 < days.index(fold["prediction_day"])
    assert fold["train_start"] == days[0]
    rolling = v.plan_folds(built, mode="rolling", prediction_days=[days[30]],
                           purge_sessions=1, embargo_sessions=2, horizon=5,
                           window_sessions=10)
    roll = rolling["folds"][0]
    assert days.index(roll["train_end"]) - days.index(roll["train_start"]) == 9
    with closing(sqlite3.connect(built / v.STORE_NAME)) as db:
        assert db.execute("SELECT COUNT(*) FROM folds").fetchone()[0] == 2
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE folds SET prediction_day=?", (days[0],))


def test_fold_candidates_are_frozen_by_contract_hash(tmp_path):
    days = sessions(n=14)
    prices = {day: {"000001": 10.0} for day in days}
    root = campaign(tmp_path, days, prices)
    planned = v.plan_folds(root, mode="expanding", prediction_days=[days[13]])
    assert planned["folds"][0]["status"] == "FROZEN"
    with closing(sqlite3.connect(root / v.STORE_NAME)) as db:
        sha = db.execute("SELECT candidates_sha256 FROM folds").fetchone()[0]
    assert sha == planned["candidates_sha256"]


def test_tampered_panel_and_labels_are_refused(mature_campaign):
    v.plan_labels(mature_campaign)
    with sqlite3.connect(mature_campaign / "accounts.sqlite3") as db:
        day, raw = db.execute("SELECT day,panel FROM inputs LIMIT 1").fetchone()
        db.execute("UPDATE inputs SET panel=? WHERE day=?", (raw[:-8] + b"\x00" * 8, day))
    with pytest.raises(ValueError, match="altered"):
        v.verify(mature_campaign)
    with sqlite3.connect(mature_campaign / v.STORE_NAME) as db:
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("DELETE FROM label_events")


def test_summary_counts_never_mix_backfill_with_forward(tmp_path):
    days = sessions()
    prices = {day: {"000001": 10.0 + i} for i, day in enumerate(days)}
    root = campaign(tmp_path, days, prices, signal_days=[days[0]])
    v.record_collection(root, kind=v.BACKFILL, day=days[0], source="vendor", payload={"a": 1},
                        backfill_reason="audit replay", captured_at=datetime.fromisoformat("2022-02-01T10:00:00+08:00"))
    v.plan_labels(root)
    v.settle_matured(root)
    summary = v.summary(root)
    assert summary["live_forward_captures"] == 0
    assert summary["forward_as_of"] is None
    assert summary["historical_backfill_records"] == 1
    assert summary["labels"]["matured"] == 1
