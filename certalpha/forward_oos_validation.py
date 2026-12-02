"""Real forward out-of-sample validation ledger (append-only, maturity gated).

The existing paper-account ledger (``factor_forward_accounts``) seals signals and
simulates daily fills.  It does not, by itself, answer the out-of-sample question
"has this signal's forward label matured yet?".  This module adds that missing
layer without touching the sealed account tables:

* every collection attempt is classified as ``LIVE_FORWARD`` or
  ``HISTORICAL_BACKFILL``; backfill can never be reported as forward evidence;
* raw payload bytes, capture time, data as-of time, source, mapping hash and
  failure receipts are stored verbatim;
* a signal's label is ``PENDING`` until the horizon session is actually captured,
  and a missing session blocks settlement instead of reusing an older close;
* walk-forward folds (expanding or rolling) record the frozen candidate set hash,
  the training information set, purge/embargo distance, prediction day and cost.

Nothing here places orders, selects candidates after seeing outcomes, or claims
profitability.  All reads of the account ledger are read-only.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import hashlib
import io
import json
import sqlite3

import numpy as np
import pandas as pd

try:  # shared canonical hashing with the frozen account ledger
    from .evaluation_protocol import content_hash
except Exception:  # pragma: no cover - clean checkout without the optional stack
    def content_hash(value):
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

TZ = ZoneInfo("Asia/Shanghai")
LIVE = "LIVE_FORWARD"
BACKFILL = "HISTORICAL_BACKFILL"
KINDS = (LIVE, BACKFILL)
STORE_NAME = "forward_oos.sqlite3"


def utcnow():
    return datetime.now(timezone.utc)


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def _dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _local_day(stamp):
    return stamp.astimezone(TZ).date().isoformat()


def campaign_root(path):
    root = Path(path)
    if not (root / "contract.json").exists():
        raise ValueError("not a forward account campaign: contract.json missing")
    if not (root / "accounts.sqlite3").exists():
        raise ValueError("not a forward account campaign: accounts.sqlite3 missing")
    return root


def contract(root):
    body = json.loads((Path(root) / "contract.json").read_text(encoding="utf-8"))
    core = {k: v for k, v in body.items() if k != "sha256"}
    if body.get("sha256") != content_hash(core):
        raise ValueError("contract content changed")
    sessions = body.get("sessions") or []
    if not sessions or sessions != sorted(set(sessions)):
        raise ValueError("contract sessions must be unique and increasing")
    return body


def store(root):
    """Open (creating if needed) the append-only validation store."""
    db = sqlite3.connect(Path(root) / STORE_NAME, timeout=10)
    db.row_factory = sqlite3.Row
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS collections(
            seq INTEGER PRIMARY KEY,
            kind TEXT NOT NULL CHECK(kind IN ('LIVE_FORWARD','HISTORICAL_BACKFILL')),
            day TEXT NOT NULL,
            data_asof TEXT,
            captured_at_utc TEXT NOT NULL,
            source TEXT NOT NULL,
            mapping_sha256 TEXT NOT NULL,
            payload_sha256 TEXT NOT NULL,
            payload BLOB,
            status TEXT NOT NULL,
            error TEXT,
            recorded_at_utc TEXT NOT NULL,
            UNIQUE(kind, day, source, payload_sha256)
        );
        CREATE TABLE IF NOT EXISTS label_events(
            seq INTEGER PRIMARY KEY,
            key TEXT NOT NULL,
            signal_day TEXT NOT NULL,
            account TEXT NOT NULL,
            stock TEXT NOT NULL,
            horizon INTEGER NOT NULL,
            maturity_day TEXT,
            status TEXT NOT NULL,
            gross_return REAL,
            net_return REAL,
            cost_bps REAL,
            start_price REAL,
            end_price REAL,
            evidence_sha256 TEXT NOT NULL,
            at_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS folds(
            fold_id TEXT PRIMARY KEY,
            mode TEXT NOT NULL CHECK(mode IN ('expanding','rolling')),
            train_start TEXT NOT NULL,
            train_end TEXT NOT NULL,
            info_set_end TEXT NOT NULL,
            purge_sessions INTEGER NOT NULL,
            embargo_sessions INTEGER NOT NULL,
            horizon INTEGER NOT NULL,
            prediction_day TEXT NOT NULL,
            candidates_sha256 TEXT NOT NULL,
            cost_bps REAL NOT NULL,
            created_at_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS failures(
            seq INTEGER PRIMARY KEY,
            at_utc TEXT NOT NULL,
            scope TEXT NOT NULL,
            code TEXT NOT NULL,
            detail TEXT NOT NULL
        );
        CREATE TRIGGER IF NOT EXISTS no_delete_collections
            BEFORE DELETE ON collections BEGIN SELECT RAISE(ABORT,'forward evidence is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS no_update_collections
            BEFORE UPDATE ON collections BEGIN SELECT RAISE(ABORT,'forward evidence is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS no_delete_label_events
            BEFORE DELETE ON label_events BEGIN SELECT RAISE(ABORT,'forward labels are append-only'); END;
        CREATE TRIGGER IF NOT EXISTS no_update_label_events
            BEFORE UPDATE ON label_events BEGIN SELECT RAISE(ABORT,'forward labels are append-only'); END;
        CREATE TRIGGER IF NOT EXISTS no_delete_folds
            BEFORE DELETE ON folds BEGIN SELECT RAISE(ABORT,'frozen folds are immutable'); END;
        CREATE TRIGGER IF NOT EXISTS no_update_folds
            BEFORE UPDATE ON folds BEGIN SELECT RAISE(ABORT,'frozen folds are immutable'); END;
        """
    )
    return db


def record_failure(db, scope, code, detail):
    db.execute(
        "INSERT INTO failures(at_utc,scope,code,detail) VALUES(?,?,?,?)",
        (utcnow().isoformat(), scope, code, detail),
    )
    db.commit()


def record_collection(root, *, kind, day, source, payload, mapping=None,
                      data_asof=None, captured_at=None, status="OK", error=None,
                      backfill_reason=None):
    """Store one raw collection receipt, verbatim, with its provenance.

    ``LIVE_FORWARD`` receipts must be captured on the session they describe;
    a backdated live receipt is refused rather than relabelled.
    """
    root = campaign_root(root)
    if kind not in KINDS:
        raise ValueError("collection kind must be one of " + ", ".join(KINDS))
    day = str(day)
    if day not in contract(root)["sessions"]:
        raise ValueError("collection day is outside the frozen calendar")
    if captured_at is None:
        captured = utcnow()
    elif isinstance(captured_at, datetime):
        captured = captured_at if captured_at.tzinfo else captured_at.replace(tzinfo=TZ)
    else:
        raise ValueError("captured_at must be a datetime")
    local_day = _local_day(captured)
    if kind == LIVE:
        if local_day != day:
            raise ValueError("live forward capture must happen on its own session; "
                             "backdated data belongs to HISTORICAL_BACKFILL")
        if status == "OK" and capture_before_close(captured):
            raise ValueError("live forward capture before the session close")
    else:
        if status == "OK" and not backfill_reason:
            raise ValueError("historical backfill requires an explicit reason")
        if day >= local_day:
            raise ValueError("historical backfill must precede the capture date")
    raw = payload if isinstance(payload, (bytes, bytearray)) else _dumps(payload).encode("utf-8")
    mapping_sha = content_hash(mapping or {})
    db = store(root)
    with db:
        db.execute(
            "INSERT OR IGNORE INTO collections(kind,day,data_asof,captured_at_utc,source,"
            "mapping_sha256,payload_sha256,payload,status,error,recorded_at_utc) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (kind, day, data_asof, captured.isoformat(), source, mapping_sha,
             sha_bytes(raw), bytes(raw), status, error, utcnow().isoformat()),
        )
        row = db.execute(
            "SELECT * FROM collections WHERE kind=? AND day=? AND source=? AND payload_sha256=?",
            (kind, day, source, sha_bytes(raw)),
        ).fetchone()
    if status != "OK":
        record_failure(db, "collection", "COLLECTION_FAILED",
                       f"{kind} {day} {source}: {error or 'unspecified'}")
    db.close()
    return dict(kind=row["kind"], day=row["day"], status=row["status"],
                payload_sha256=row["payload_sha256"], mapping_sha256=row["mapping_sha256"],
                captured_at_utc=row["captured_at_utc"])


def capture_before_close(stamp):
    local = stamp.astimezone(TZ)
    return (local.hour, local.minute) < (15, 30)


def _read_accounts(root):
    path = Path(root) / "accounts.sqlite3"
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=10)
    db.row_factory = sqlite3.Row
    return db


def _panel_bytes(root, day):
    db = _read_accounts(root)
    try:
        row = db.execute("SELECT receipt,panel FROM inputs WHERE day=?", (day,)).fetchone()
    finally:
        db.close()
    if row is None:
        return None, None
    receipt = json.loads(row["receipt"])
    if receipt.get("sha256") != content_hash({k: v for k, v in receipt.items() if k != "sha256"}):
        raise ValueError("input receipt altered for " + day)
    if sha_bytes(row["panel"]) != receipt.get("stored_panel_sha256"):
        raise ValueError("stored panel altered for " + day)
    return receipt, pd.read_parquet(io.BytesIO(row["panel"]))


def sealed_signals(root):
    """Read sealed signals (immutable table) and validate their receipts."""
    db = _read_accounts(root)
    try:
        rows = list(db.execute("SELECT day,account,body FROM signals ORDER BY day,account"))
    finally:
        db.close()
    out = []
    for row in rows:
        body = json.loads(row["body"])
        if body.get("sha256") != content_hash({k: v for k, v in body.items() if k != "sha256"}):
            raise ValueError("signal altered: %s/%s" % (row["day"], row["account"]))
        out.append(body)
    return out


def _sessions(root):
    return contract(root)["sessions"]


def plan_labels(root, horizon=None):
    """Create PENDING label records for every sealed signal, never settling them."""
    root = campaign_root(root)
    c = contract(root)
    horizon = int(horizon if horizon is not None else c.get("label_horizon", 5))
    if horizon < 1:
        raise ValueError("label horizon must be positive")
    sessions = c["sessions"]
    db = store(root)
    created = 0
    for body in sealed_signals(root):
        if body.get("status") != "SIGNAL_SEALED":
            continue
        day = body["day"]
        if day not in sessions:
            record_failure(db, "label", "SIGNAL_DAY_NOT_IN_CALENDAR", day)
            continue
        pos = sessions.index(day) + horizon
        maturity = sessions[pos] if pos < len(sessions) else None
        if maturity is None:
            record_failure(db, "label", "CALENDAR_TRUNCATED",
                           f"{day}/{body['account']}: horizon {horizon} beyond frozen calendar")
        for stock in sorted(body.get("scores") or {}):
            key = f"{day}|{body['account']}|{stock}|{horizon}"
            exists = db.execute("SELECT 1 FROM label_events WHERE key=? LIMIT 1", (key,)).fetchone()
            if exists:
                continue
            db.execute(
                "INSERT INTO label_events(key,signal_day,account,stock,horizon,maturity_day,status,"
                "evidence_sha256,at_utc) VALUES(?,?,?,?,?,?,?,?,?)",
                (key, day, body["account"], stock, horizon, maturity, "PENDING",
                 body["sha256"], utcnow().isoformat()),
            )
            created += 1
    db.commit()
    db.close()
    return dict(created=created, horizon=horizon)


def _close(panel, stock):
    for column in (("close", stock), ("close",)):
        if column in panel.columns:
            series = panel[column]
            value = series.iloc[-1] if len(series) else np.nan
            return None if pd.isna(value) else float(value)
    return None


def _latest(db, key):
    return db.execute(
        "SELECT * FROM label_events WHERE key=? ORDER BY seq DESC LIMIT 1", (key,)
    ).fetchone()


def settle_matured(root, cost_bps=None):
    """Settle only labels whose horizon session is present; everything else stays PENDING."""
    root = campaign_root(root)
    c = contract(root)
    sessions = c["sessions"]
    cost = float(cost_bps if cost_bps is not None
                 else (c.get("execution") or {}).get("round_trip_cost_bps", 0.0))
    if cost < 0:
        raise ValueError("round-trip cost cannot be negative")
    db = store(root)
    pending = list(db.execute(
        "SELECT key,signal_day,account,stock,horizon,maturity_day FROM label_events "
        "WHERE seq IN (SELECT MAX(seq) FROM label_events GROUP BY key) "
        "AND status IN ('PENDING','MISSING_INPUT') AND maturity_day IS NOT NULL"))
    captured = _input_days(root)
    matured = missing = still = 0
    for row in pending:
        key = row["key"]
        start_day, end_day = row["signal_day"], row["maturity_day"]
        span = sessions[sessions.index(start_day):sessions.index(end_day) + 1]
        absent = [d for d in span if d not in captured]
        if absent:
            # A horizon session that has not happened yet is simply immature.
            # It becomes a real gap only once a later session was captured.
            if not captured or max(captured) <= absent[0]:
                still += 1
                continue
            db.execute(
                "INSERT INTO label_events(key,signal_day,account,stock,horizon,maturity_day,status,"
                "evidence_sha256,at_utc) VALUES(?,?,?,?,?,?,?,?,?)",
                (key, start_day, row["account"], row["stock"], row["horizon"], end_day,
                 "MISSING_INPUT", content_hash({"absent": absent, "span": span}),
                 utcnow().isoformat()),
            )
            record_failure(db, "label", "MISSING_SESSION",
                           f"{key}: no capture for {','.join(absent)}; not filled with older data")
            missing += 1
            continue
        start_receipt, start_panel = _panel_bytes(root, start_day)
        end_receipt, end_panel = _panel_bytes(root, end_day)
        p0 = _close(start_panel, row["stock"])
        p1 = _close(end_panel, row["stock"])
        if p0 is None or p1 is None:
            db.execute(
                "INSERT INTO label_events(key,signal_day,account,stock,horizon,maturity_day,status,"
                "evidence_sha256,at_utc) VALUES(?,?,?,?,?,?,?,?,?)",
                (key, start_day, row["account"], row["stock"], row["horizon"], end_day,
                 "MISSING_PRICE", content_hash({"start": start_receipt["sha256"],
                                                "end": end_receipt["sha256"]}),
                 utcnow().isoformat()),
            )
            record_failure(db, "label", "MISSING_PRICE",
                           f"{key}: close missing at {start_day if p0 is None else end_day}; "
                           f"no carry-forward of stale prices")
            missing += 1
            continue
        gross = p1 / p0 - 1.0
        net = gross - cost / 1e4
        db.execute(
            "INSERT INTO label_events(key,signal_day,account,stock,horizon,maturity_day,status,"
            "gross_return,net_return,cost_bps,start_price,end_price,evidence_sha256,at_utc) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (key, start_day, row["account"], row["stock"], row["horizon"], end_day,
             "MATURED", gross, net, cost, p0, p1,
             content_hash({"start": start_receipt["sha256"], "end": end_receipt["sha256"],
                           "start_price": p0, "end_price": p1, "cost_bps": cost}),
             utcnow().isoformat()),
        )
        matured += 1
    db.commit()
    still = db.execute(
        "SELECT COUNT(*) FROM label_events WHERE seq IN "
        "(SELECT MAX(seq) FROM label_events GROUP BY key) AND status='PENDING'").fetchone()[0]
    db.close()
    return dict(matured=matured, missing=missing, pending=still, cost_bps=cost)


def _input_days(root):
    db = _read_accounts(root)
    try:
        return {row[0] for row in db.execute("SELECT day FROM inputs")}
    finally:
        db.close()


def plan_folds(root, *, mode="expanding", prediction_days=None, purge_sessions=0,
               embargo_sessions=2, horizon=None, cost_bps=None, window_sessions=252):
    """Freeze walk-forward folds and their information sets.

    ``train_end`` is placed ``horizon + purge + embargo`` sessions before the
    prediction day, so no training label window can overlap the prediction.
    """
    root = campaign_root(root)
    c = contract(root)
    sessions = c["sessions"]
    horizon = int(horizon if horizon is not None else c.get("label_horizon", 5))
    purge = int(purge_sessions)
    embargo = int(embargo_sessions)
    if mode not in ("expanding", "rolling"):
        raise ValueError("mode must be expanding or rolling")
    if purge < 0 or embargo < 0:
        raise ValueError("purge/embargo cannot be negative")
    cost = float(cost_bps if cost_bps is not None
                 else (c.get("execution") or {}).get("round_trip_cost_bps", 0.0))
    candidates = [f["id"] for f in c.get("factors", [])]
    candidates_sha = content_hash({"ids": candidates, "contract": c["sha256"]})
    gap = horizon + purge + embargo
    targets = prediction_days or [d for d in sessions if d >= c["first_signal_date"]]
    db = store(root)
    created = []
    for day in targets:
        if day not in sessions:
            raise ValueError("prediction day outside frozen calendar: " + day)
        pos = sessions.index(day)
        end_pos = pos - gap - 1
        if end_pos < 0:
            continue
        train_start_pos = 0 if mode == "expanding" else max(0, end_pos - int(window_sessions) + 1)
        train_start, train_end = sessions[train_start_pos], sessions[end_pos]
        if sessions.index(train_end) + horizon >= pos:
            raise ValueError("training labels overlap the prediction day")
        fold_id = f"{mode}-{day}"
        existing = db.execute("SELECT * FROM folds WHERE fold_id=?", (fold_id,)).fetchone()
        if existing:
            created.append(dict(fold_id=fold_id, status="EXISTS"))
            continue
        db.execute(
            "INSERT INTO folds(fold_id,mode,train_start,train_end,info_set_end,purge_sessions,"
            "embargo_sessions,horizon,prediction_day,candidates_sha256,cost_bps,created_at_utc) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (fold_id, mode, train_start, train_end, train_end, purge, embargo, horizon,
             day, candidates_sha, cost, utcnow().isoformat()),
        )
        created.append(dict(fold_id=fold_id, train_start=train_start, train_end=train_end,
                            prediction_day=day, candidates_sha256=candidates_sha,
                            status="FROZEN"))
    db.commit()
    db.close()
    return dict(mode=mode, gap=gap, folds=created, candidates_sha256=candidates_sha)


def summary(root):
    """Descriptive counts only; never mixes backfill with forward evidence."""
    root = campaign_root(root)
    c = contract(root)
    sessions = c["sessions"]
    db = store(root)
    live = db.execute("SELECT COUNT(*) FROM collections WHERE kind=? AND status='OK'",
                      (LIVE,)).fetchone()[0]
    backfill = db.execute("SELECT COUNT(*) FROM collections WHERE kind=?",
                          (BACKFILL,)).fetchone()[0]
    failed = db.execute("SELECT COUNT(*) FROM collections WHERE status!='OK'").fetchone()[0]
    asof_row = db.execute("SELECT MAX(day) FROM collections WHERE kind=? AND status='OK'",
                          (LIVE,)).fetchone()
    forward_asof = asof_row[0]
    labels = {row[0]: row[1] for row in db.execute(
        "SELECT status,COUNT(DISTINCT key) FROM label_events GROUP BY status")}
    matured_through = db.execute(
        "SELECT MAX(maturity_day) FROM label_events WHERE status='MATURED'").fetchone()[0]
    folds = db.execute("SELECT COUNT(*) FROM folds").fetchone()[0]
    failures = db.execute("SELECT COUNT(*) FROM failures").fetchone()[0]
    recent = [dict(code=r["code"], scope=r["scope"], detail=r["detail"])
              for r in db.execute("SELECT scope,code,detail FROM failures ORDER BY seq DESC LIMIT 20")]
    db.close()
    captured = _input_days(root)
    window_end = max(captured) if captured else None
    gaps = [d for d in sessions if window_end and d <= window_end and d not in captured]
    blockers = []
    if not live:
        blockers.append("no LIVE_FORWARD capture yet; pending labels cannot mature")
    if gaps:
        blockers.append(f"{len(gaps)} session(s) missing inside the forward window")
    if labels.get("MISSING_INPUT") or labels.get("MISSING_PRICE"):
        blockers.append("immature labels blocked by missing data (kept pending, not filled)")
    return dict(
        contract_sha256=c["sha256"],
        forward_as_of=forward_asof,
        live_forward_captures=live,
        historical_backfill_records=backfill,
        failed_collections=failed,
        labels=dict(pending=labels.get("PENDING", 0), matured=labels.get("MATURED", 0),
                    missing_input=labels.get("MISSING_INPUT", 0),
                    missing_price=labels.get("MISSING_PRICE", 0),
                    matured_through=matured_through),
        frozen_folds=folds,
        gaps=gaps,
        failures=failures,
        recent_failures=recent,
        blockers=blockers,
        backfill_is_not_forward_evidence=True,
        live_trading_authorized=False,
        claim="Descriptive forward observations only; no profitability or significance claim.",
    )


def inspect(root):
    """Read-only snapshot of a campaign; writes nothing (safe on production data)."""
    root = campaign_root(root)
    c = contract(root)
    sessions = c["sessions"]
    horizon = int(c.get("label_horizon", 5))
    days = sorted(_input_days(root))
    signals = sealed_signals(root)
    pending = matured = 0
    latest_signal = None
    for body in signals:
        if body.get("status") != "SIGNAL_SEALED":
            continue
        day = body["day"]
        latest_signal = max(latest_signal or day, day)
        if day not in sessions:
            continue
        pos = sessions.index(day) + horizon
        maturity = sessions[pos] if pos < len(sessions) else None
        count = len(body.get("scores") or {})
        if maturity and maturity in days:
            matured += count
        else:
            pending += count
    return dict(
        campaign=str(Path(root).resolve()),
        contract_sha256=c["sha256"],
        forward_as_of=days[-1] if days else None,
        captured_sessions=len(days),
        sealed_signal_days=len({b["day"] for b in signals if b.get("status") == "SIGNAL_SEALED"}),
        latest_signal_day=latest_signal,
        label_horizon=horizon,
        matured_labels=matured,
        pending_labels=pending,
        gaps=[d for d in sessions if days and d <= days[-1] and d not in days],
        read_only=True,
        claim="Descriptive forward observation status only; no profitability claim.",
    )


def verify(root):
    """Re-verify every stored receipt and panel byte against its hash."""
    root = campaign_root(root)
    db = store(root)
    checked = 0
    for row in db.execute("SELECT payload_sha256,payload FROM collections"):
        if row["payload"] is not None and sha_bytes(row["payload"]) != row["payload_sha256"]:
            raise ValueError("collection payload altered")
        checked += 1
    db.close()
    days = _input_days(root)
    for day in sorted(days):
        _panel_bytes(root, day)
    sealed_signals(root)
    return dict(collections=checked, input_days=len(days), ok=True)
