"""Daily automation for forward OOS sealing and cumulative return refresh.

Runs after the after-close service (or on its own schedule):

1. seal-side bookkeeping: create PENDING labels for every sealed signal;
2. settle only labels whose horizon session is actually captured;
3. append an immutable cumulative-return snapshot built from MATURED labels.

The snapshot never includes pending or missing labels, never carries a stale
price forward and never places orders.  Re-running the same day is a no-op
unless new labels matured, in which case a new version is appended.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import os
import time

from . import forward_oos_validation as v

SNAPSHOT = "forward_oos_cumulative.jsonl"
LATEST = "forward_oos_latest.json"
LOCK = "forward_oos_automation.lock"
LOCK_STALE_SECONDS = 1800


def _now(stamp=None):
    return stamp or datetime.now(timezone.utc)


class _Lock:
    """Create-exclusive lock with a stale takeover, no third-party deps."""

    def __init__(self, path, stale=LOCK_STALE_SECONDS):
        self.path = Path(path)
        self.stale = stale
        self.handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.handle = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(self.handle, str(os.getpid()).encode())
            return True
        except FileExistsError:
            try:
                age = time.time() - self.path.stat().st_mtime
            except OSError:
                age = 0
            if age > self.stale:
                try:
                    self.path.unlink()
                except OSError:
                    return False
                return self.__enter__()
            return False

    def __exit__(self, *exc):
        if self.handle is not None:
            os.close(self.handle)
            self.handle = None
            try:
                self.path.unlink()
            except OSError:
                pass
        return False


def matured_frame(store_conn):
    """Latest MATURED label per key; pending/missing rows are excluded."""
    rows = store_conn.execute(
        "SELECT account,signal_day,net_return FROM label_events WHERE seq IN "
        "(SELECT MAX(seq) FROM label_events GROUP BY key) AND status='MATURED'"
    ).fetchall()
    return [(r["account"], r["signal_day"], float(r["net_return"])) for r in rows]


def cumulative(root):
    """Compound equal-weight mean net return per matured signal day, per account."""
    store_conn = v.store(root)
    try:
        matured = matured_frame(store_conn)
        counts = {row[0]: row[1] for row in store_conn.execute(
            "SELECT status,COUNT(DISTINCT key) FROM label_events WHERE seq IN "
            "(SELECT MAX(seq) FROM label_events GROUP BY key) GROUP BY status")}
    finally:
        store_conn.close()
    by_account = {}
    for account, day, net in matured:
        by_account.setdefault(account, {}).setdefault(day, []).append(net)
    accounts = {}
    curves = {}
    roster = [factor["id"] for factor in v.contract(root).get("factors", [])]
    for account in sorted(set(roster) | set(by_account)):
        days = by_account.get(account, {})
        level = 1.0
        points = []
        for day in sorted(days):
            mean = sum(days[day]) / len(days[day])
            level *= 1.0 + mean
            points.append(dict(day=day, mean_net_return=mean, cumulative=level - 1.0))
        accounts[account] = dict(
            matured_signal_days=len(points),
            matured_labels=sum(len(v_) for v_ in days.values()),
            cumulative_net_return=points[-1]["cumulative"] if points else None,
            last_matured_day=points[-1]["day"] if points else None,
        )
        curves[account] = points
    return dict(accounts=accounts, curves=curves,
                pending=counts.get("PENDING", 0),
                missing_input=counts.get("MISSING_INPUT", 0),
                missing_price=counts.get("MISSING_PRICE", 0))


def _snapshot(root, stamp, settled, summary):
    root = Path(root)
    curve = cumulative(root)
    accounts = curve["accounts"]
    valid = [a["cumulative_net_return"] for a in accounts.values()
             if a["cumulative_net_return"] is not None]
    body = dict(
        schema="forward-oos-cumulative/v1",
        contract_sha256=summary["contract_sha256"],
        forward_as_of=summary["forward_as_of"],
        settled_now=settled,
        labels=summary["labels"],
        accounts=accounts,
        curves=curve["curves"],
        equal_weight_cumulative_net_return=(sum(valid) / len(valid)) if valid else None,
        pending=curve["pending"],
        missing_input=curve["missing_input"],
        missing_price=curve["missing_price"],
        includes_pending=False,
        backfill_excluded=True,
        live_trading_authorized=False,
        claim="Descriptive matured forward labels only; no significance or profitability claim.",
    )
    # The digest covers durable state (not the wall clock or this run's event count),
    # so a same-day re-run is a no-op.
    digest = v.content_hash({k: val for k, val in body.items() if k != "settled_now"})
    body["generated_at_utc"] = _now(stamp).astimezone(timezone.utc).isoformat()
    body["sha256"] = digest
    return body


def _append(root, body):
    root = Path(root)
    journal = root / SNAPSHOT
    digest = body["sha256"]
    previous = None
    if journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            if line.strip():
                previous = json.loads(line)
    if previous and previous.get("sha256") == digest:
        return dict(written=False, snapshot=previous)
    with journal.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(body, ensure_ascii=False, sort_keys=True) + "\n")
    tmp = root / (LATEST + ".tmp")
    tmp.write_text(json.dumps(body, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, root / LATEST)
    return dict(written=True, snapshot=body)


def refresh(root, *, stamp=None, settle=True):
    """Idempotent daily refresh: plan labels, settle matured, append snapshot."""
    root = Path(root)
    with _Lock(root / LOCK) as acquired:
        if not acquired:
            return dict(status="ANOTHER_REFRESH_RUNNING", as_of=None)
        summary_before = v.summary(root)
        planned = v.plan_labels(root)
        settled = v.settle_matured(root) if settle else dict(matured=0, missing=0, pending=0)
        summary = v.summary(root)
        body = _snapshot(root, stamp, dict(planned=planned, settled=settled), summary)
        written = _append(root, body)
        status = "UPDATED" if written["written"] else "NO_CHANGE"
        return dict(status=status, as_of=body["forward_as_of"],
                    matured_now=settled.get("matured", 0),
                    missing_now=settled.get("missing", 0),
                    pending=body["pending"],
                    snapshot_sha256=body["sha256"],
                    accounts={k: a["cumulative_net_return"] for k, a in body["accounts"].items()},
                    earlier_snapshot_present=bool(summary_before["live_forward_captures"] or summary_before["labels"]["matured"]))


def after_attempt(campaign):
    """Hook used by the after-close service; never masks the collection result."""
    try:
        return refresh(campaign)
    except Exception as exc:  # keep the daily collection verdict intact
        try:
            conn = v.store(campaign)
            with conn:
                v.record_failure(conn, "automation", "REFRESH_FAILED",
                                 type(exc).__name__ + ": " + str(exc))
            conn.close()
        except Exception:
            pass
        return dict(status="REFRESH_FAILED", error=type(exc).__name__ + ": " + str(exc))
