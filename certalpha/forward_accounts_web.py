"""Read-only projection of the frozen single-factor campaign for the workbench."""
from contextlib import closing
import json
import logging
from pathlib import Path
import sqlite3

from .evaluation_protocol import content_hash
from .forward_daily_service import checked_active, read

LOG = logging.getLogger(__name__)
DETAIL_LIMIT = 50


def _latest_attempt(campaign):
    path = campaign / "after_close_service" / "latest.json"
    try:
        attempt = read(path)
    except FileNotFoundError:
        return None
    return {key: attempt.get(key) for key in
            ("day", "status", "reason", "state_admission_returncode")}


def _signal_counts(db):
    return {row["account"]: (row["valid"], row["total"] - row["valid"])
            for row in db.execute("""
                SELECT account, COUNT(*) AS total,
                       SUM(CASE WHEN json_extract(body, '$.status') = 'SIGNAL_SEALED'
                                THEN 1 ELSE 0 END) AS valid
                FROM signals GROUP BY account
            """)}


def _settlement(record, contract):
    body = json.loads(record["body"])
    if (body["sha256"] != content_hash({k: v for k, v in body.items() if k != "sha256"})
            or body["contract_sha256"] != contract["sha256"]
            or body["account"] != record["account"] or body["day"] != record["day"]):
        raise ValueError("Settlement identity or digest mismatch")
    return body


def _metrics(body):
    net = body["portfolio"]["net"]
    summary = body["summary"]
    dates = body["journal"]["dates"]
    if not dates or dates[-1] != body["day"] or net["n_days"] != len(dates):
        raise ValueError("Settlement and execution dates do not align")
    ic = body["factor_ic"]
    return {
        "start": dates[0], "end": dates[-1], "execution_days": len(dates),
        "sessions_sha256": content_hash(dates),
        "net_return": summary["net_return"], "max_drawdown": abs(net["max_drawdown"]),
        "turnover": summary["turnover"], "cost_cny": body["cost_detail"]["total_cny"],
        "fill_count": body["portfolio"]["actual_fill_count"],
        "blocked_buys": summary["blocked_buy_count"], "blocked_sells": summary["blocked_sell_count"],
        "rankic_days": ic["n_signal_dates"],
        "rankic": ic["mean_rankic"] if ic["n_signal_dates"] else None,
        "ann_vol": net["ann_vol"] if len(dates) >= 20 else None,
        "sharpe": net["sharpe"] if len(dates) >= 60 and net["ann_vol"] > 0 else None,
    }


def _journal(body):
    journal = body["journal"]
    daily = [{"date": journal["initial_date"], "equity_cny": journal["initial_cash_cents"] / 100}]
    daily.extend({"date": row["date"], "equity_cny": row["equity_cents"] / 100}
                 for row in journal["daily"])
    orders = [row for row in journal["orders"] if row["status"] != "FILLED"]
    fields = ("date", "instrument", "side", "status", "reason", "fill_qty")
    trades = journal["trades"]
    return {
        "daily": daily,
        "orders": [{key: row.get(key) for key in fields} for row in orders[-DETAIL_LIMIT:]],
        "trades": [{key: row.get(key) for key in
                    ("date", "instrument", "side", "fill_qty", "fill_price_cents")}
                   for row in trades[-DETAIL_LIMIT:]],
        "order_count": len(orders), "trade_count": len(trades),
    }


def _view(db, campaign, contract, account):
    factors = {factor["id"]: factor for factor in contract["factors"]}
    if account is not None and account not in factors:
        return {"status": "not_found"}, 404
    counts = _signal_counts(db)
    latest_input = db.execute("SELECT day, receipt FROM inputs ORDER BY day DESC LIMIT 1").fetchone()
    data_day = latest_input["day"] if latest_input else None
    receipt = json.loads(latest_input["receipt"]) if latest_input else None
    if receipt and (receipt["day"] != data_day or
                    receipt["sha256"] != content_hash({key: value for key, value in receipt.items()
                                                      if key != "sha256"})):
        raise ValueError("Latest input receipt identity or digest mismatch")
    data_sha = receipt["sha256"] if receipt else None
    audit = db.execute("SELECT status, body FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
    audit_body = json.loads(audit["body"]) if audit else {}
    failures = audit_body.get("failures") or {}
    attempt = _latest_attempt(campaign)
    blocked = bool(attempt and attempt["day"] and (data_day is None or attempt["day"] > data_day)
                   and attempt["status"] in {"PARTIAL_OR_BLOCKED", "WAITING_EVIDENCE"})
    scope = {
        "contract_sha256": contract["sha256"], "protocol_ref": contract["protocol_ref"],
        "universe_rule": contract["universe_rule"], "execution": contract["execution"],
        "first_signal_date": contract["first_signal_date"], "data_day": data_day,
        "data_sha256": data_sha, "simulation_scope": contract["simulation_scope"],
    }
    rows = []
    detail = None
    selected = [account] if account is not None else factors
    for ident in selected:
        record = db.execute("SELECT account, day, body FROM settlements "
                            "WHERE account = ? ORDER BY day DESC LIMIT 1", (ident,)).fetchone()
        body = _settlement(record, contract) if record else None
        valid, failed = counts.get(ident, (0, 0))
        row = {
            **factors[ident], "valid_signals": valid, "failed_signals": failed,
            "settlement_sha256": body["sha256"] if body else None,
            "metrics": _metrics(body) if body else None,
            "settlement_failed": ident in failures and
                                 (body is None or audit_body.get("day", "") > body["day"]),
        }
        rows.append(row)
        if account is not None:
            detail = {**row, "journal": _journal(body) if body else None}
    return {
        "status": "data_blocked" if blocked else "ready", "scope": scope,
        "attempt": attempt, "account_count": len(factors), "accounts": rows if account is None else [],
        "detail": detail,
    }, 200


def request(active_path: Path, account: str | None = None):
    """Use one SQLite read snapshot and never create or advance a campaign."""
    if not active_path.is_file():
        return {"status": "not_mounted"}, 200
    try:
        _, _, campaign, contract = checked_active(active_path)
        ledger = campaign / "accounts.sqlite3"
        if not ledger.is_file():
            return {"status": "not_mounted"}, 200
        with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            return _view(db, campaign, contract, account)
    except (FileNotFoundError, KeyError, TypeError, ValueError, OSError, sqlite3.Error):
        LOG.exception("Cannot verify frozen forward account artifacts")
        return {"status": "invalid_artifacts"}, 503
