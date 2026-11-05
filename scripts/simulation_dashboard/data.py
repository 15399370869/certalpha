"""Read accepted replay artifacts without writing to any trading ledger."""
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def checked_json(reference):
    path = Path(reference["path"])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference["sha256"]:
        raise ValueError("回放文件已变更，请重新核对验收记录。")
    return json.loads(raw)


def family(account):
    if account.startswith("qlib_alpha158_"):
        return "Alpha158"
    if account.startswith("qlib_alpha360_"):
        return "Alpha360"
    return "挖掘因子"


def sql_connection(root):
    path = Path(root) / "accounts.sqlite3"
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.execute("PRAGMA query_only = ON")
    return connection


def load_snapshot(entry):
    root = Path(entry["root"])
    if entry["kind"] == "json":
        delivery = read_json(root / "delivery.json")
        summary = checked_json(delivery["records"]["replay_summary.json"])
        checked_json(delivery["records"]["ledger_acceptance.json"])
        path = Path(delivery["records"]["account_metrics.csv"]["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != delivery["records"]["account_metrics.csv"]["sha256"]:
            raise ValueError("账户指标与验收记录不一致。")
        metrics = pd.read_csv(path, dtype={"account": str})
        stock_count = summary["stocks"]
        market_count = delivery["universe"]["daily_stocks"]
        contract = checked_json(delivery["historical_contract"])
        acceptance = checked_json(delivery["records"]["ledger_acceptance.json"])
        journal_hashes = {row["account"]: row["sha256"] for row in acceptance["accounts"]}
    else:
        summary = read_json(root / "summary.json")
        records = []
        journal_hashes = {}
        with closing(sql_connection(root / "isolated_account")) as db:
            for account, body in db.execute("SELECT account, body FROM settlements ORDER BY account"):
                body = json.loads(body)
                journal = body["journal"]
                records.append(dict(account=account, net_return=body["summary"]["net_return"],
                    gross_return=body["summary"]["gross_return"], cash_weight=body["summary"]["cash_weight"],
                    fills=len(journal["trades"]), orders=len(journal["orders"]),
                    transaction_cost_cny=body["cost_detail"]["total_cny"]))
                journal_hashes[account] = journal["sha256"]
        metrics = pd.DataFrame(records)
        stock_count = summary["qualified_replay_subset"]
        market_count = summary["market_roster_size"]
        contract = read_json(root / "isolated_account" / "contract.json")
    if summary["status"] != "REPLAY_COMPLETED":
        raise ValueError("该次回放尚未完成结算，请选择已完成的记录。")
    if metrics.empty or metrics["account"].duplicated().any() or len(metrics) != summary["factor_count"]:
        raise ValueError("账户数量或身份未通过核对。")
    numeric = metrics.select_dtypes(include="number")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("账户指标包含缺失或异常数值。")
    metrics["family"] = metrics["account"].map(family)
    metrics["equity_cny"] = contract["execution"]["capital_cny"] * (1 + metrics["net_return"])
    metrics["net_return_pct"] = metrics["net_return"] * 100
    return dict(entry=entry, summary=summary, metrics=metrics, stock_count=stock_count,
        market_count=market_count, signal_day=summary["signal_day"],
        execution_day=summary.get("execution_day", summary.get("first_simulated_execution_day")),
        execution=contract["execution"], contract=contract, journal_hashes=journal_hashes)


def load_account(entry, account, expected_hash):
    root = Path(entry["root"])
    if entry["kind"] == "json":
        body = read_json(root / "historical_ledger" / (account + ".json"))
    else:
        with closing(sql_connection(root / "isolated_account")) as db:
            row = db.execute("SELECT body FROM settlements WHERE account=? ORDER BY day DESC LIMIT 1", (account,)).fetchone()
            if row is None:
                raise ValueError("找不到此账户的结算记录。")
            body = json.loads(row[0])
    if body["journal"]["sha256"] != expected_hash:
        raise ValueError("账户账本与已验收指纹不一致。")
    # Recompute both the fingerprint and cash/position tables using the frozen journal validator.
    from certalpha.trade_journal import validate_journal
    validate_journal(body["journal"])
    return body


def load_orders(entry):
    root = Path(entry["root"])
    if entry["kind"] == "json":
        delivery = read_json(root / "delivery.json")
        reference = delivery["records"]["all_simulated_orders.csv"]
        path = Path(reference["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != reference["sha256"]:
            raise ValueError("订单文件与验收记录不一致。")
        result = pd.read_csv(path, dtype={"instrument": str, "account": str}, keep_default_na=False)
        result["instrument"] = result["instrument"].str.removeprefix("'").str.zfill(6)
    else:
        rows = []
        with closing(sql_connection(root / "isolated_account")) as db:
            for account, raw in db.execute("SELECT account, body FROM settlements"):
                rows.extend(dict(account=account, **row) for row in json.loads(raw)["journal"]["orders"])
        result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["status_label"] = result["status"].map({"FILLED": "完全成交", "PARTIAL": "部分成交", "OUTSTANDING": "挂单等待", "CANCELLED": "已撤销"}).fillna(result["status"])
    result["reason_label"] = result["reason"].map({"NONE": "正常成交", "PARTICIPATION_CAPPED": "参与率限制", "LIMIT_UP": "涨停", "NEW_LISTING": "新股交易规则", "SUSPENDED": "停牌"}).fillna(result["reason"])
    return result


def snapshot_token(entry):
    root = Path(entry["root"])
    names = ["summary.json", "isolated_account/accounts.sqlite3"] if entry["kind"] == "sqlite" else ["delivery.json", "account_metrics.csv", "replay_summary.json"]
    return tuple((name, (root / name).stat().st_mtime_ns, (root / name).stat().st_size) for name in names)
