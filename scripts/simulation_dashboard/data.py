"""Read accepted replay artifacts without writing to any trading ledger."""
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import date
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


def latest_replay_path(entry):
    if entry.get('id') != 'full-market-20261103':
        return None
    return Path(__file__).resolve().parents[2] / 'certalpha_runs/simulation_dashboard/nov5_replay'


def apply_latest_replay(metrics, report, accounts, capital):
    if report.get('status') != 'RETROSPECTIVE_NOV5_HOLDINGS_MARK_COMPLETED' or report.get('valuation_date') != '2026-11-05':
        raise ValueError('账户概览的新增回放未通过状态或日期检查。')
    updates = pd.DataFrame(accounts)
    if (len(updates) != len(metrics) or updates['account'].duplicated().any()
            or set(updates['account']) != set(metrics['account']) or len(updates) != report['factor_count']):
        raise ValueError('新增回放与已验收账户不一一对应。')
    updates = updates.set_index('account').reindex(metrics['account'])
    if not np.isfinite(updates[['nov4_equity_cny','nov5_equity_cny','cumulative_net_return']].to_numpy(dtype=float)).all():
        raise ValueError('新增回放账户权益无效。')
    if (abs(updates['nov4_equity_cny'].to_numpy() - metrics['equity_cny'].to_numpy()) > .01).any():
        raise ValueError('新增回放的昨日权益与原账本不一致。')
    latest = updates['nov5_equity_cny'].to_numpy(dtype=float)
    if (abs(latest / capital - 1 - updates['cumulative_net_return'].to_numpy(dtype=float)) > 1e-8).any():
        raise ValueError('新增回放的累计收益与净权益不一致。')
    result = metrics.copy()
    result['equity_cny'] = latest
    result['net_return'] = latest / capital - 1
    result['net_return_pct'] = result['net_return'] * 100
    return result


def apply_dated_update(metrics, body, previous_day, capital):
    if body.get('schema') != 'account-replay-update/v1' or body.get('previous_day') != previous_day:
        raise ValueError('后续回测的日期或格式与现有账户不连续。')
    try:
        day = date.fromisoformat(body['day'])
        prior_day = date.fromisoformat(previous_day)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('后续回测的估值日期无效。') from exc
    if day.isoformat() != body['day'] or day <= prior_day:
        raise ValueError('后续回测的估值日期没有向前推进。')
    rows = body.get('accounts')
    if not isinstance(rows, list) or len(rows) != len(metrics):
        raise ValueError('后续回测没有覆盖全部因子账户。')
    frame = pd.DataFrame(rows)
    if not {'account', 'previous_equity_cny', 'equity_cny'} <= set(frame.columns):
        raise ValueError('后续回测缺少账户身份或权益字段。')
    if frame['account'].duplicated().any() or set(frame['account']) != set(metrics['account']):
        raise ValueError('后续回测账户与原账户不一致。')
    frame = frame.set_index('account').reindex(metrics['account'])
    try:
        previous = frame['previous_equity_cny'].to_numpy(dtype=float)
        equity = frame['equity_cny'].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError('后续回测的账户权益必须为数值。') from exc
    if (not np.isfinite(previous).all() or not np.isfinite(equity).all()
            or (abs(previous-metrics['equity_cny'].to_numpy(dtype=float)) > .01).any()
            or (equity <= 0).any()):
        raise ValueError('后续回测的前日权益或当日权益无效。')
    result = metrics.copy()
    result['equity_cny'] = equity
    result['net_return'] = equity / capital - 1
    result['net_return_pct'] = result['net_return'] * 100
    return result


def validate_update_source(body, factor_count):
    reference = body.get('source')
    if not isinstance(reference, dict) or not {'path', 'sha256'} <= set(reference):
        raise ValueError('后续回测缺少来源文件指纹。')
    report = checked_json(reference)
    if (report.get('status') != 'REPLAY_COMPLETED'
            or report.get('formal_forward_evidence') is not False
            or report.get('factor_count') != factor_count
            or report.get('valuation_date', report.get('execution_day')) != body.get('day')):
        raise ValueError('后续回测的来源报告未通过日期、账户数或研究边界检查。')
    return report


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
    prior_metrics = metrics.copy()
    overview_day = summary.get('execution_day', summary.get('first_simulated_execution_day'))
    equity_history = {overview_day: dict(zip(metrics['account'], metrics['equity_cny']))}
    latest = latest_replay_path(entry)
    if latest and (latest / 'nov5_holdings_summary.json').exists():
        report = read_json(latest / 'nov5_holdings_summary.json')
        accounts = read_json(latest / 'nov5_holdings_accounts.json')
        metrics = apply_latest_replay(metrics, report, accounts, contract['execution']['capital_cny'])
        overview_day = report['valuation_date']
        equity_history[overview_day] = dict(zip(metrics['account'], metrics['equity_cny']))
    updates = Path(__file__).resolve().parents[2] / 'certalpha_runs/simulation_dashboard/account_updates'
    if entry.get('id') == 'full-market-20261103' and updates.exists():
        for path in sorted(updates.glob('20??-??-??.json')):
            body = read_json(path)
            if path.stem != body.get('day'):
                raise ValueError('后续回测的文件日期无效或重复。')
            validate_update_source(body, len(metrics))
            metrics = apply_dated_update(metrics, body, overview_day, contract['execution']['capital_cny'])
            overview_day = body['day']
            equity_history[overview_day] = dict(zip(metrics['account'], metrics['equity_cny']))
    return dict(entry=entry, summary=summary, metrics=metrics, prior_metrics=prior_metrics, overview_day=overview_day, equity_history=equity_history, stock_count=stock_count,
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
    token = tuple((name, (root / name).stat().st_mtime_ns, (root / name).stat().st_size) for name in names)
    latest = latest_replay_path(entry)
    if latest and (latest / 'nov5_holdings_summary.json').exists():
        token += tuple((name, (latest / name).stat().st_mtime_ns, (latest / name).stat().st_size)
                       for name in ('nov5_holdings_summary.json', 'nov5_holdings_accounts.json'))
    updates = Path(__file__).resolve().parents[2] / 'certalpha_runs/simulation_dashboard/account_updates'
    if entry.get('id') == 'full-market-20261103' and updates.exists():
        for path in sorted(updates.glob('20??-??-??.json')):
            token += ((path.name, path.stat().st_mtime_ns, path.stat().st_size),)
            source = Path(read_json(path)['source']['path'])
            token += ((str(source), source.stat().st_mtime_ns, source.stat().st_size),)
    return token
