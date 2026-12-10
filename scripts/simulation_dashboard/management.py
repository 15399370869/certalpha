"""Recoverable account removal, kept separately from accepted replay ledgers."""
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def dataset_key(entry):
    identity = json.dumps([entry['kind'], str(Path(entry['root']).resolve())], ensure_ascii=False)
    return hashlib.sha256(identity.encode('utf-8')).hexdigest()


@contextmanager
def database(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=15)) as db, db:
        db.executescript('''
            CREATE TABLE IF NOT EXISTS removed_accounts (
                dataset TEXT, account TEXT, removed_at TEXT,
                PRIMARY KEY(dataset, account));
            CREATE TABLE IF NOT EXISTS account_actions (
                id INTEGER PRIMARY KEY, dataset TEXT, account TEXT,
                action TEXT, at TEXT);
        ''')
        yield db


def removed_accounts(path, entry):
    with database(path) as db:
        return {row[0] for row in db.execute(
            'SELECT account FROM removed_accounts WHERE dataset=?', (dataset_key(entry),))}


def change_accounts(path, entry, accounts, *, available, restore=False):
    accounts = sorted(set(accounts))
    if not accounts or not set(accounts) <= set(available):
        raise ValueError('请选择当前回放内的有效因子账户。')
    key = dataset_key(entry)
    at = datetime.now(timezone.utc).isoformat()
    with database(path) as db:
        db.execute('BEGIN IMMEDIATE')
        for account in accounts:
            if restore:
                result = db.execute('DELETE FROM removed_accounts WHERE dataset=? AND account=?', (key, account))
            else:
                result = db.execute('INSERT OR IGNORE INTO removed_accounts VALUES(?,?,?)', (key, account, at))
            if result.rowcount:
                db.execute('INSERT INTO account_actions(dataset,account,action,at) VALUES(?,?,?,?)',
                           (key, account, 'RESTORE' if restore else 'REMOVE', at))


def holding_percentages(positions, equity_cents):
    if not np.isfinite(equity_cents) or equity_cents <= 0:
        raise ValueError('账户总权益必须为正数，才能计算持仓占比。')
    result = positions.copy()
    values = result['market_value_cents'].astype(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('持仓市值异常，无法计算比例。')
    result['equity_pct'] = values / equity_cents * 100
    total = values.sum()
    result['stock_pct'] = values / total * 100 if total > 0 else np.nan
    return result
