"""Website access to the existing frozen daily pipeline and its real ledger."""
import json
import os
import re
from pathlib import Path
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timezone

import pandas as pd

from certalpha.forward_daily_service import checked_active, exclusive, ledger_status, now, session_state
from certalpha.forward_signal_timing import market_day,deadline,overnight
from certalpha.forward_publication import candidate_progress


def status(active_path):
    active, runtime, campaign, contract = checked_active(active_path)
    folder = campaign / 'after_close_service'
    latest_path = folder / 'latest.json'
    latest = json.loads(latest_path.read_text('utf-8')) if latest_path.exists() else None
    day = market_day(contract,now())
    with exclusive(folder / 'service.lock') as idle:
        running = not idle
    logs = sorted((folder / day).glob('attempt_*'), key=lambda p: p.stat().st_mtime)
    progress = []
    if logs:
        progress = [{'stage': p.stem, 'bytes': p.stat().st_size} for p in logs[-1].glob('*.log')]
    sources = []
    fallback = campaign / 'fallback_sources' / day / 'latest.json'
    if fallback.exists():
        for name, record in json.loads(fallback.read_text('utf-8')).get('results', {}).items():
            sources.append({'样本类型': name + ' 全市场快照', '已获取': record.get('captured', 0),
                            '应获取': record.get('requested', 0)})
    for folder, label in [('dated_sources', '逐股带日期行情'), ('mcp_required', '复权与公司行动查询')]:
        receipt = campaign / folder / day / 'latest.json'
        if receipt.exists():
            record = json.loads(receipt.read_text('utf-8'))
            sources.append({'样本类型': label, '已获取': record.get('captured', 0), '应获取': record.get('requested', 0)})
    primary = campaign / 'primary_gap_sources' / day
    if primary.exists():
        captured_jobs = {p.parent.parent.name for p in primary.glob('*/attempt_*/success.json')}
        sources.append({'样本类型': '补充数据查询（本日累计）', '已获取': len(captured_jobs), '应获取': None})
    if logs:
        dated_log = logs[-1] / 'dated.log'
        if dated_log.exists() and not (campaign / 'dated_sources' / day / 'latest.json').exists():
            counts = re.findall(r'dated captures (\d+) / (\d+)', dated_log.read_text('utf-8', errors='replace'))
            if counts:
                sources.append({'样本类型': '逐股带日期行情（进行中）', '已获取': int(counts[-1][0]), '应获取': int(counts[-1][1])})
    ledger = ledger_status(campaign)
    actual_first_signal = ledger["first_sealed_day"]
    try:
        pending = candidate_progress(active_path,day)
    except (OSError,ValueError,KeyError) as exc:
        pending = {'error':str(exc)}
    return {'day': day, 'session_state': session_state(contract, now()), 'running': running,
            'next_session': next((d for d in contract['sessions'] if d > day), None),
            'ledger': ledger, 'latest': latest, 'progress': progress, 'sources': sources,
            'campaign': str(campaign), 'contract_sha256': contract['sha256'],
            'pending': pending,
            'history_window': contract['warmup_sessions'], 'history_policy': contract.get('history_policy',{}),
            'first_signal_date': contract['first_signal_date'],
            'original_planned_first_signal_date': active.get('original_planned_first_signal_date',contract['first_signal_date']),
            'unsealed_planned_signal_dates': active.get('unsealed_planned_signal_dates',[]),
            'actual_first_signal_date': actual_first_signal,
            'seal_deadline': deadline(contract,day).strftime('%Y-%m-%d %H:%M') if overnight(contract) else None,
            'first_execution_date': next((d for d in contract['sessions'] if d>contract['first_signal_date']),None)}


def start(root, active_path):
    snapshot = status(active_path)
    if snapshot['running'] or (snapshot.get('pending') or {}).get('running'):
        return 'ALREADY_RUNNING'
    if snapshot['session_state'] != 'READY':
        return snapshot['session_state']
    folder = Path(snapshot['campaign']) / 'after_close_service'
    with exclusive(folder / 'website.lock') as acquired:
        if not acquired:
            return 'ALREADY_STARTING'
        marker = folder / 'website_launch.json'
        stamp = datetime.now(timezone.utc)
        if marker.exists():
            previous = json.loads(marker.read_text('utf-8'))
            if (stamp - datetime.fromisoformat(previous['at'])).total_seconds() < 60:
                return 'ALREADY_STARTING'
        tag = stamp.strftime('%Y%m%dT%H%M%S%f')
        log_path = folder / ('website_' + tag + '.log')
        with log_path.open('x', encoding='utf-8') as stream:
            process = subprocess.Popen([sys.executable, '-u', str(Path(root) / 'scripts/forward_recovery_daily.py')],
                cwd=root, stdout=stream, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        marker.write_text(json.dumps({'at': stamp.isoformat(), 'pid': process.pid, 'log': str(log_path)}), encoding='utf-8')
    return 'STARTED'


def performances(campaign):
    rows = []
    path = (Path(campaign) / 'accounts.sqlite3').resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(path, uri=True)) as db:
        for account, raw in db.execute('''SELECT account,body FROM settlements
            WHERE (account,day) IN (SELECT account,MAX(day) FROM settlements GROUP BY account)'''):
            body = json.loads(raw)
            journal = body['journal']
            daily = journal['daily']
            if not daily:
                continue
            initial = journal['initial_cash_cents']
            equities = pd.Series([initial] + [r['equity_cents'] for r in daily], dtype=float)
            rows.append({'因子账户': account, '最近结算': daily[-1]['date'],
                '累计净收益（%）': (equities.iloc[-1] / initial - 1) * 100,
                '最大回撤（%）': (equities / equities.cummax() - 1).min() * 100,
                '观察成交日': len(daily), '净权益（元）': equities.iloc[-1] / 100,
                '累计成交笔数': len(journal.get('trades', []))})
    return pd.DataFrame(rows)


def account_curve(campaign, account):
    path = (Path(campaign) / 'accounts.sqlite3').resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(path, uri=True)) as db:
        row = db.execute('SELECT body FROM settlements WHERE account=? ORDER BY day DESC LIMIT 1', (account,)).fetchone()
    if row is None:
        return pd.DataFrame()
    journal = json.loads(row[0])['journal']
    return pd.DataFrame([{'日期': r['date'], '累计净收益（%）': (r['equity_cents'] / journal['initial_cash_cents'] - 1) * 100}
                         for r in journal['daily']]).set_index('日期')
