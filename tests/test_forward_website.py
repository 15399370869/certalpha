import json
import sqlite3

import pytest

from scripts.simulation_dashboard.forward import account_curve, performances


def test_performance_uses_latest_cumulative_journal_without_double_count(tmp_path):
    journal = {'initial_cash_cents': 100000, 'daily': [
        {'date': '2026-11-04', 'equity_cents': 110000},
        {'date': '2026-11-05', 'equity_cents': 105000}], 'trades': [{'side': 'BUY'}]}
    with sqlite3.connect(tmp_path / 'accounts.sqlite3') as db:
        db.execute('CREATE TABLE settlements(day TEXT,account TEXT,body TEXT)')
        old = {**journal, 'daily': journal['daily'][:1]}
        db.execute('INSERT INTO settlements VALUES(?,?,?)', ('2026-11-04', 'a', json.dumps({'journal': old})))
        db.execute('INSERT INTO settlements VALUES(?,?,?)', ('2026-11-05', 'a', json.dumps({'journal': journal})))
    result = performances(tmp_path)
    assert len(result) == 1
    assert result.iloc[0]['累计净收益（%）'] == pytest.approx(5)
    assert result.iloc[0]['最大回撤（%）'] == pytest.approx((105000 / 110000 - 1) * 100)
    assert result.iloc[0]['观察成交日'] == 2
    assert account_curve(tmp_path, 'a')['累计净收益（%）'].tolist() == pytest.approx([10, 5])
    assert account_curve(tmp_path, 'missing').empty


def test_no_settlement_does_not_report_zero_or_positive_return(tmp_path):
    with sqlite3.connect(tmp_path / 'accounts.sqlite3') as db:
        db.execute('CREATE TABLE settlements(day TEXT,account TEXT,body TEXT)')
    assert performances(tmp_path).empty


def test_website_launch_uses_daily_retry_and_suppresses_duplicate_start(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from scripts.simulation_dashboard import forward
    folder = tmp_path / 'after_close_service'
    folder.mkdir()
    monkeypatch.setattr(forward, 'status', lambda path: {
        'running': False, 'session_state': 'READY', 'campaign': str(tmp_path)})
    @contextmanager
    def lock(path):
        yield True
    monkeypatch.setattr(forward, 'exclusive', lock)
    commands = []
    class Process:
        pid = 123
    def launch(command, **kwargs):
        commands.append(command)
        return Process()
    monkeypatch.setattr(forward.subprocess, 'Popen', launch)
    assert forward.start(tmp_path, tmp_path / 'active.json') == 'STARTED'
    assert '--once' not in commands[0]
    assert commands[0][-2:] == ['--retry-minutes', '1']
    assert forward.start(tmp_path, tmp_path / 'active.json') == 'ALREADY_STARTING'
    assert len(commands) == 1
