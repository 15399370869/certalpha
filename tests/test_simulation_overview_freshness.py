import hashlib
import json

import pandas as pd
import pytest

from scripts.publish_account_replay import publish
from scripts.simulation_dashboard.data import apply_dated_update, apply_latest_replay, validate_update_source


def test_overview_uses_continuous_equity_and_checks_prior_ledger():
    old = pd.DataFrame({'account':['a','b'],'equity_cny':[10_200_000,9_900_000],
                        'net_return':[.02,-.01],'net_return_pct':[2,-1]})
    rows = [{'account':'b','nov4_equity_cny':9_900_000,'nov5_equity_cny':10_000_000,'cumulative_net_return':0},
            {'account':'a','nov4_equity_cny':10_200_000,'nov5_equity_cny':10_500_000,'cumulative_net_return':.05}]
    report = {'status':'RETROSPECTIVE_NOV5_HOLDINGS_MARK_COMPLETED','valuation_date':'2026-11-05','factor_count':2}
    latest = apply_latest_replay(old,report,rows,10_000_000)
    assert latest['account'].tolist() == ['a','b']
    assert latest['net_return_pct'].tolist() == pytest.approx([5,0])
    assert old['equity_cny'].tolist() == [10_200_000,9_900_000]
    broken = [dict(rows[0]),dict(rows[1],nov4_equity_cny=10_100_000)]
    with pytest.raises(ValueError, match='昨日权益'):
        apply_latest_replay(old,report,broken,10_000_000)


def test_dated_update_requires_matching_accounts_and_prior_equity(tmp_path, monkeypatch):
    previous = pd.DataFrame({'account': ['a', 'b'], 'equity_cny': [10_200_000, 9_900_000],
                             'net_return': [.02, -.01]})
    source = tmp_path / 'report.json'
    source.write_text(json.dumps({'status': 'REPLAY_COMPLETED', 'formal_forward_evidence': False,
                                  'factor_count': 2, 'valuation_date': '2026-11-06'}), encoding='utf8')
    reference = {'path': str(source), 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    body = {'schema': 'account-replay-update/v1', 'day': '2026-11-06',
            'previous_day': '2026-11-05', 'source': reference,
            'accounts': [{'account': 'b', 'previous_equity_cny': 9_900_000, 'equity_cny': 10_000_000},
                         {'account': 'a', 'previous_equity_cny': 10_200_000, 'equity_cny': 10_500_000}]}
    assert validate_update_source(body, 2)['status'] == 'REPLAY_COMPLETED'
    updated = apply_dated_update(previous, body, '2026-11-05', 10_000_000)
    assert updated['net_return'].tolist() == pytest.approx([.05, 0])
    bad = dict(body, accounts=[body['accounts'][0], dict(body['accounts'][1], previous_equity_cny=10_100_000)])
    with pytest.raises(ValueError, match='前日权益'):
        apply_dated_update(previous, bad, '2026-11-05', 10_000_000)
    with pytest.raises(ValueError, match='不连续'):
        apply_dated_update(previous, body, '2026-11-04', 10_000_000)
    source.write_text('{}', encoding='utf8')
    with pytest.raises(ValueError, match='已变更'):
        validate_update_source(body, 2)


def test_publish_is_append_only(tmp_path, monkeypatch):
    previous = pd.DataFrame({'account': ['a'], 'equity_cny': [10_000_000], 'net_return': [0]})
    source = tmp_path / 'report.json'
    source.write_text(json.dumps({'status': 'REPLAY_COMPLETED', 'formal_forward_evidence': False,
                                  'factor_count': 1, 'valuation_date': '2026-11-06'}), encoding='utf8')
    body = {'schema': 'account-replay-update/v1', 'day': '2026-11-06', 'previous_day': '2026-11-05',
            'source': {'path': str(source), 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()},
            'accounts': [{'account': 'a', 'previous_equity_cny': 10_000_000, 'equity_cny': 10_100_000}]}
    input_path = tmp_path / 'input.json'
    input_path.write_text(json.dumps(body), encoding='utf8')
    snapshot = {'metrics': previous, 'overview_day': '2026-11-05', 'execution': {'capital_cny': 10_000_000}}
    monkeypatch.setattr('scripts.publish_account_replay.load_snapshot', lambda entry: snapshot)
    destination = publish(input_path, {}, tmp_path / 'updates')
    assert json.loads(destination.read_text(encoding='utf8')) == body
    with pytest.raises(FileExistsError):
        publish(input_path, {}, tmp_path / 'updates')
