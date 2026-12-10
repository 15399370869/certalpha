"""Immutable report history and strictly scoped observational follow-up."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/simulation_dashboard'))
from review import digest, finish, replay_review
from review_sources import receipt, read_bound
from review_store import compare, records, save, verify
from review import generate_commentary


@pytest.fixture
def report():
    data = dict(metrics=pd.DataFrame([dict(account='a', net_return=.01, equity_cny=10100000,
                transaction_cost_cny=800)]), overview_day='2026-11-05', execution_day='2026-11-04',
                signal_day='2026-11-03', stock_count=5223, market_count=5223,
                equity_history={'2026-11-04': {}, '2026-11-05': {}},
                contract={'sha256': 'a'*64}, entry={'id': 'full', 'root': '/registered'})
    return replay_review(data, pd.DataFrame())


def rehash(report):
    report.pop('report_sha256', None)
    return finish(report)


def test_read_does_not_create_a_report_database(tmp_path):
    path = tmp_path / 'missing/reviews.sqlite3'
    assert records(path) == [] and not path.parent.exists()


def test_save_deduplicates_and_search_preserves_saved_content(tmp_path, report):
    path = tmp_path / 'reviews.sqlite3'
    ident, first = save(path, report)
    assert first
    assert save(path, report) == (ident, False)
    rows = records(path, kind='historical_replay', search='2026-11-05')
    assert len(rows) == 1 and rows[0]['report'] == report
    assert records(path, search='not-present') == []
    assert records(path, kind='prospective') == []


def test_simultaneous_save_is_one_record(tmp_path, report):
    path = tmp_path / 'reviews.sqlite3'
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: save(path, report), range(4)))
    assert sum(created for _, created in results) == 1
    assert len(records(path)) == 1


def test_tampered_archive_is_rejected_without_hiding_failure(tmp_path, report):
    path = tmp_path / 'reviews.sqlite3'
    save(path, report)
    changed = deepcopy(report)
    changed['facts'][0]['value'] = 999
    with sqlite3.connect(path) as db:
        db.execute('UPDATE reports SET body=?', (json.dumps(changed),))
    with pytest.raises(ValueError, match='归档记录指纹'):
        records(path)


def test_wrong_report_hash_and_unbound_ai_never_saved(tmp_path, report):
    path = tmp_path / 'reviews.sqlite3'
    changed = deepcopy(report)
    changed['state_label'] = '已确认有效'
    with pytest.raises(ValueError):
        save(path, changed)
    report['model_commentary'] = dict(status='UNREVIEWED', source_report_sha256='wrong', notes=[])
    with pytest.raises(ValueError):
        save(path, report)
    assert not path.exists()


def test_model_commentary_is_preserved_as_a_separate_snapshot(tmp_path, report):
    path = tmp_path / 'reviews.sqlite3'
    first, _ = save(path, report)
    note = deepcopy(report)
    note['model_commentary'] = dict(status='UNREVIEWED', source_report_sha256=report['report_sha256'],
                                  conclusion_ids=['check_period'], notes=[dict(text='请核对估值区间与结算日期。', fact_ids=['valuation_days'])])
    second, _ = save(path, note)
    assert first != second and len(records(path)) == 2
    assert next(r for r in records(path) if r['id'] == first)['report']['model_commentary'] is None


@pytest.mark.parametrize('field,value', [('kind','prospective'), ('contract_sha256','other'),
                                        ('dataset','other'), ('account','other'), ('account_set_sha256','other')])
def test_incompatible_protocol_and_account_scopes_are_not_compared(report, field, value):
    current = deepcopy(report)
    if field == 'kind':
        current[field] = value
    else:
        current['scope'][field] = value
    current = rehash(current)
    assert compare(report, current)['compatible'] is False


def test_same_date_is_not_a_new_forward_sample(report):
    result = compare(report, report)
    assert result['compatible'] and not result['observation_advanced']
    assert '尚未增加' in result['message']


def test_later_observation_uses_percentage_points_and_does_not_promote_effectiveness(report):
    current = deepcopy(report)
    current['scope']['valuation_day'] = '2026-11-06'
    item = next(f for f in current['facts'] if f['id'] == 'net_return')
    item.update(value=.015, as_of='2026-11-06')
    current = rehash(current)
    result = compare(report, current)
    assert result['compatible'] and result['observation_advanced']
    assert next(r for r in result['rows'] if r['事实'] == item['label'])['变化'] == '+0.50 个百分点'
    assert current['formal_delta_u'] is None and current['effectiveness'] == 'NOT_ESTABLISHED'
    assert not compare(current, report)['compatible']


def test_raw_material_tampering_and_unregistered_path_are_blocked(tmp_path):
    root = tmp_path / 'registered'
    root.mkdir()
    path = root / 'source.json'
    path.write_text('{"value":1}', encoding='utf-8')
    ref, raw = receipt(path, 'source', 'snapshot')
    assert read_bound(ref, [root]) == raw
    with pytest.raises(ValueError, match='登记材料目录'):
        read_bound(ref, [tmp_path / 'other'])
    path.write_text('{"value":2}', encoding='utf-8')
    with pytest.raises(ValueError, match='指纹不一致'):
        read_bound(ref, [root])


def test_receipt_does_not_accept_executables(tmp_path):
    path = tmp_path / 'untrusted.py'
    path.write_text('print(1)', encoding='utf-8')
    with pytest.raises(ValueError):
        receipt(path, 'not-data', 'snapshot')


def test_integrity_repair_is_bounded_and_never_accepts_invented_facts(report):
    class Client:
        model = 'test'
        calls = 0
        def chat(self, system, user):
            self.calls += 1
            return json.dumps({'notes': [dict(text='收益还需要继续积累观察样本。', fact_ids=['invented'])]})
    client = Client()
    with pytest.raises(ValueError):
        generate_commentary(report, client)
    assert client.calls == 2


def test_integrity_repair_accepts_valid_json_only_after_validation(report):
    class Client:
        model = 'test'
        calls = 0
        def chat(self, system, user):
            self.calls += 1
            if self.calls == 1:
                return 'Not a report'
            assert '上一次返回内容未通过校验' in user
            return '```json\n' + json.dumps({'notes': [dict(conclusion_id='check_period')]}) + '\n```'
    output = generate_commentary(report, Client())
    assert output['generation_attempts'] == 2 and output['status'] == 'UNREVIEWED'
