import io
import json

import pytest
from openpyxl import Workbook
from certalpha.data_import import DataStore, api_request, read_table


def test_csmar_aliases_units_and_idempotent_save(tmp_path):
    store = DataStore(tmp_path)
    preview = store.inspect('Stkcd,Trddt,Clsprc,Dnshrtrd\n000001,20261103,10.20,2'.encode('utf-8-sig'), 'daily.csv', 'daily')
    assert preview['columns'][2]['suggestions'][0]['target'] == 'close'
    mapping = {f'c{i}': {'target': target, 'unit': unit} for i, (target, unit) in enumerate([('security_code', ''), ('trade_date', ''), ('close', '元/股'), ('volume', '手')])}
    body = dict(preview_id=preview['id'], mapping=mapping, metadata={'source': 'fixture v1'}, name='行情字段')
    result = store.check(body)
    assert result['issue_count'] == 0 and result['normalized_sample'][0]['volume'] == '200'
    saved = store.check(body, True)
    assert store.check(body, True) == saved and not saved['formal_use_allowed']
    assert saved['input_sha256'] and saved['rule_sha256']


def test_unconfirmed_units_duplicate_target_and_invalid_values(tmp_path):
    store = DataStore(tmp_path)
    preview = store.inspect(b'code,date,close\n1,2026-02-30,NaN\n000001,2026-01-01,-1', 'a.csv', 'daily')
    body = dict(preview_id=preview['id'], mapping={'c0': {'target': 'security_code'}, 'c1': {'target': 'trade_date'}, 'c2': {'target': 'close'}}, metadata={})
    report = store.check(body)
    assert report['status'] == 'BLOCKED' and report['valid_rows'] == 0
    assert any(i['reason'] == '单位待确认' for i in report['issues'])
    with pytest.raises(ValueError, match='同一字段'):
        store.check({**body, 'mapping': {'c0': {'target': 'close'}, 'c1': {'target': 'close'}}})
    with pytest.raises(ValueError, match='不存在'):
        store.check({**body, 'mapping': {'c99': {'target': 'close'}}})


def test_financial_dates_currencies_scope_and_negative_profit(tmp_path):
    store = DataStore(tmp_path)
    preview = store.inspect('代码,报告期,公告日,净利润\n000001,2025-12-31,2026-03-20,-20'.encode('gb18030'), 'finance.csv', 'financial')
    body = dict(preview_id=preview['id'], mapping={'c0': {'target': 'security_code'}, 'c1': {'target': 'report_period'}, 'c2': {'target': 'announcement_date'}, 'c3': {'target': 'net_profit', 'unit': '万元'}}, metadata={'source': 'fixture', 'currency': 'CNY', 'statement_scope': 'consolidated'})
    assert store.check(body)['normalized_sample'][0]['net_profit'] == '-200000'
    missing = store.check({**body, 'metadata': {'source': 'fixture'}})
    assert {i['field'] for i in missing['issues']} >= {'currency', 'statement_scope'}
    earlier = store.inspect('代码,报告期,公告日,净利润\n000001,2025-12-31,2025-01-01,-20'.encode(), 'f.csv', 'financial')
    assert any('早于报告期' in i['reason'] for i in store.check({**body, 'preview_id': earlier['id']})['issues'])


def test_ohlc_duplicates_and_full_row_validation(tmp_path):
    store = DataStore(tmp_path)
    preview = store.inspect(b'code,date,high,low,close\n000001,2026-11-03,9,10,11\n000001,2026-11-03,12,10,11', 'a.csv', 'daily')
    mapping = {f'c{i}': {'target': t, 'unit': '元/股' if i >= 2 else ''} for i, t in enumerate(['security_code', 'trade_date', 'high', 'low', 'close'])}
    report = store.check(dict(preview_id=preview['id'], mapping=mapping, metadata={'source': 'fixture'}))
    assert any(i['row'] == 3 and i['field'] == 'identity' for i in report['issues'])
    assert any(i['field'] == 'high' for i in report['issues'])


def test_excel_dates_zeroes_and_header_rejections():
    from datetime import datetime
    book = Workbook(); sheet = book.active
    sheet.append(['code', 'date', 'close']); sheet.append([1, datetime(2026, 11, 3), 10])
    sheet['A2'].number_format = '000000'; buffer = io.BytesIO(); book.save(buffer)
    headers, rows = read_table(buffer.getvalue(), 'a.xlsx')
    assert rows[0][:2] == ['000001', '2026-11-03']
    with pytest.raises(ValueError, match='重复'):
        read_table(b'code,code\n000001,000002', 'a.csv')
    with pytest.raises(ValueError, match='字段名'):
        read_table(b'000001,2026-11-03\n000002,2026-11-04', 'a.csv')
    with pytest.raises(ValueError, match='列数'):
        read_table(b'code,date,close\n000001,2026-11-03', 'a.csv')


def test_ai_headers_only_receipt_and_untrusted_targets(tmp_path, monkeypatch):
    store = DataStore(tmp_path); preview = store.inspect(b'foo,bar\nSECRET,PRIVATE', 'x.csv', 'daily')
    class Model:
        identity = {'requested_model': 'test'}
        def chat(self, system, user):
            assert 'SECRET' not in user and 'PRIVATE' not in user
            return '{"mapping":{"c0":"security_code"}}'
    monkeypatch.setattr('certalpha.task_llm.client', lambda *a, **k: Model())
    result = api_request('suggest', {'preview_id': preview['id']}, tmp_path, {'api_key': 'test'})
    assert result['proposals'] == {'c0': 'security_code'}
    body = dict(preview_id=preview['id'], name='AI草稿', mapping={}, metadata={'ai_suggestion_id': result['receipt_id']})
    assert store.check(body, True)['ai_suggestion']['model']['requested_model'] == 'test'
    with pytest.raises(ValueError, match='回执'):
        store.check({**body, 'metadata': {'ai_suggestion_id': 'forged'}}, True)


def test_immutable_preview_rule_change_blocks_save(tmp_path, monkeypatch):
    store = DataStore(tmp_path); preview = store.inspect(b'code,date\n000001,20261103', 'a.csv', 'daily')
    monkeypatch.setattr('certalpha.data_import.rule_hash', lambda: 'changed')
    with pytest.raises(ValueError, match='规则已更新'):
        store.check(dict(preview_id=preview['id'], mapping={}, metadata={}))


def test_checks_rows_beyond_visible_samples(tmp_path):
    store = DataStore(tmp_path)
    raw = 'code,date,close\n' + '\n'.join(f'000001,2026-11-{i:02d},{"NaN" if i == 7 else "10"}' for i in range(1, 8))
    preview = store.inspect(raw.encode(), 'long.csv', 'daily')
    assert len(preview['columns'][2]['samples']) == 5
    report = store.check(dict(preview_id=preview['id'], metadata={'source': 'fixture'}, mapping={
        'c0': {'target': 'security_code'}, 'c1': {'target': 'trade_date'}, 'c2': {'target': 'close', 'unit': '元/股'}}))
    assert report['status'] == 'BLOCKED' and any(i['row'] == 8 for i in report['issues'])
    assert report['valid_rows'] == 6
