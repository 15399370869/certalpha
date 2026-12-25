from scripts import workspace_server as ws


def test_advice_uses_record_and_never_fabricates_scope(monkeypatch):
    monkeypatch.setattr(ws, '_read_report_snapshot', lambda _: {
        'status': 'rejected', 'kind': 'prescreen',
        'factor': {'name': 'example', 'expression': 'rank(close)'},
        'reason': '覆盖不足', 'metrics': {'rankic': 0.012, 'coverage': 0.45},
    })
    monkeypatch.setattr(ws, '_run_history_row', lambda _: None)
    result = ws._advice_for('sample')
    assert ['数据源', 'UNKNOWN'] in result['config']
    assert ['股票池', 'UNKNOWN'] in result['config']
    text = ' '.join(x['text'] + x['hint'] for x in result['advices'])
    assert '覆盖不足' in text and '0.450' in text and '0.0120' in text
    assert '2018-2024' not in text and '10/20/60' not in text
    assert all('__kind' not in x['factor'] for x in result['advices'])


def test_failure_prioritizes_recorded_failure(monkeypatch):
    monkeypatch.setattr(ws, '_read_report_snapshot', lambda _: {
        'status': 'failed', 'factor': {'expression': 'rank(close)'},
        'reason': '缺少价格数据', 'metrics': {},
    })
    monkeypatch.setattr(ws, '_run_history_row', lambda _: None)
    result = ws._advice_for('sample')
    assert len(result['advices']) == 1
    assert '缺少价格数据' in result['advices'][0]['hint']
