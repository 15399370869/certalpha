from types import SimpleNamespace
import pandas as pd
from certalpha import pit_data, financial_temporal_guard


def test_query_hash_changes_with_guard_implementation(monkeypatch):
    dates = pd.to_datetime(['2020-01-02'])
    close = pd.DataFrame({'000001': [10.]}, index=dates)
    bundle = SimpleNamespace(close=close, codes=['000001'], universe_type='all_market_daily')
    monkeypatch.setattr(pit_data, '_load_base_bundle', lambda *a: (bundle, dates[0]))
    monkeypatch.setattr(pit_data, '_market_rows', lambda *a: pd.DataFrame())
    monkeypatch.setattr(pit_data, '_market_panels', lambda *a: {'close': close})
    monkeypatch.setattr(pit_data._csmar, 'csmar_data_anchor', lambda: 'a'*64)
    def run():
        return pit_data.get_panel(['close'], 'all', '2020-01-02', '2020-01-02', asof_rule='after_close')
    before = run()
    monkeypatch.setattr(financial_temporal_guard, 'policy_hash', lambda: 'b'*64)
    after = run()
    assert before.metadata['query_hash'] != after.metadata['query_hash']
    assert after.metadata['query']['pit_data_version'] == pit_data.PIT_DATA_VERSION
