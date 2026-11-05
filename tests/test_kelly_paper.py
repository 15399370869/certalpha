import pandas as pd
import pytest

from certalpha.kelly_hmm import filtered_trend_probability
from certalpha.paper_trading import PaperTrading
from test_portfolio_execution_layer import _panel


def test_hmm_uses_only_available_prefix_and_needs_history():
    dates = pd.bdate_range('2020-01-01', periods=45)
    observations = pd.Series([.01, -.008, .006] * 15, index=dates)
    asof = dates[34]
    result = filtered_trend_probability(observations, asof=asof, min_samples=20)
    changed = observations.copy()
    changed.loc[dates[35]:] = .99
    assert filtered_trend_probability(changed, asof=asof, min_samples=20) == result
    assert 0 <= result['probability'] <= 1
    assert filtered_trend_probability(observations, asof=dates[10])['status'] == 'INSUFFICIENT_HISTORY'


def test_web_config_freezes_kelly_and_hmm_and_replays(tmp_path, monkeypatch):
    monkeypatch.setattr('certalpha.paper_trading.fingerprint', lambda: 'kelly-code')
    _, panel = _panel(90, 5)
    store = PaperTrading(tmp_path / 'accounts.sqlite3')
    config = {'top_n': 2, 'factors': [{'expression': 'rank(close)'}], 'sizing': 'kelly',
              'kelly': {'fraction': .1, 'lookback': 10, 'min_samples': 10,
                        'max_exposure': .25, 'max_weight': .05,
                        'hmm_enabled': True, 'hmm_lookback': 40, 'hmm_min_samples': 20}}
    account = store.create(config, panel.iloc[:80], [])
    ident = account['contract']['id']
    assert account['contract']['kelly'] == config['kelly']
    assert store.advance(ident, panel.iloc[:81], [])['advanced'] == 1
    first = store.detail(ident)['last']
    assert first['kelly_decision']['diagnostics']['hmm']['status'] == 'COMPUTED'
    assert sum(first['kelly_decision']['execution_weights'].values()) <= .1 + 1e-9
    assert store.advance(ident, panel.iloc[:82], [])['advanced'] == 1
    assert store.detail(ident)['events'][1] == first
    assert store.advance(ident, panel.iloc[:82], [])['advanced'] == 0


def test_invalid_hmm_configuration_is_rejected_before_account(tmp_path):
    _, panel = _panel(85, 5)
    store = PaperTrading(tmp_path / 'accounts.sqlite3')
    with pytest.raises(ValueError, match='HMM'):
        store.create({'sizing': 'kelly', 'top_n': 2, 'factors': [{'expression': 'rank(close)'}],
                      'kelly': {'hmm_enabled': True, 'hmm_min_samples': 60, 'hmm_lookback': 30}},
                     panel.iloc[:80], [])


def test_pf_method_is_frozen_and_uses_causal_reference_returns(tmp_path, monkeypatch):
    monkeypatch.setattr('certalpha.paper_trading.fingerprint', lambda: 'kelly-pf-code')
    _, panel = _panel(90, 5)
    store = PaperTrading(tmp_path / 'pf.sqlite3')
    config = {'top_n': 2, 'factors': [{'expression': 'rank(close)'}], 'sizing': 'kelly',
              'kelly': {'fraction': .1, 'lookback': 10, 'min_samples': 10,
                        'max_exposure': .25, 'max_weight': .05, 'hmm_enabled': True,
                        'hmm_lookback': 40, 'hmm_min_samples': 20, 'hmm_method': 'pf'}}
    account = store.create(config, panel.iloc[:80], [])
    assert account['contract']['kelly']['hmm_method'] == 'pf'
    assert account['contract']['kelly']['hmm_pf']['particles'] == 256
    ident = account['contract']['id']
    assert store.advance(ident, panel.iloc[:81], [])['advanced'] == 1
    decision = store.detail(ident)['last']['kelly_decision']
    assert decision['diagnostics']['hmm']['method'] == 'pf'
    assert 0 <= decision['diagnostics']['hmm']['probability'] <= 1
    assert sum(decision['execution_weights'].values()) <= .1 + 1e-9
    with pytest.raises(ValueError, match='HMM'):
        store.create({**config, 'kelly': {**config['kelly'], 'hmm_method': 'unknown'}},
                     panel.iloc[:80], [])
