import numpy as np
import pandas as pd
import pytest

from certalpha.kelly_hmm import filtered_trend_probability
from certalpha.regime_particle_filter import PFConfig, filter_regimes
from certalpha.hmm_market_observer import observe


def test_particle_filter_is_causal_reproducible_and_normalized():
    x = np.random.default_rng(8).normal(size=(50, 2))
    args = (np.array([[0., 0.], [.5, -.5]]), np.ones((2, 2)),
            np.array([[.9, .1], [.1, .9]]), np.array([.5, .5]))
    a = filter_regimes(x, *args, config=PFConfig(particles=128, seed=4))
    b = filter_regimes(x[:30], *args, config=PFConfig(particles=128, seed=4))
    assert a['probabilities'][:30] == b['probabilities']
    assert np.allclose(np.sum(a['probabilities'], axis=1), 1)
    assert a == filter_regimes(x, *args, config=PFConfig(particles=128, seed=4))
    assert 1 <= a['min_ess'] <= 128


def test_particle_filter_rejects_bad_inputs():
    with pytest.raises(ValueError, match='parameters'):
        PFConfig(particles=10).validate()
    with pytest.raises(ValueError, match='model parameters'):
        filter_regimes(np.zeros((2, 1)), np.zeros((2, 1)), np.ones((2, 1)),
                       np.ones((2, 2)), np.array([.5, .5]))


def test_kelly_pf_uses_available_prefix():
    dates = pd.bdate_range('2020-01-01', periods=65)
    returns = pd.Series(np.random.default_rng(4).normal(0, .01, len(dates)), index=dates)
    asof = dates[45]
    a = filtered_trend_probability(returns, asof=asof, lookback=40,
                                   min_samples=30, method='pf')
    changed = returns.copy()
    changed.loc[dates[46]:] = .9
    assert a == filtered_trend_probability(changed, asof=asof, lookback=40,
                                           min_samples=30, method='pf')
    assert a['method'] == 'pf' and 0 <= a['probability'] <= 1


def test_market_pf_preserves_prefix_and_reports_uncertain_labels():
    dates = np.array([str(i) for i in range(115)])
    x = np.random.default_rng(14).normal(size=(115, 3))
    a = observe(dates, x, train_window=100, refit_every=10, filter_method='pf')
    changed = x.copy()
    changed[110:] += 20
    b = observe(dates, changed, train_window=100, refit_every=10, filter_method='pf')
    assert a[:10] == b[:10]
    assert all(np.isclose(sum(row['raw_probabilities']), 1) for row in a)
    assert all(row['state'] in ('趋势上涨', '震荡上涨', '震荡下跌', '趋势下跌', '未确定') for row in a)
