import numpy as np
import pandas as pd
import pytest

from certalpha.backtest_data_guard import BacktestDataGapError
from certalpha.garch import _fit_marginal, _variance_path, ccc_garch_covariance
from certalpha.multifactor_portfolio import CombinationError, PortfolioConstraints
from certalpha.multifactor_runner import RiskAllocator


def test_variance_recursion_includes_last_shock_in_next_forecast():
    np.testing.assert_allclose(
        _variance_path(np.array([1., 9., 0.]), .1, .2, .6),
        [1., .9, 2.44, 1.564],
    )


@pytest.fixture
def returns():
    rng = np.random.default_rng(104)
    innovations = rng.normal(size=(320, 3))
    innovations[:, 1] += .65 * innovations[:, 0]
    values = np.empty_like(innovations)
    variance = np.ones(3)
    for i, shock in enumerate(innovations):
        values[i] = np.sqrt(variance) * shock
        variance = .05 + .2 * values[i]**2 + .75 * variance
    return pd.DataFrame(values / 100, index=pd.bdate_range('2023-01-02', periods=320),
                        columns=['B', 'A', 'C'])


def test_ccc_uses_standardized_residual_correlation_and_next_volatility(returns):
    covariance = ccc_garch_covariance(returns)
    residuals, volatility = zip(*(_fit_marginal(returns[code].to_numpy()) for code in returns))
    expected = np.corrcoef(residuals) * np.outer(volatility, volatility)
    np.testing.assert_allclose(covariance, expected)
    np.testing.assert_allclose(covariance, covariance.T)
    assert np.linalg.eigvalsh(covariance).min() >= -1e-12
    order = [2, 0, 1]
    np.testing.assert_allclose(ccc_garch_covariance(returns.iloc[:, order]),
                               covariance[np.ix_(order, order)])

    shocked = returns.copy()
    shocked.iloc[-1, 0] = .2
    assert ccc_garch_covariance(shocked)[0, 0] > covariance[0, 0]


def _allocator(returns, **risk):
    axes = dict(index=returns.index, columns=returns.columns)
    constraints = PortfolioConstraints(max_weight=.8, max_active_weight=.6)
    return RiskAllocator(
        returns, pd.DataFrame(1/3, **axes), pd.DataFrame('industry', **axes),
        {'size': pd.DataFrame(0., **axes)}, constraints, **risk,
    )


def test_allocator_annualizes_and_ignores_future_returns(returns):
    date = returns.index[-15]
    allocator = _allocator(returns, covariance_method='ccc_garch')
    changed = returns.copy()
    changed.loc[changed.index > date] = np.nan
    counterfactual = _allocator(changed, covariance_method='ccc_garch')
    daily = ccc_garch_covariance(returns.loc[:date].tail(120))
    expected = (daily * .9 + np.diag(np.diag(daily)) * .1) * 252
    actual = allocator.risk(date)[1]
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_array_equal(actual, counterfactual.risk(date)[1])

    kwargs = dict(date=date, scores=pd.Series([2., 0., -2.], index=returns.columns),
                  previous={}, eligible=set(returns.columns), initial=True)
    assert allocator(**kwargs) == counterfactual(**kwargs)
    _, audit = allocator(**kwargs)
    assert audit['covariance_method'] == 'ccc_garch'
    assert audit['risk_history_sessions'] == 120

    sample = returns.loc[:date].tail(120).cov().to_numpy()
    np.testing.assert_allclose(_allocator(returns).risk(date)[1],
                               (sample * .9 + np.diag(np.diag(sample)) * .1) * 252)


def test_allocator_fails_closed_on_missing_data_and_fit_errors(returns, monkeypatch):
    from certalpha import garch

    date = returns.index[-1]
    allocator = _allocator(returns, covariance_method='ccc_garch')
    with pytest.raises(CombinationError, match='insufficient historical returns'):
        allocator.risk(returns.index[10])

    missing = returns.copy()
    missing.loc[date, 'A'] = np.nan
    with pytest.raises(BacktestDataGapError, match='risk_returns'):
        _allocator(missing, covariance_method='ccc_garch').risk(date)

    constant = returns.assign(A=0.)
    with pytest.raises(CombinationError, match='A: return variance') as error:
        _allocator(constant, covariance_method='ccc_garch').risk(date)
    assert error.value.details['date'] == str(date)

    from scipy.optimize import OptimizeResult
    garch_result = OptimizeResult(x=[.1, .1, .8], fun=1., success=False, message='fixture failure')
    monkeypatch.setattr(garch, 'minimize', lambda *args, **kwargs: garch_result)
    with pytest.raises(CombinationError, match='B: GARCH.*fixture failure'):
        allocator.risk(date)


def test_marginal_retries_from_second_interior_start(returns, monkeypatch):
    from scipy.optimize import OptimizeResult

    real_minimize = __import__('scipy.optimize', fromlist=['minimize']).minimize
    starts = []

    def first_start_fails(*args, **kwargs):
        starts.append(tuple(args[1]))
        if len(starts) == 1:
            return OptimizeResult(x=[.1, .1, .8], fun=1., success=False,
                                  message='first start failed')
        return real_minimize(*args, **kwargs)

    from certalpha import garch
    monkeypatch.setattr(garch, 'minimize', first_start_fails)
    standardized, forecast = _fit_marginal(returns['B'].to_numpy())
    assert len(starts) == 2
    assert np.isfinite(standardized).all() and forecast > 0
