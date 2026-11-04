import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from certalpha.kelly import (KellyConfig, allocate_cross_section, allocate_timing,
                             allocate_meta, execution_allocator, run_kelly_execution)
from certalpha.portfolio_execution import run_portfolio_execution, PortfolioExecutionError
from test_portfolio_execution_layer import _panel


def history(n=60):
    rng = np.random.default_rng(41)
    return pd.DataFrame(rng.normal(.001, .02, (n, 2)),
                        index=pd.bdate_range('2021-01-01', periods=n), columns=['000001', '000002'])


def test_matrix_matches_analytic_fraction_and_preserves_cash():
    data = history()
    config = KellyConfig(max_weight=1., shrinkage=.2)
    covariance = data.cov().to_numpy()
    covariance = .8 * covariance + .2 * np.diag(np.diag(covariance))
    desired = np.array([.08, .12])
    mu = dict(zip(data.columns, covariance @ desired / config.fraction))
    result = allocate_cross_section(data, asof=data.index[-1], config=config,
                                     expected_returns=mu, expected_asof=data.index[-1])
    np.testing.assert_allclose(list(result['weights'].values()), desired, atol=1e-6)
    assert result['cash_weight'] == pytest.approx(.8, abs=1e-6)


def test_caps_singularity_negative_edge_and_causal_prefix():
    data = history()
    data.iloc[:, 1] = data.iloc[:, 0]
    kwargs = dict(asof=data.index[39], groups={'000001': 'bank', '000002': 'bank'}, group_caps={'bank': .03})
    result = allocate_cross_section(data, **kwargs)
    assert sum(result['weights'].values()) <= .03 + 1e-10
    assert np.isfinite(result['diagnostics']['condition'])
    data.iloc[40:] = np.nan
    assert allocate_cross_section(data, **kwargs) == result
    negative = -history().abs()
    assert sum(allocate_cross_section(negative, asof=negative.index[-1])['weights'].values()) < 1e-8


def test_ic_and_input_guards():
    data = history()
    with pytest.raises(ValueError, match='calibration'):
        allocate_cross_section(data, asof=data.index[-1], ic=dict.fromkeys(data.columns, .02), expected_asof=data.index[-1])
    with pytest.raises(ValueError, match='availability'):
        allocate_cross_section(data, asof=data.index[-2], expected_returns=dict.fromkeys(data.columns, .02), expected_asof=data.index[-1])
    data.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match='missing'):
        allocate_cross_section(data, asof=data.index[-1])
    with pytest.raises(ValueError):
        KellyConfig(fraction=float('nan')).validate()
    result = allocate_cross_section(history(4), asof='2022-01-01')
    assert result['cash_weight'] == 1
    assert result['diagnostics']['status'] == 'INSUFFICIENT_HISTORY'


def test_timing_inverse_vol_regime_and_loss_cases():
    data = history().abs()
    data.iloc[:, 1] *= 2
    asof = data.index[-1]
    result = allocate_timing(data, asof=asof)
    assert sum(result['weights'].values()) == pytest.approx(.1)
    low = allocate_timing(data, asof=asof, trend_probability=.2, regime_asof=asof)
    assert sum(low['weights'].values()) == pytest.approx(.02)
    assert allocate_timing(-data, asof=asof)['cash_weight'] == 1
    zeros = data * 0
    assert allocate_timing(zeros, asof=asof)['cash_weight'] == 1
    with pytest.raises(ValueError, match='regime'):
        allocate_timing(data, asof=asof, trend_probability=.9, regime_asof=asof + pd.Timedelta(days=1))


def test_timing_known_interior_log_optimum_and_future_invariance():
    data = pd.DataFrame({'strategy': [.5] * 6 + [-.5] * 4},
                        index=pd.bdate_range('2021-01-01', periods=10))
    result = allocate_timing(data, asof=data.index[-1])
    assert result['diagnostics']['full_kelly'] == pytest.approx(.4)
    assert result['weights']['strategy'] == pytest.approx(.04)
    future = pd.DataFrame({'strategy': [999.]}, index=[pd.Timestamp('2022-01-01')])
    assert allocate_timing(pd.concat([data, future]), asof=data.index[-1]) == result


def test_execution_replay_prefix_and_missing_schedule():
    scores, panel = _panel(n_days=8, n_stocks=2)
    data = history().abs()
    first = allocate_cross_section(data, asof=scores.index[0])
    second = allocate_cross_section(-data, asof=scores.index[5])
    args = dict(corporate_actions=[], top_n=2, rebalance_days=5)
    early = run_kelly_execution(scores.iloc[:5], panel.iloc[:5], decisions=[first], **args)
    later = run_kelly_execution(scores, panel, decisions=[first, second], **args)
    for table in ['daily', 'positions', 'trades', 'orders']:
        old = early['trade_journal'][table]
        new = [row for row in later['trade_journal'][table] if row['date'] <= str(panel.index[4].date())]
        clean = lambda rows: [{k: v for k, v in row.items() if k != 'prediction_hash'} for row in rows]
        assert clean(old) == clean(new)
    with pytest.raises(ValueError, match='missing frozen'):
        run_kelly_execution(scores, panel, decisions=[first], **args)


def test_meta_aggregates_overlap_before_stock_and_industry_caps():
    data = history().abs()
    holdings = {name: {'000010': .8, '000011': .2} for name in data.columns}
    result = allocate_meta(data, asof=data.index[-1], strategy_holdings=holdings,
                           holdings_asof=data.index[-1], stock_cap=.04,
                           industries={'000010': 'bank', '000011': 'bank'}, industry_caps={'bank': .06})
    assert sum(result['weights'].values()) > .06
    assert sum(result['execution_weights'].values()) <= .06 + 1e-10
    assert max(result['execution_weights'].values()) <= .04
    assert result['execution_cash_weight'] == pytest.approx(.94)
    execution_allocator([result])


def test_execution_entry_point_retains_cash_and_liquidates():
    scores, panel = _panel(n_days=8, n_stocks=2)
    data = history().abs()
    invested = allocate_cross_section(data, asof=scores.index[0])
    cash = allocate_cross_section(-data, asof=scores.index[5])
    result = run_kelly_execution(scores, panel, decisions=[invested, cash],
                                corporate_actions=[], top_n=2, rebalance_days=5)
    assert result['status'] == 'COMPUTED'
    assert result['summary']['cash_weight'] > .99
    assert any(row['side'] == 'SELL' for row in result['trade_journal']['trades'])
    allocator, identity = execution_allocator([invested, cash])
    with pytest.raises(PortfolioExecutionError, match='全额配置'):
        run_portfolio_execution(scores, panel, target_allocator=allocator,
                                allocation_identity=identity, corporate_actions=[], top_n=2)
    invested['weights']['000001'] = .8
    with pytest.raises(ValueError, match='hash'):
        execution_allocator([invested])


@pytest.mark.parametrize('layer', ['cross_section', 'timing', 'meta'])
def test_cli_normal_entry_point(tmp_path, layer):
    data = history().abs()
    request = {'layer': layer, 'asof': str(data.index[-1]),
               'returns': {'available_at': data.index.astype(str).tolist(),
                           'columns': data.columns.tolist(), 'values': data.to_numpy().tolist()}}
    source, output = tmp_path / 'input.json', tmp_path / 'output.json'
    source.write_text(json.dumps(request), encoding='utf-8')
    completed = subprocess.run([sys.executable, '-m', 'scripts.kelly_allocate', str(source), str(output)], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(output.read_text())
    assert result['layer'] == layer
    assert 0 <= result['cash_weight'] <= 1
