"""Three causal, long-only Kelly allocation layers with explicit cash budgets.

Inputs are same-frequency, non-overlapping, realized net excess returns. Their
index is the time the observation became available, not the label start time.
The matrix estimator is the quadratic approximation to log growth.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .evaluation_protocol import content_hash


@dataclass(frozen=True)
class KellyConfig:
    fraction: float = 0.1
    lookback: int = 60
    min_samples: int = 30
    max_weight: float = 0.05
    max_exposure: float = 1.0
    shrinkage: float = 0.2
    variance_floor: float = 1e-8

    def validate(self):
        if (type(self.lookback) is not int or type(self.min_samples) is not int
                or not 2 <= self.min_samples <= self.lookback):
            raise ValueError('require 2 <= min_samples <= lookback')
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError('Kelly parameters must be finite')
        if not (0 < self.fraction <= 0.25 and 0 < self.max_weight <= 1
                and 0 < self.max_exposure <= 1 and 0 <= self.shrinkage <= 1
                and self.variance_floor > 0):
            raise ValueError('invalid Kelly bounds')


def _history(returns, asof, config):
    config.validate()
    if (not isinstance(returns, pd.DataFrame)
            or not isinstance(returns.index, pd.DatetimeIndex)
            or returns.index.hasnans or returns.index.has_duplicates
            or not returns.index.is_monotonic_increasing
            or returns.columns.has_duplicates or len(returns.columns) == 0
            or any(not isinstance(c, str) or not c for c in returns.columns)):
        raise ValueError('returns require ordered unique availability times and named columns')
    decision = pd.Timestamp(asof)
    if pd.isna(decision):
        raise ValueError('invalid decision time')
    history = returns.loc[returns.index <= decision].tail(config.lookback).astype(float)
    if not np.isfinite(history.to_numpy()).all() or (history.to_numpy() <= -1).any():
        raise ValueError('missing/invalid realized net excess returns')
    return history


def _result(weights, history, asof, config, layer, diagnostics):
    result = {
        'schema': 'kelly/v1', 'layer': layer, 'asof': pd.Timestamp(asof).isoformat(),
        'weights': dict(zip(history.columns, map(float, weights))),
        'cash_weight': float(1 - np.sum(weights)), 'config': asdict(config),
        'sample_count': len(history),
        'sample_start': history.index[0].isoformat() if len(history) else None,
        'sample_end': history.index[-1].isoformat() if len(history) else None,
        'input_hash': content_hash({'dates': history.index.astype(str).tolist(),
                                    'columns': history.columns.tolist(),
                                    'returns': history.to_numpy().tolist()}),
        'diagnostics': diagnostics,
    }
    result['sha256'] = content_hash(result)
    return result


def _vector(values, columns, name):
    series = pd.Series(values, dtype=float)
    if series.index.has_duplicates or set(series.index) != set(columns):
        raise ValueError(f'{name} must match all input columns')
    array = series.reindex(columns).to_numpy()
    if not np.isfinite(array).all():
        raise ValueError(f'{name} must be finite')
    return array


def allocate_cross_section(returns, *, asof, config=KellyConfig(),
                           expected_returns=None, expected_asof=None,
                           ic=None, ic_to_return=None, groups=None, group_caps=None):
    """Allocate capital to factors or stocks using c*mu'w - w'Sigma*w/2.

External forecasts must carry an availability time. IC requires a calibrated
return-per-IC multiplier fitted before expected_asof. Constraints are absolute
NAV weights. Cash is retained and fractional weights are never renormalized.
"""
    history = _history(returns, asof, config)
    columns = history.columns
    if expected_returns is not None and ic is not None:
        raise ValueError('choose expected_returns or calibrated IC')
    forecast = None
    if expected_returns is not None or ic is not None:
        if expected_asof is None or pd.isna(pd.Timestamp(expected_asof)) or pd.Timestamp(expected_asof) > pd.Timestamp(asof):
            raise ValueError('forecast availability must precede decision')
        forecast = _vector(expected_returns if ic is None else ic, columns, 'forecast')
        if ic is not None:
            if ic_to_return is None or np.any(np.abs(forecast) > 1):
                raise ValueError('IC requires return calibration and values in [-1, 1]')
            forecast *= _vector(ic_to_return, columns, 'ic_to_return')
    if ic is None and ic_to_return is not None:
        raise ValueError('ic_to_return requires IC')
    group_caps = dict(group_caps or {})
    groups = dict(groups or {})
    if group_caps and (set(groups) != set(columns) or not set(groups.values()) <= set(group_caps)):
        raise ValueError('all assets require groups with explicit caps')
    if any(not np.isfinite(v) or not 0 <= v <= 1 for v in group_caps.values()):
        raise ValueError('invalid group cap')
    diagnostics = {'method': 'quadratic_kelly', 'groups': groups, 'group_caps': group_caps,
                   'forecast': None if forecast is None else forecast.tolist(),
                   'expected_asof': None if expected_asof is None else str(expected_asof),
                   'ic': None if ic is None else dict(ic),
                   'ic_to_return': None if ic_to_return is None else dict(ic_to_return)}
    if len(history) < config.min_samples:
        return _result(np.zeros(len(columns)), history, asof, config, 'cross_section',
                       {**diagnostics, 'status': 'INSUFFICIENT_HISTORY'})
    mean = history.mean().to_numpy() if forecast is None else forecast
    covariance = np.atleast_2d(np.cov(history.to_numpy(), rowvar=False, ddof=1))
    covariance = ((1 - config.shrinkage) * covariance
                  + config.shrinkage * np.diag(np.diag(covariance)))
    eigenvalues, vectors = np.linalg.eigh(covariance)
    covariance = (vectors * np.maximum(eigenvalues, config.variance_floor)) @ vectors.T
    constraints = [{'type': 'ineq', 'fun': lambda w: config.max_exposure - w.sum()}]
    masks = {group: np.array([groups.get(c) == group for c in columns]) for group in group_caps}
    for group, mask in masks.items():
        constraints.append({'type': 'ineq', 'fun': lambda w, m=mask, cap=group_caps[group]: cap - w[m].sum()})
    scale = max(float(np.max(np.diag(covariance))), float(np.max(np.abs(mean))) * config.fraction, 1e-8)
    fit = minimize(lambda w: float((0.5 * w @ covariance @ w - config.fraction * mean @ w) / scale),
                   np.zeros(len(columns)), jac=lambda w: (covariance @ w - config.fraction * mean) / scale,
                   bounds=[(0, config.max_weight)] * len(columns), constraints=constraints,
                   method='SLSQP', options={'ftol': 1e-12, 'maxiter': 1000})
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f'Kelly optimization failed: {fit.message}')
    weights = np.clip(fit.x, 0, config.max_weight)
    if weights.sum() > config.max_exposure + 1e-8 or any(weights[m].sum() > group_caps[g] + 1e-8 for g, m in masks.items()):
        raise ValueError('Kelly solver violated constraints')
    # Remove solver tolerance overshoots without redistributing risk.
    weights *= min(1., config.max_exposure / max(weights.sum(), 1e-30))
    for group, mask in masks.items():
        weights[mask] *= min(1., group_caps[group] / max(weights[mask].sum(), 1e-30))
    diagnostics.update(status='COMPUTED', mean=mean.tolist(), covariance=covariance.tolist(),
                       condition=float(np.linalg.cond(covariance)),
                       unconstrained_fractional=np.linalg.solve(covariance, config.fraction * mean).tolist())
    return _result(weights, history, asof, config, 'cross_section', diagnostics)


def allocate_timing(returns, *, asof,
                    config=KellyConfig(lookback=10, min_samples=10, max_weight=1.),
                    trend_probability=None, regime_asof=None):
    """Inverse-volatility mix followed by empirical log-growth sizing.

The regime input is an upstream filtered probability, available at decision
time. Full-sample smoothed HMM probabilities are not causal inputs.
"""
    history = _history(returns, asof, config)
    multiplier = 1.
    if trend_probability is not None:
        if (not np.isfinite(trend_probability) or not 0 <= trend_probability <= 1
                or regime_asof is None or pd.isna(pd.Timestamp(regime_asof))
                or pd.Timestamp(regime_asof) > pd.Timestamp(asof)):
            raise ValueError('invalid regime probability/availability')
        multiplier = float(trend_probability)
    diagnostics = {'method': 'inverse_vol_then_log_kelly', 'regime_multiplier': multiplier,
                   'regime_asof': None if regime_asof is None else str(regime_asof)}
    if len(history) < config.min_samples:
        return _result(np.zeros(len(history.columns)), history, asof, config, 'timing',
                       {**diagnostics, 'status': 'INSUFFICIENT_HISTORY'})
    inverse_vol = 1 / np.maximum(history.std(ddof=1).to_numpy(), np.sqrt(config.variance_floor))
    mix = inverse_vol / inverse_vol.sum()
    observations = history.to_numpy() @ mix
    # Concavity makes the derivative monotonic. Search only unlevered exposure.
    lo, hi = 0., 1.
    if observations.mean() <= 0:
        hi = 0.
    elif np.mean(observations / (1 + observations)) >= 0:
        lo = 1.
    else:
        for _ in range(80):
            mid = (lo + hi) / 2
            if np.mean(observations / (1 + mid * observations)) > 0:
                lo = mid
            else:
                hi = mid
    full = (lo + hi) / 2
    exposure = min(config.max_exposure, config.fraction * full * multiplier,
                   config.max_weight / mix.max())
    wins, losses = observations[observations > 0], observations[observations < 0]
    diagnostics.update(status='COMPUTED', inverse_vol_mix=mix.tolist(), full_kelly=full,
                       target_exposure=exposure, win_rate=float(np.mean(observations > 0)),
                       payoff_ratio=float(wins.mean() / -losses.mean()) if len(wins) and len(losses) else None)
    return _result(mix * exposure, history, asof, config, 'timing', diagnostics)


def allocate_meta(returns, *, asof, config=KellyConfig(max_weight=0.35),
                  strategy_holdings=None, holdings_asof=None, stock_cap=0.05,
                  industries=None, industry_caps=None):
    """Allocate to strategy net return streams and optionally aggregate stocks.

Holdings are fractions of each subaccount's NAV and may include cash. Shared
stocks are summed before stock/industry caps are applied by reducing exposure.
"""
    result = allocate_cross_section(returns, asof=asof, config=config)
    result['layer'] = 'meta'
    if strategy_holdings is not None:
        if (set(strategy_holdings) != set(returns.columns) or holdings_asof is None
                or pd.isna(pd.Timestamp(holdings_asof)) or pd.Timestamp(holdings_asof) > pd.Timestamp(asof)
                or not np.isfinite(stock_cap) or not 0 < stock_cap <= 1):
            raise ValueError('invalid strategy holdings, availability or stock cap')
        combined = {}
        for strategy, holdings in strategy_holdings.items():
            if any(not isinstance(k, str) or not k for k in holdings):
                raise ValueError('invalid stock identifier')
            values = np.array(list(holdings.values()), dtype=float)
            if not np.isfinite(values).all() or np.any(values < 0) or values.sum() > 1 + 1e-9:
                raise ValueError('strategy holdings must be unlevered long-only NAV weights')
            for stock, weight in holdings.items():
                combined[stock] = combined.get(stock, 0.) + result['weights'][strategy] * weight
        combined = {stock: min(weight, stock_cap) for stock, weight in combined.items()}
        if industry_caps:
            if industries is None or any(stock not in industries or industries[stock] not in industry_caps for stock in combined):
                raise ValueError('complete stock industry mappings/caps required')
            for industry, cap in industry_caps.items():
                if not np.isfinite(cap) or not 0 <= cap <= 1:
                    raise ValueError('invalid industry cap')
                stocks = [stock for stock in combined if industries[stock] == industry]
                exposure = sum(combined[stock] for stock in stocks)
                scale = min(1., cap / max(exposure, 1e-30))
                for stock in stocks:
                    combined[stock] *= scale
        result['execution_weights'] = combined
        result['execution_cash_weight'] = 1 - sum(combined.values())
        result['diagnostics'].update(strategy_holdings=deepcopy(strategy_holdings),
                                     holdings_asof=str(holdings_asof), stock_cap=stock_cap,
                                     industries=industries, industry_caps=industry_caps)
    result['sha256'] = content_hash({k: v for k, v in result.items() if k != 'sha256'})
    return result


def execution_allocator(decisions):
    """Freeze a dated allocation schedule for the existing execution entry point.

Stock identifiers must match normalized execution symbols. Factor weights must
first be converted to stock holdings through the factor strategy's signal path.
"""
    schedule = {}
    for original in decisions:
        decision = deepcopy(original)
        if decision.get('sha256') != content_hash({k: v for k, v in decision.items() if k != 'sha256'}):
            raise ValueError('allocation decision hash mismatch')
        date = pd.Timestamp(decision['asof']).date().isoformat()
        if date in schedule:
            raise ValueError('duplicate allocation date')
        schedule[date] = decision
    if not schedule:
        raise ValueError('empty allocation schedule')

    def allocator(*, date, scores, previous, eligible, initial):
        key = pd.Timestamp(date).date().isoformat()
        if key not in schedule:
            raise ValueError(f'missing frozen Kelly decision for {key}')
        decision = schedule[key]
        # Execution consumes date-only close decisions, never intraday forecasts.
        if pd.Timestamp(decision['asof']) != pd.Timestamp(date):
            raise ValueError('decision timestamp does not match execution signal time')
        weights = decision.get('execution_weights', decision['weights'])
        if any(weight > 0 and stock not in eligible for stock, weight in weights.items()):
            raise ValueError('Kelly targets outside execution eligibility')
        return dict(weights), deepcopy(decision)

    identity = {'method': 'kelly/v1', 'cash_allowed': True, 'schedule_hash': content_hash(schedule)}
    return allocator, identity


def run_kelly_execution(scores, panel, *, decisions, **kwargs):
    """Execute frozen stock allocations through normal fills, costs and cash."""
    from .portfolio_execution import run_portfolio_execution
    allocator, identity = execution_allocator(decisions)
    return run_portfolio_execution(scores, panel, target_allocator=allocator,
                                   allocation_identity=identity, allow_cash_allocation=True, **kwargs)
