"""Causal two-state Gaussian HMM for Kelly regime sizing."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from dataclasses import asdict

from .regime_particle_filter import PFConfig, filter_regimes


def filtered_trend_probability(returns: pd.Series, *, asof, lookback=60, min_samples=30,
                               method='exact'):
    """Fit on observed returns and return the filtered high-mean state probability.

    The date index is the return availability date. The last observation must
    already be available at asof; no backward-smoothed probability is exposed.
    """
    if (not isinstance(returns, pd.Series) or not isinstance(returns.index, pd.DatetimeIndex)
            or returns.index.hasnans or returns.index.has_duplicates
            or not returns.index.is_monotonic_increasing or type(lookback) is not int
            or type(min_samples) is not int or not 20 <= min_samples <= lookback
            or method not in ('exact', 'pf')):
        raise ValueError('invalid HMM history or window')
    history = returns.loc[returns.index <= pd.Timestamp(asof)].tail(lookback)
    x = history.to_numpy(dtype=float)
    if not np.isfinite(x).all() or np.any(x <= -1):
        raise ValueError('invalid realized returns for HMM')
    if len(x) < min_samples:
        return {'status': 'INSUFFICIENT_HISTORY', 'probability': 0.0,
                'sample_count': len(x), 'sample_end': None if not len(x) else history.index[-1].isoformat()}
    variance_floor = max(1e-8, float(np.var(x)) * .01)
    means = np.quantile(x, [.25, .75])
    variances = np.full(2, max(float(np.var(x)), variance_floor))
    transition = np.array([[.9, .1], [.1, .9]])
    initial = np.array([.5, .5])
    last_likelihood = -np.inf
    for _ in range(80):
        log_emission = (-.5 * (np.log(2 * np.pi * variances)[None, :]
                                + (x[:, None] - means[None, :]) ** 2 / variances[None, :]))
        alpha = np.empty((len(x), 2))
        alpha[0] = np.log(initial) + log_emission[0]
        for t in range(1, len(x)):
            alpha[t] = log_emission[t] + logsumexp(alpha[t - 1, :, None] + np.log(transition), axis=0)
        likelihood = float(logsumexp(alpha[-1]))
        if not np.isfinite(likelihood):
            raise ValueError('HMM fit failed')
        beta = np.zeros_like(alpha)
        for t in range(len(x) - 2, -1, -1):
            beta[t] = logsumexp(np.log(transition) + log_emission[t + 1] + beta[t + 1], axis=1)
        gamma = np.exp(alpha + beta - likelihood)
        pair = np.exp(alpha[:-1, :, None] + np.log(transition)[None, :, :]
                      + log_emission[1:, None, :] + beta[1:, None, :] - likelihood)
        counts = pair.sum(axis=0) + .01
        transition = counts / counts.sum(axis=1, keepdims=True)
        mass = gamma.sum(axis=0)
        means = (gamma * x[:, None]).sum(axis=0) / mass
        variances = np.maximum((gamma * (x[:, None] - means) ** 2).sum(axis=0) / mass,
                               variance_floor)
        initial = (gamma[0] + .01) / 1.02
        if abs(likelihood - last_likelihood) < 1e-8:
            break
        last_likelihood = likelihood
    trend = int(np.argmax(means))
    pf = None
    if method == 'pf':
        config = PFConfig()
        pf = filter_regimes(x[:, None], means[:, None], variances[:, None],
                            transition, initial, config=config)
        filtered = np.asarray(pf['probabilities'][-1])
    else:
        filtered = np.exp(alpha[-1] - logsumexp(alpha[-1]))
    result = {'status': 'COMPUTED', 'probability': float(filtered[trend]),
            'sample_count': len(x), 'sample_end': history.index[-1].isoformat(),
            'state_means': means.tolist(), 'state_variances': variances.tolist(),
            'transition': transition.tolist(), 'iterations': _ + 1}
    if pf is not None:
        result['method'] = 'pf'
        result['pf'] = {'config': asdict(config), 'min_ess': pf['min_ess'],
                        'resamples': pf['resamples']}
    return result
