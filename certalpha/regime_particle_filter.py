"""Causal Rao-Blackwellized filter for regimes and latent return volatility.

The finite regime is integrated exactly within each particle. Particles sample
only a continuous AR(1) log-volatility scale; this is not Monte Carlo sampling
of an otherwise exactly filterable finite-state HMM.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, logsumexp


@dataclass(frozen=True)
class PFConfig:
    particles: int = 256
    seed: int = 17
    resample_fraction: float = 0.5
    volatility_persistence: float = 0.95
    volatility_innovation: float = 0.15
    student_df: float = 5.0

    def validate(self) -> None:
        if (type(self.particles) is not int or self.particles < 64
                or type(self.seed) is not int or self.seed < 0
                or not 0 < self.resample_fraction <= 1
                or not 0 <= self.volatility_persistence < 1
                or not 0 < self.volatility_innovation <= 1
                or not 2 < self.student_df <= 100):
            raise ValueError('invalid HMM-PF parameters')


def _return_logpdf(value: float, means: np.ndarray, variances: np.ndarray,
                   log_scale: np.ndarray, degrees: float) -> np.ndarray:
    """Student-t return emission, parameterized to retain Gaussian variance."""
    variance = variances[None, :] * np.exp(2 * log_scale[:, None])
    scale2 = variance * (degrees - 2) / degrees
    delta2 = (value - means[None, :]) ** 2
    return (gammaln((degrees + 1) / 2) - gammaln(degrees / 2)
            - 0.5 * np.log(degrees * np.pi * scale2)
            - (degrees + 1) / 2 * np.log1p(delta2 / (degrees * scale2)))


def filter_regimes(observations: np.ndarray, means: np.ndarray, variances: np.ndarray,
                   transition: np.ndarray, initial: np.ndarray, *,
                   config: PFConfig = PFConfig()) -> dict:
    """Return filtered regime probabilities for every observed prefix.

    Column zero is the realized return and receives a latent volatility scale.
    Remaining observed features have fixed diagonal Gaussian emissions.
    Parameters must have been fitted exclusively on the available prefix.
    """
    config.validate()
    x = np.asarray(observations, dtype=float)
    mu = np.asarray(means, dtype=float)
    var = np.asarray(variances, dtype=float)
    trans = np.asarray(transition, dtype=float)
    prior = np.asarray(initial, dtype=float)
    if x.ndim != 2 or mu.ndim != 2 or x.shape[1] != mu.shape[1] or not len(x):
        raise ValueError('invalid HMM-PF observation dimensions')
    states = len(mu)
    if (states < 2 or var.shape != mu.shape or trans.shape != (states, states)
            or prior.shape != (states,) or not np.isfinite(x).all()
            or not np.isfinite(mu).all() or not np.isfinite(var).all()
            or (var <= 0).any() or not np.isfinite(trans).all()
            or (trans < 0).any() or not np.allclose(trans.sum(axis=1), 1, atol=1e-8)
            or not np.isfinite(prior).all() or (prior < 0).any()
            or not np.isclose(prior.sum(), 1, atol=1e-8)):
        raise ValueError('invalid HMM-PF model parameters')
    rng = np.random.default_rng(config.seed)
    count = config.particles
    log_vol = np.zeros(count)
    state = np.tile(prior, (count, 1))
    weights = np.full(count, 1 / count)
    probabilities = []
    ess_history = []
    resample_history = []
    min_ess = float(count)
    resamples = 0
    for row in x:
        log_vol = config.volatility_persistence * log_vol + rng.normal(
            0, config.volatility_innovation, count)
        log_vol = np.clip(log_vol, -3, 3)
        predicted = state @ trans
        log_emission = _return_logpdf(row[0], mu[:, 0], var[:, 0],
                                      log_vol, config.student_df)
        if x.shape[1] > 1:
            log_emission += (-0.5 * (np.log(2 * np.pi * var[:, 1:])
                              + (row[None, 1:] - mu[:, 1:]) ** 2 / var[:, 1:])).sum(axis=1)[None, :]
        log_joint = np.log(np.maximum(predicted, 1e-300)) + log_emission
        log_evidence = logsumexp(log_joint, axis=1)
        state = np.exp(log_joint - log_evidence[:, None])
        log_weights = np.log(np.maximum(weights, 1e-300)) + log_evidence
        normalizer = logsumexp(log_weights)
        if not np.isfinite(normalizer):
            raise ValueError('HMM-PF particle weights collapsed')
        weights = np.exp(log_weights - normalizer)
        posterior = weights @ state
        if not np.isfinite(posterior).all() or not np.isclose(posterior.sum(), 1, atol=1e-8):
            raise ValueError('HMM-PF posterior invalid')
        probabilities.append(posterior.tolist())
        ess = float(1 / np.dot(weights, weights))
        min_ess = min(min_ess, ess)
        if ess < count * config.resample_fraction:
            positions = (rng.random() + np.arange(count)) / count
            indices = np.searchsorted(np.cumsum(weights), positions, side='left')
            log_vol = log_vol[indices]
            state = state[indices]
            weights.fill(1 / count)
            resamples += 1
        ess_history.append(ess)
        resample_history.append(resamples)
    return {'probabilities': probabilities, 'min_ess': min_ess,
            'resamples': resamples, 'particle_count': count,
            'ess_history': ess_history, 'resample_history': resample_history}
