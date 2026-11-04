"""One-session CCC-GARCH covariance from an aligned return window."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter


def _variance_path(squared_residuals, omega, alpha, beta):
    # The initial variance is one in the normalized return units. Each
    # subsequent variance uses the preceding residual, including the forecast.
    innovations = np.r_[1., omega + alpha * squared_residuals]
    return lfilter([1.], [1., -beta], innovations)


def _fit_marginal(returns):
    scale = returns.std()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("return variance must be positive and finite")
    residuals = (returns - returns.mean()) / scale
    squared = residuals**2

    def loss(params):
        variances = _variance_path(squared, *params)[:-1]
        return float(np.mean(np.log(variances) + squared / variances))

    max_persistence = 1. - 1e-6
    # A high-persistence start can fail SLSQP on valid, spiky price-limit
    # histories. Retry from a less persistent interior point, then fail closed.
    for start in ([0.05, 0.1, 0.85], [0.1, 0.05, 0.7]):
        fit = minimize(
            loss, start, method="SLSQP",
            bounds=[(1e-8, None), (0., max_persistence), (0., max_persistence)],
            constraints=[{"type": "ineq", "fun": lambda p: max_persistence - p[1] - p[2]}],
            options={"ftol": 1e-10, "maxiter": 200},
        )
        if (fit.success and np.shape(fit.x) == (3,) and np.isfinite(fit.x).all()
                and np.isfinite(fit.fun) and fit.x[0] > 0 and fit.x[1] >= 0
                and fit.x[2] >= 0 and fit.x[1] + fit.x[2] < 1):
            break
    else:
        raise ValueError(f"GARCH(1,1) fit failed: {fit.message}")

    omega, alpha, beta = fit.x
    variances = _variance_path(squared, omega, alpha, beta)
    standardized = residuals / np.sqrt(variances[:-1])
    next_vol = scale * np.sqrt(variances[-1])
    if (not np.isfinite(standardized).all() or standardized.std() == 0
            or not np.isfinite(next_vol) or next_vol <= 0):
        raise ValueError("invalid standardized residuals or forecast volatility")
    return standardized, next_vol


def ccc_garch_covariance(sample: pd.DataFrame) -> np.ndarray:
    """Forecast the next session's covariance in the input column order.

    Supply one complete, chronological window of decimal daily returns. The
    output is daily decimal-return variance, before shrinkage or annualization.
    Marginals use a constant sample mean and Gaussian quasi-likelihood.
    """
    if len(sample) < 3 or not len(sample.columns) or sample.columns.has_duplicates:
        raise ValueError("CCC-GARCH requires at least three sessions and unique securities")
    if (not isinstance(sample.index, pd.DatetimeIndex) or sample.index.hasnans
            or sample.index.has_duplicates or not sample.index.is_monotonic_increasing):
        raise ValueError("CCC-GARCH requires strictly increasing session dates")

    values = sample.to_numpy(dtype=float)
    standardized = np.empty_like(values)
    next_vol = np.empty(values.shape[1])
    for i, security in enumerate(sample.columns):
        try:
            if not np.isfinite(values[:, i]).all():
                raise ValueError("non-finite returns")
            standardized[:, i], next_vol[i] = _fit_marginal(values[:, i])
        except ValueError as exc:
            raise ValueError(f"{security}: {exc}") from exc

    # A common complete window makes this a Gram matrix even when N > T.
    # Normalize the centered residuals so R has unit diagonal.
    standardized -= standardized.mean(axis=0)
    standardized /= np.linalg.norm(standardized, axis=0)
    scaled = standardized * next_vol
    covariance = scaled.T @ scaled
    if not np.isfinite(covariance).all():
        raise ValueError("non-finite conditional covariance")
    return covariance
