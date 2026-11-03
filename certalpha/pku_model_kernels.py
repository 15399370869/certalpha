# -*- coding: utf-8 -*-
"""Numerical kernels owned by the PKU CSMAR model pipeline."""
from __future__ import annotations

import numpy as np


RIDGE_ALPHA = 10.0
RIDGE_CHUNK = 150_000


def zscore_with_missing_indicator(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError("values 必须是 day×stock 二维数组")
    observed = np.isfinite(arr)
    clean = np.where(observed, arr, np.nan)
    mean = np.nanmean(clean, axis=1, keepdims=True)
    std = np.nanstd(clean, axis=1, keepdims=True)
    z = (clean - mean) / (std + 1e-6)
    z[~np.isfinite(z)] = 0.0
    return z.astype(np.float32, copy=False).ravel(), observed.ravel().astype(np.float32)


def cs_rank_label_np(labels, valid):
    arr = np.where(valid, labels, np.inf)
    order = np.argsort(arr, axis=1, kind="stable")
    n_cols = arr.shape[1]
    sorted_values = np.take_along_axis(arr, order, axis=1)
    positions = np.arange(n_cols, dtype=np.int64)
    new_segment = np.empty(arr.shape, dtype=bool)
    new_segment[:, 0] = True
    new_segment[:, 1:] = sorted_values[:, 1:] != sorted_values[:, :-1]
    first = np.maximum.accumulate(np.where(new_segment, positions, 0), axis=1)
    beyond = np.where(new_segment[:, 1:], positions[1:], n_cols)
    next_first = np.empty(arr.shape, dtype=np.int64)
    next_first[:, :n_cols - 1] = np.minimum.accumulate(
        beyond[:, ::-1], axis=1)[:, ::-1]
    next_first[:, n_cols - 1] = n_cols
    average = (first + next_first - 1) / 2.0
    restored = np.empty_like(average)
    np.put_along_axis(restored, order, average, axis=1)
    n_valid = valid.sum(axis=1, keepdims=True)
    percentile = np.where(valid, restored / np.maximum(n_valid - 1, 1), np.nan)
    return percentile.astype(np.float32)


def decile_label_np(labels, valid, n_quantiles: int = 10):
    arr = np.where(valid, labels, -np.inf)
    order = np.argsort(-arr, axis=1, kind="stable")
    rank = np.empty_like(order)
    positions = np.tile(np.arange(arr.shape[1], dtype=order.dtype), (arr.shape[0], 1))
    np.put_along_axis(rank, order, positions, axis=1)
    n_valid = valid.sum(axis=1, keepdims=True)
    group = (n_quantiles - 1) - np.minimum(
        (rank * n_quantiles) // np.maximum(n_valid, 1), n_quantiles - 1)
    return np.where(valid, group, 0).astype(np.float32)


def catr_group_weights(query_ids: np.ndarray, row_weights: np.ndarray) -> np.ndarray:
    days, inverse = np.unique(query_ids, return_inverse=True)
    sums = np.bincount(inverse, weights=row_weights.astype(np.float64),
                       minlength=len(days))
    group = np.maximum(sums, 1e-12)
    group /= group.mean()
    return group[inverse].astype(np.float32)


def ridge_fit_predict(x_fit, y_fit, w_fit, x_valid,
                      alpha: float = RIDGE_ALPHA, n_irls: int = 1):
    dimensions = x_fit.shape[1]
    identity = np.eye(dimensions)

    def fit(x, y, weights):
        xtx = np.zeros((dimensions, dimensions))
        xty = np.zeros(dimensions)
        for start in range(0, y.size, RIDGE_CHUNK):
            x_chunk = x[start:start + RIDGE_CHUNK].astype(np.float64)
            y_chunk = y[start:start + RIDGE_CHUNK]
            root_w = np.sqrt(weights[start:start + RIDGE_CHUNK].astype(np.float64))
            weighted_x = x_chunk * root_w[:, None]
            xtx += weighted_x.T @ weighted_x
            xty += weighted_x.T @ (y_chunk * root_w)
        return np.linalg.solve(xtx + alpha * identity, xty)

    beta = fit(x_fit, y_fit, w_fit)
    for _ in range(n_irls):
        residual = np.empty(y_fit.size)
        for start in range(0, y_fit.size, RIDGE_CHUNK):
            residual[start:start + RIDGE_CHUNK] = (
                y_fit[start:start + RIDGE_CHUNK] -
                x_fit[start:start + RIDGE_CHUNK].astype(np.float64) @ beta)
        cutoff = np.quantile(np.abs(residual), 0.95)
        robust = np.minimum(
            1.0, (cutoff + 1e-12) / np.maximum(np.abs(residual), 1e-12)
        ).astype(np.float32)
        beta = fit(x_fit, y_fit, w_fit * robust)
    prediction = np.empty(x_valid.shape[0])
    for start in range(0, prediction.size, RIDGE_CHUNK):
        prediction[start:start + RIDGE_CHUNK] = (
            x_valid[start:start + RIDGE_CHUNK].astype(np.float64) @ beta)
    return prediction

