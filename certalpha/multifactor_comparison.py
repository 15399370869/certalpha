"""Paired, descriptive diagnostics. No account writes or automated weight changes."""
from __future__ import annotations

from itertools import combinations
import math

import numpy as np
import pandas as pd

from .multifactor_contract import FlatSignal
from .multifactor_synth import _filter_stocks

DRAWS = 10_000
SEED = 20261212
LOOKBACK = 60
SHRINK = .5
METHODS = ("equal", "manual", "rolling", "shrunk")


def paired_delta(after, before, *, min_block=1, block=None):
    """ICIR(after) minus ICIR(before). Multiple controls = reselect best on every draw.

    Resample the same circular time blocks across columns, never stocks independently.
    Sums and squared sums of each candidate block keep long series memory bounded.
    """
    controls = np.asarray(before, dtype=float)
    x = np.column_stack((after, controls))
    x = x[np.isfinite(x).all(axis=1)]
    n = len(x)
    length = max(min_block, block or min(8, max(1, n // 3)))
    result = dict(paired_dates=n, block=length, delta_icir=None, ci95=None, valid_draws=0,
                  before_icir=None, after_icir=None, reason=None)
    if n < 2 or np.any(x.std(axis=0, ddof=1) <= 1e-12):
        return dict(result, reason="配对期数不足或 IC 方差为零")
    ir = x.mean(axis=0) / x.std(axis=0, ddof=1)
    result.update(delta_icir=round(float(ir[0]-ir[1:].max()), 6),
                  before_icir=round(float(ir[1:].max()), 6), after_icir=round(float(ir[0]), 6))
    if n < max(12, 3 * length):
        return dict(result, reason="不足 12 期或不足三个时间块")
    rng = np.random.default_rng(SEED)
    moments = np.hstack((x, x*x))
    cumul = np.vstack((np.zeros(moments.shape[1]), np.cumsum(np.vstack((moments, moments[:length])), axis=0)))
    whole, tail = divmod(n, length)
    sums = cumul[length:length+n] - cumul[:n]
    draws = []
    # Each draw sums whole blocks plus exactly the needed prefix of the final block.
    batch = max(1, min(256, 500_000 // (whole * moments.shape[1])))
    for start in range(0, DRAWS, batch):
        size = min(batch, DRAWS-start)
        idx = rng.integers(n, size=(size, whole + bool(tail)))
        totals = sums[idx[:, :whole]].sum(axis=1)
        if tail:
            last = idx[:, -1]
            totals += cumul[last + tail] - cumul[last]
        s, ss = np.hsplit(totals, 2)
        variance = (ss - s*s/n) / (n-1)
        ok = (variance > np.maximum(1e-24, np.abs(ss)*1e-13)).all(axis=1)
        ratios = s[ok] / n / np.sqrt(variance[ok])
        draws.extend(ratios[:, 0] - ratios[:, 1:].max(axis=1))
    result["valid_draws"] = len(draws)
    if len(draws) < .95 * DRAWS:
        return dict(result, reason="有效重采样不足 95%")
    result["ci95"] = np.quantile(draws, [.025, .975]).round(6).tolist()
    return result


def correlation_report(names, rank_rows):
    """Pairwise Spearman on shared observations, with equal weight per valid date."""
    k = len(names)
    total = np.zeros((k, k))
    magnitude = np.zeros_like(total)
    counts = np.zeros_like(total, dtype=int)
    for ranks in rank_rows:
        frame = pd.concat(ranks, axis=1)
        c = frame.corr(method="spearman", min_periods=10).to_numpy()
        valid = np.isfinite(c)
        total[valid] += c[valid]
        magnitude[valid] += np.abs(c[valid])
        counts += valid

    def average(a):
        return np.divide(a, counts, out=np.full_like(a, np.nan), where=counts > 0)

    def matrix(a):
        return [[round(float(v), 6) if np.isfinite(v) else None for v in row] for row in a]

    signed, absolute = average(total), average(magnitude)
    pairs = [(i, j) for i, j in combinations(range(k), 2) if counts[i,j]]
    strongest, mean = None, None
    if pairs:
        mean = round(float(np.mean([absolute[i,j] for i,j in pairs])), 6)
        i, j = max(pairs, key=lambda ij: absolute[ij])
        strongest = dict(a=names[i], b=names[j], corr=round(float(signed[i,j]),6),
                         mean_abs=round(float(absolute[i,j]),6), n=int(counts[i,j]))
    return dict(names=names, matrix=matrix(signed), abs_matrix=matrix(absolute),
                counts=counts.tolist(), avg_abs_offdiag=mean, max_pair=strongest)


def _daily_ics(values, member, close, fwd, start, stop):
    """Only the estimation sample uses realized labels. Full-date member ranks stay intact."""
    ix = slice(start, stop)
    y = fwd.iloc[ix]
    m = member.iloc[ix].fillna(False).astype(bool)
    frames = [v.iloc[ix].where(m).replace([np.inf,-np.inf], np.nan) for v in values]
    common = close.iloc[ix].gt(0) & y.notna()
    for frame in frames:
        common &= frame.notna()
    yr = y.where(common).rank(axis=1)
    return np.column_stack([v.where(common).rank(axis=1).corrwith(yr, axis=1)
                            .where(common.sum(axis=1) >= 10).to_numpy() for v in frames])


def rolling_weights(history):
    """Use exactly LOOKBACK consecutive mature daily IC observations for each factor."""
    if len(history) != LOOKBACK or not np.isfinite(history).all():
        return None
    sd = history.std(axis=0, ddof=1)
    if (sd <= 1e-12).any():
        return None
    positive = np.maximum(history.mean(axis=0) / sd, 0)
    if positive.sum() <= 0:
        return np.full(len(sd), 1/len(sd)), True
    return positive / positive.sum(), False


def compare_weights(*, dates, values, ranks, weights, fwd, member, close, eligible,
                    horizon, step, top_n, rank_ic, summary, tick):
    """All four methods share training availability, signal support and evaluation labels."""
    k = len(weights)
    manual = np.asarray(weights)
    equal = np.full(k, 1/k)
    positions = close.index.get_indexer(dates)
    first = max(0, positions[0] - horizon - LOOKBACK + 1)
    last = positions[-1] - horizon + 1
    if k < 2 or last-first < LOOKBACK:
        return dict(available=False, reason="至少需要两个因子和 60 个已到期日度 IC")
    training = _daily_ics(values, member, close, fwd, first, last)
    rows, excluded, previous = [], [], {}
    for j, (d, pos) in enumerate(zip(dates, positions)):
        if j % 10 == 0:
            tick("比较四种权重", .88 + .05*j/len(dates))
        day = str(d.date())
        # T close is available at decision time. Last training signal T-h exits T.
        stop = pos - horizon + 1
        begin = stop - LOOKBACK
        fit = rolling_weights(training[begin-first:stop-first]) if begin >= first else None
        if fit is None:
            excluded.append(dict(date=day, reason="训练窗口不足、IC 缺失或零方差"))
            previous = {}
            continue
        rolling, fallback = fit
        alternatives = dict(equal=equal, manual=manual, rolling=rolling,
                            shrunk=SHRINK*rolling + (1-SHRINK)*equal)
        rs = ranks[j]
        valid = close.loc[d].gt(0) & pd.concat(rs, axis=1).notna().all(axis=1)
        eval_labels = fwd.loc[d].where(valid)
        row = dict(date=day, fit_start=str(close.index[begin].date()),
                   fit_last_signal=str(close.index[stop-1].date()),
                   fit_last_exit=str(close.index[stop-1+horizon].date()),
                   n_common=int(eval_labels.notna().sum()), fallback=fallback,
                   weights={}, ic={}, replacement={})
        targets = {}
        for key, w in alternatives.items():
            # Even a zero-weight component cannot change the comparison universe.
            score = sum(r * weight for r, weight in zip(rs,w))
            try:
                targets[key] = set(_filter_stocks(score, eligible.loc[d], top_n).index)
            except FlatSignal:
                break
            ic = rank_ic(score, eval_labels)
            if len(targets[key]) != top_n or not np.isfinite(ic):
                break
            row["ic"][key] = float(ic)
            row["weights"][key] = w.tolist()
            row["replacement"][key] = len(targets[key]-previous[key])/top_n if previous else None
        if len(row["ic"]) != len(METHODS):
            excluded.append(dict(date=day, reason="策略缺乏区分能力、目标股票不足或IC不可算"))
            previous = {}
            continue
        previous = targets
        rows.append(row)
    if len(rows) < 2:
        return dict(available=False, reason="共同有效评价期数不足", excluded=excluded)
    series = {key: [r["ic"][key] for r in rows] for key in METHODS}
    stats = {}
    for key in METHODS:
        replacement = [r["replacement"][key] for r in rows if r["replacement"][key] is not None]
        stats[key] = dict(summary(series[key]),
                          mean_weights=np.mean([r["weights"][key] for r in rows],axis=0).tolist(),
                          last_weights=rows[-1]["weights"][key],
                          replacement=float(np.mean(replacement)) if replacement else None)
    pairs = [dict(after=b, before=a, **paired_delta(series[b],series[a],min_block=math.ceil(horizon/step)))
             for a,b in combinations(METHODS,2)]
    return dict(available=True, start=rows[0]["date"], end=rows[-1]["date"], n=len(rows),
                excluded=excluded, lookback=LOOKBACK, shrink=SHRINK,
                fallback=sum(int(r["fallback"]) for r in rows), methods=stats, pairs=pairs, rows=rows)
