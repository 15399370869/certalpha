"""Causal multi-factor research and constrained, long-only target construction.

All thresholds are frozen experiment parameters, not certification criteria.
The execution adapter owns fills/costs; this module never turns target returns
into reported investment performance or grants a certificate.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .backtest_data_guard import BacktestDataGapError
from .evaluation_protocol import content_hash

LOG = logging.getLogger(__name__)


class CombinationError(ValueError):
    def __init__(self, stage, reason, **details):
        self.details = {"stage": stage, "reason": reason, **details}
        super().__init__(f"多因子组合中断 [{stage}]: {reason}; {details}")
        LOG.error("%s", self)


@dataclass(frozen=True)
class CombinationProtocol:
    lookback: int = 120
    min_train: int = 60
    horizon: int = 5
    embargo: int = 1
    rebalance_days: int = 5
    min_factors: int = 5
    max_factors: int = 30
    correlation_limit: float = .65
    condition_limit: float = 50.
    residual_ic_min: float = .005
    weighting: str = "icir"
    orthogonalization: str = "sequential"
    ic_covariance_shrinkage: float = .1
    label_missing_policy: str = "fail_closed"
    max_factor_weight: float = .35
    max_factor_change: float = .20
    decay_periods: int = 10
    decay_ic: float = 0.
    # A preregistered rule: disable a component if all last N matured ICs
    # fall below decay_ic. No ad hoc response to an evaluation drawdown.

    def validate(self):
        integers = (self.lookback, self.min_train, self.horizon, self.rebalance_days,
                    self.min_factors, self.max_factors, self.decay_periods)
        if any(type(v) is not int or v <= 0 for v in integers) or type(self.embargo) is not int or self.embargo < 0:
            raise CombinationError("protocol", "invalid integer parameter")
        if not (3 <= self.min_train <= self.lookback and 2 <= self.min_factors <= self.max_factors <= 30):
            raise CombinationError("protocol", "invalid sample/pool bounds")
        if not (0 < self.correlation_limit < 1 and self.condition_limit > 1
                and 0 <= self.residual_ic_min <= 1 and 0 < self.max_factor_weight <= 1
                and 0 < self.max_factor_change <= 1 and -1 <= self.decay_ic <= 1):
            raise CombinationError("protocol", "invalid threshold")
        if self.weighting not in {"equal", "icir", "risk_parity", "max_icir"}:
            raise CombinationError("protocol", "unknown weighting")
        if self.orthogonalization not in {'none', 'sequential', 'symmetric'}:
            raise CombinationError('protocol', 'unknown orthogonalization')
        if self.label_missing_policy not in {'fail_closed', 'pairwise_available'}:
            raise CombinationError('protocol', 'unknown label missing policy')
        if not 0 <= self.ic_covariance_shrinkage <= 1:
            raise CombinationError('protocol', 'invalid IC covariance shrinkage')
        if not all(np.isfinite(v) for v in asdict(self).values() if isinstance(v, (float, int))):
            raise CombinationError("protocol", "non-finite threshold")


def require_frame(frame, dates, codes, name, mask=None):
    if not isinstance(frame, pd.DataFrame) or not frame.index.equals(dates) or not frame.columns.equals(codes):
        raise BacktestDataGapError("multifactor_alignment", "日期/股票轴不一致", field=name)
    bad = ~np.isfinite(frame.to_numpy(dtype=float))
    if mask is not None:
        bad &= np.asarray(mask, dtype=bool)
    if bad.any():
        i, j = np.argwhere(bad)[0]
        raise BacktestDataGapError("multifactor_data", "必需输入缺失或非有限", date=dates[i], codes=[codes[j]], field=name)


def _rank_z(frame, active):
    x = frame.where(active).rank(axis=1, pct=True)
    sd = x.std(axis=1, ddof=0)
    if (sd <= 1e-12).any() or sd.isna().any():
        raise CombinationError("factor", "constant factor cross-section", date=str(sd.index[(sd <= 1e-12) | sd.isna()][0]))
    return x.sub(x.mean(axis=1), axis=0).div(sd, axis=0)


def _daily_ic(x, y, active):
    values = []
    for i in range(len(x)):
        m = active[i]
        a, b = x[i, m], y[i, m]
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise BacktestDataGapError("statistics", "IC 输入出现非有限值", field=f"row:{i}")
        if len(a) < 5 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
            raise CombinationError("statistics", "undefined daily IC", row=i)
        values.append(float(pd.Series(a).rank().corr(pd.Series(b).rank())))
    return np.array(values)


def _masked_daily_ic(x, y, active):
    """NaN means unavailable outcome. Preserve days; never use validity to trade."""
    values = np.full(len(x), np.nan)
    for i in range(len(x)):
        m = active[i] & np.isfinite(y[i])
        a, b = x[i, m], y[i, m]
        if len(a) >= 5 and np.isfinite(a).all() and np.std(a) >= 1e-12 and np.std(b) >= 1e-12:
            values[i] = float(pd.Series(a).rank().corr(pd.Series(b).rank()))
    return values


def _bounded_weights(desired, cap, previous=None, change=1.):
    n = len(desired)
    lo = np.zeros(n) if previous is None else np.maximum(0, previous - change)
    hi = np.full(n, cap) if previous is None else np.minimum(cap, previous + change)
    if lo.sum() > 1 + 1e-9 or hi.sum() < 1 - 1e-9:
        raise CombinationError("factor_weights", "weight caps/change limits infeasible")
    fit = minimize(lambda w: float(np.sum((w-desired)**2)), np.full(n, 1/n),
                   method="SLSQP", bounds=list(zip(lo, hi)),
                   constraints=[{"type": "eq", "fun": lambda w: w.sum()-1}],
                   options={"ftol": 1e-12, "maxiter": 500})
    if (not fit.success or np.shape(fit.x)!=(n,) or not np.isfinite(fit.x).all()
            or abs(fit.x.sum()-1) > 1e-7 or np.any(fit.x < lo-1e-7) or np.any(fit.x > hi+1e-7)):
        raise CombinationError("factor_weights", "weight projection failed", solver=fit.message)
    return fit.x


def combine_walk_forward(factors: Mapping[str, pd.DataFrame], labels: pd.DataFrame,
                         active: pd.DataFrame, *, start, protocol: CombinationProtocol,
                         directions: Mapping[str, int], label_available_at=None):
    """Refit from matured labels only. Input order is the frozen economic priority.

    Sequential orthogonalization preserves named-factor ordering. Coefficients
    are fitted on training data only. Residual IC/decay admission also uses only
    matured training labels. Full evaluation tail with immature labels is kept
    for trading, but explicitly excluded from outcome metrics.
    """
    p = protocol
    p.validate()
    names = list(factors)
    dates, codes = labels.index, labels.columns
    if (not isinstance(dates, pd.DatetimeIndex) or dates.hasnans or dates.has_duplicates
            or not dates.is_monotonic_increasing or codes.has_duplicates or len(codes) < 5):
        raise CombinationError("alignment", "invalid axes or fewer than five securities")
    if not p.min_factors <= len(names) <= p.max_factors or set(directions) != set(names) or any(directions[n] not in (-1, 1) for n in names):
        raise CombinationError("admission", "pool count/directions invalid")
    require_frame(active, dates, codes, "universe_member")
    if not active.isin([True, False, 0, 1]).all().all() or (active.sum(axis=1) < 5).any():
        raise CombinationError("universe", "invalid or insufficient PIT universe")
    active = active.astype(bool)
    arrivals = None
    if label_available_at is not None:
        if not label_available_at.index.equals(dates) or not label_available_at.columns.equals(codes):
            raise CombinationError('labels', 'arrival receipt axes mismatch')
        arrivals = label_available_at.apply(lambda col: pd.to_datetime(col, utc=True, errors='raise'))
    # Strict axes and required factor values: never shrink the universe to hide gaps.
    z = []
    for name, frame in factors.items():
        require_frame(frame, dates, codes, name, active)
        z.append(_rank_z(frame * directions[name], active).to_numpy())
    X = np.stack(z, axis=2)
    Y, M = labels.to_numpy(float), active.to_numpy(bool)
    if len(dates) <= p.horizon:
        raise CombinationError("labels", "no mature labels")
    if arrivals is None and p.label_missing_policy == 'fail_closed':
        require_frame(labels.iloc[:-p.horizon], dates[:-p.horizon], codes, "labels", M[:-p.horizon])
    evaluate_ic = _daily_ic if p.label_missing_policy == 'fail_closed' else _masked_daily_ic
    def arrived_positions(positions, asof):
        if arrivals is None:
            return positions
        cutoff = pd.Timestamp(asof)
        cutoff = cutoff.tz_localize('UTC') if cutoff.tzinfo is None else cutoff.tz_convert('UTC')
        arrived = arrivals.iloc[positions].le(cutoff).to_numpy()
        return positions[np.all(arrived | ~M[positions], axis=1)]
    start = pd.Timestamp(start)
    if start not in dates:
        raise CombinationError("protocol", "start must be a session in frozen calendar")
    first = dates.get_loc(start)
    if first - p.horizon - p.embargo + 1 < p.min_train:
        raise CombinationError("training", "insufficient purged training history")
    scores = pd.DataFrame(np.nan, index=dates[first:], columns=codes)
    audits, previous = [], None
    for t in range(first, len(dates), p.rebalance_days):
        stop = t - p.horizon - p.embargo + 1
        begin = max(0, stop-p.lookback)
        positions = np.arange(begin, stop)
        positions = arrived_positions(positions, dates[t])
        if len(positions) < p.min_train:
            raise CombinationError('labels', 'insufficient fully arrived training sessions', date=str(dates[t]))
        train, mask = X[positions], M[positions]
        basis = np.eye(len(names))
        original_condition = float(np.linalg.cond(train[mask]))
        if p.orthogonalization == 'symmetric':
            if not np.isfinite(original_condition) or original_condition > p.condition_limit:
                raise CombinationError('orthogonalization', 'ill-conditioned symmetric input', condition=original_condition)
            gram = train[mask].T @ train[mask] / mask.sum()
            eigenvalues, vectors = np.linalg.eigh(gram)
            if eigenvalues.min() <= 1e-12:
                raise CombinationError('orthogonalization', 'singular symmetric input')
            basis = (vectors * (1/np.sqrt(eigenvalues))) @ vectors.T
        transformed = train @ basis
        kept, residuals, transformations, events, ic_list = [], [], [], [], []
        for j, name in enumerate(names):
            original = train[:, :, j]
            # Mean absolute DAILY cross-sectional rank correlation (not IC-series correlation).
            correlations = [float(np.mean([abs(np.corrcoef(original[k, mask[k]], train[k, mask[k], old])[0, 1])
                                          for k in range(len(train))])) for old in kept]
            residual, transform = transformed[:, :, j].copy(), basis[:, j].copy()
            for r, v in zip(residuals if p.orthogonalization == 'sequential' else [], transformations):
                beta = float(np.sum(residual[mask]*r[mask]) / np.sum(r[mask]**2))
                residual -= beta*r
                transform -= beta*v
            sd = float(np.sqrt(np.mean(residual[mask]**2)))
            if sd < 1e-8:
                events.append({"factor": name, "decision": "removed", "reason": "redundant_zero_residual"})
                continue
            residual /= sd
            transform /= sd
            remaining = [float(np.mean([abs(np.corrcoef(residual[k, mask[k]], r[k, mask[k]])[0,1])
                                         for k in range(len(train))])) for r in residuals]
            if p.orthogonalization != 'none' and max(remaining, default=0.) > p.correlation_limit:
                events.append({"factor":name,"decision":"removed","reason":"residual_daily_correlation",
                               "max_residual_correlation":max(remaining)})
                continue
            ic = evaluate_ic(residual, Y[positions], mask)
            if p.label_missing_policy == 'pairwise_available':
                ic = ic[np.isfinite(ic)]
                if len(ic) < p.min_train:
                    events.append({'factor': name, 'decision': 'disabled', 'reason': 'insufficient_observed_label_days',
                                   'observed_days': len(ic)})
                    continue
            decayed = len(ic) >= p.decay_periods and bool(np.all(ic[-p.decay_periods:] < p.decay_ic))
            if float(ic.mean()) < p.residual_ic_min or decayed:
                events.append({"factor": name, "decision": "disabled", "reason": "decay_rule" if decayed else "residual_ic_insufficient", "residual_ic": float(ic.mean())})
                continue
            kept.append(j); residuals.append(residual); transformations.append(transform); ic_list.append(ic)
            events.append({"factor": name, "decision": "orthogonalized", "max_original_correlation": max(correlations, default=0.),
                           "redundancy_triggered": max(correlations, default=0.) > p.correlation_limit, "residual_ic": float(ic.mean())})
        if len(kept) < p.min_factors:
            raise CombinationError("admission", "too few independent supported factors", date=str(dates[t]), events=events)
        R = np.stack(residuals, axis=2)[mask]
        condition = float(np.linalg.cond(R))
        if not np.isfinite(condition) or condition > p.condition_limit:
            raise CombinationError("orthogonalization", "ill-conditioned residual matrix", condition=condition)
        ics = np.column_stack(ic_list)
        means, stds = ics.mean(axis=0), ics.std(axis=0, ddof=1)
        if p.weighting == "icir":
            if np.any(stds < 1e-10):
                raise CombinationError("statistics", "ICIR undefined: zero IC variance")
            desired = np.maximum(means/stds, 0)
        elif p.weighting == "risk_parity":
            # Factor signal-payoff proxies, not IC volatility and not stock returns.
            payoffs = np.column_stack([np.array([np.mean(r[k, mask[k]]*Y[positions[k], mask[k]]) for k in range(len(mask))]) for r in residuals])
            cov = np.atleast_2d(np.cov(payoffs, rowvar=False))
            cov = .9*cov + .1*np.diag(np.diag(cov))
            scale = float(np.trace(cov))
            if scale <= 1e-12:
                raise CombinationError("factor_weights", "risk parity has no measurable payoff variance")
            cov /= scale
            def risk_loss(w):
                contributions = w*(cov@w)
                return float(np.sum((contributions - contributions.mean())**2))
            fit = minimize(risk_loss, np.full(len(kept), 1/len(kept)), method="SLSQP",
                           bounds=[(1e-8, 1.)]*len(kept), constraints=[{"type": "eq", "fun": lambda w: w.sum()-1}],
                           options={"ftol": 1e-14, "maxiter": 1000})
            if not fit.success or np.shape(fit.x)!=(len(kept),) or not np.isfinite(fit.x).all():
                raise CombinationError("factor_weights", "risk parity failed", solver=fit.message)
            desired = fit.x
        else:
            desired = np.ones(len(kept))
        if desired.sum() <= 0:
            raise CombinationError("factor_weights", "no positive weight evidence")
        prior = previous[kept] if previous is not None else None
        if previous is not None and any(previous[j] > p.max_factor_change+1e-8 for j in set(range(len(names)))-set(kept)):
            raise CombinationError("factor_weights", "disable rule conflicts with frozen weight-change cap")
        weights = _bounded_weights(desired/desired.sum(), p.max_factor_weight, prior, p.max_factor_change)
        ic_covariance_condition = None
        if p.weighting == 'max_icir':
            covariance = np.atleast_2d(np.cov(ics, rowvar=False))
            shrink = p.ic_covariance_shrinkage
            covariance = (1-shrink)*covariance + shrink*np.diag(np.diag(covariance))
            ic_covariance_condition = float(np.linalg.cond(covariance))
            if not np.isfinite(ic_covariance_condition) or ic_covariance_condition > p.condition_limit or np.linalg.eigvalsh(covariance).min() <= 1e-12:
                raise CombinationError('factor_weights', 'ill-conditioned IC covariance', condition=ic_covariance_condition)
            lower = np.zeros(len(kept)) if prior is None else np.maximum(0, prior-p.max_factor_change)
            upper = np.full(len(kept), p.max_factor_weight) if prior is None else np.minimum(p.max_factor_weight, prior+p.max_factor_change)
            def negative_icir(w):
                return -float(means @ w / np.sqrt(w @ covariance @ w))
            fit = minimize(negative_icir, weights, method='SLSQP', bounds=list(zip(lower, upper)),
                           constraints=[{'type': 'eq', 'fun': lambda w: w.sum()-1}], options={'ftol': 1e-12, 'maxiter': 1000})
            if (not fit.success or np.shape(fit.x) != weights.shape or not np.isfinite(fit.x).all()
                    or abs(fit.x.sum()-1) > 1e-7 or np.any(fit.x < lower-1e-7) or np.any(fit.x > upper+1e-7)):
                raise CombinationError('factor_weights', 'constrained max ICIR solver failed', solver=str(fit.message))
            weights = fit.x
        risk_contributions=None
        if p.weighting == "risk_parity":
            lower=np.zeros(len(kept)) if prior is None else np.maximum(0,prior-p.max_factor_change)
            upper=np.full(len(kept),p.max_factor_weight) if prior is None else np.minimum(p.max_factor_weight,prior+p.max_factor_change)
            fit=minimize(risk_loss,weights,method="SLSQP",bounds=list(zip(lower,upper)),
                         constraints=[{"type":"eq","fun":lambda w:w.sum()-1}],options={"ftol":1e-14,"maxiter":1000})
            if (not fit.success or np.shape(fit.x)!=(len(kept),) or not np.isfinite(fit.x).all()
                    or abs(fit.x.sum()-1)>1e-7 or np.any(fit.x<lower-1e-7) or np.any(fit.x>upper+1e-7)):
                raise CombinationError("factor_weights","constrained risk parity failed",solver=str(fit.message))
            weights=fit.x
            contributions=weights*(cov@weights)
            if not np.isfinite(contributions).all() or contributions.sum()<=1e-12:
                raise CombinationError("factor_weights","risk contribution undefined")
            risk_contributions=dict(zip([names[k] for k in kept],(contributions/contributions.sum()).tolist()))
        full = np.zeros(len(names)); full[kept] = weights
        end = min(len(dates), t+p.rebalance_days)
        signal = X[t:end] @ np.array(transformations).T @ weights
        scores.loc[dates[t:end]] = np.where(M[t:end], signal, np.nan)
        eval_end=min(end,len(dates)-p.horizon)
        component_oos={}
        eval_positions = arrived_positions(np.arange(t, max(t, eval_end)), dates[-1])
        if len(eval_positions):
            for j,transform in zip(kept,transformations):
                observed = evaluate_ic(X[eval_positions]@transform,Y[eval_positions],M[eval_positions])
                finite = observed[np.isfinite(observed)]
                if len(finite):component_oos[names[j]]=float(finite.mean())
        audits.append({"date": str(dates[t].date()), "train_start": str(dates[positions[0]].date()),
                       "train_end": str(dates[positions[-1]].date()), "latest_label_date": str(dates[positions[-1]+p.horizon].date()),
                       "training_sessions": [str(dates[k]) for k in positions],
                       "label_availability_basis": 'actual_receipts' if arrivals is not None else 'development_horizon_assumption',
                       "receipt_cutoff_policy": 'explicit index timestamp; naive session dates conservatively interpreted as UTC midnight',
                       "input_condition_number": original_condition if np.isfinite(original_condition) else None,
                       "ic_covariance_condition": ic_covariance_condition,
                       "factor_weights": dict(zip(names, full.tolist())), "factor_weight_change_l1": None if previous is None else float(abs(full-previous).sum()),
                       "condition_number": condition, "events": events, "transform": np.array(transformations).tolist(),
                       "weight_basis":p.orthogonalization + "_components_in_frozen_factor_priority",
                       "risk_contribution_fractions":risk_contributions,
                       "effective_original_loadings":dict(zip(names,(np.array(transformations).T@weights).tolist())),
                       "subsequent_block_rank_ic":component_oos,
                       "training_icir": dict(zip([names[k] for k in kept], (means/np.maximum(stds, 1e-10)).tolist()))})
        previous = full
    mature_end = len(dates)-p.horizon
    if mature_end <= first:
        raise CombinationError("evaluation", "no matured evaluation labels")
    evaluated = arrived_positions(np.arange(first, mature_end), dates[-1])
    if not len(evaluated):
        raise CombinationError('evaluation', 'no arrived evaluation labels')
    all_ic = evaluate_ic(scores.loc[dates[evaluated]].to_numpy(), Y[evaluated], M[evaluated])
    known = np.isfinite(all_ic)
    evaluated, ic = evaluated[known], all_ic[known]
    if not len(ic):raise CombinationError('evaluation','no evaluable observed label days')
    windows = []
    for block in np.array_split(np.arange(len(ic)), min(4, len(ic))):
        windows.append({"start": str(dates[evaluated[block[0]]].date()), "end": str(dates[evaluated[block[-1]]].date()), "n": len(block), "rank_ic": float(ic[block].mean())})
    report = {"protocol_hash": content_hash(asdict(p)), "protocol": asdict(p), "refits": audits,
              "evaluation": {"rank_ic": float(ic.mean()), "icir": float(ic.mean()/ic.std(ddof=1)) if len(ic)>1 and ic.std(ddof=1)>1e-10 else None,
                             "days": len(ic), "immature_tail_days": p.horizon, "windows": windows},
              "certified": False, "scope_type": "development_walk_forward", "pool_warning": "less_than_five" if p.min_factors < 5 else None}
    if arrivals is not None:
        from .full_pipeline_lookahead import _frame_hash
        report['label_arrival_sha256'] = _frame_hash(arrivals)
        report['evaluation']['excluded_pending_sessions'] = mature_end-first-len(evaluated)
        report['evaluation']['availability_asof'] = str(dates[-1])
    return scores, report


@dataclass(frozen=True)
class PortfolioConstraints:
    max_weight: float = .015
    max_active_weight: float = .03
    tracking_error: float = .07
    industry_deviation: float = .05
    style_deviation: float = .5
    turnover: float = .3
    initial_turnover: float = 1.
    risk_aversion: float = 1.
    cost_penalty: float = .001
    covariance_shrinkage: float = .1
    annualization: int = 252

    def validate(self):
        if any(not np.isfinite(v) or v < 0 for v in asdict(self).values()):
            raise CombinationError("optimizer_protocol", "invalid numeric constraint")
        if not (0 < self.max_weight <= 1 and 0 <= self.max_active_weight <= 1 and 0 < self.tracking_error
                and 0 <= self.turnover <= 1 and 0 <= self.initial_turnover <= 1 and self.annualization > 0
                and 0 <= self.covariance_shrinkage <= 1):
            raise CombinationError("optimizer_protocol", "invalid constraint bounds")


def optimize_portfolio(alpha, benchmark, previous, covariance, industries, styles,
                       *, constraints: PortfolioConstraints, initial=False, eligible=None):
    """Covariance must be annualized and as-of decision time.

    Turnover is half L1 including the cash leg, so funding from cash costs 100%.
    Returned diagnostics describe TARGETS; actual exposure can differ on fills.
    """
    c = constraints; c.validate()
    a, b, old, cov, ind, sty = [np.asarray(v, dtype=float) for v in (alpha, benchmark, previous, covariance, industries, styles)]
    if a.ndim!=1 or not len(a):
        raise CombinationError("optimizer_data", "alpha must be a nonempty vector")
    n = len(a)
    if b.shape != (n,) or old.shape != (n,) or cov.shape != (n,n) or ind.ndim != 2 or sty.ndim != 2 or ind.shape[0] != n or sty.shape[0] != n or not ind.shape[1] or not sty.shape[1]:
        raise CombinationError("optimizer_data", "risk input axes/dimensions mismatch")
    if any(not np.isfinite(v).all() for v in (a,b,old,cov,ind,sty)):
        raise BacktestDataGapError("optimizer", "风险模型、基准或实际持仓存在缺口")
    if abs(b.sum()-1)>1e-8 or (b<0).any() or (old<0).any() or old.sum()>1+1e-8:
        raise CombinationError("optimizer_data", "invalid benchmark/holdings")
    if not np.allclose(cov,cov.T,atol=1e-10) or np.linalg.eigvalsh(cov).min() < -1e-10:
        raise CombinationError("risk_model", "covariance is not symmetric positive semidefinite")
    lo, hi = np.maximum(0,b-c.max_active_weight), np.minimum(c.max_weight,b+c.max_active_weight)
    if eligible is not None:
        if np.shape(eligible)!=(n,):
            raise CombinationError("optimizer_data", "eligible axes mismatch")
        if not np.isin(eligible,[True,False]).all():
            raise CombinationError("optimizer_data", "eligible must contain known boolean states")
        hi = np.where(eligible, hi, 0.)
    if np.any(lo>hi) or lo.sum()>1+1e-9 or hi.sum()<1-1e-9:
        raise CombinationError("optimizer", "stock limits infeasible", lower_sum=float(lo.sum()), upper_sum=float(hi.sum()))
    turnover_limit = c.initial_turnover if initial else c.turnover
    # Auxiliary |w-old| variables make transaction cost and turnover linear.
    def objective(v):
        w, u = v[:n],v[n:]; d=w-b
        return float(-a@w + c.risk_aversion*(d@cov@d) + c.cost_penalty*u.sum())
    def margins(v):
        w,u=v[:n],v[n:]; d=w-b
        return np.r_[u-(w-old), u+(w-old), c.tracking_error**2-d@cov@d,
                     c.industry_deviation-ind.T@d, c.industry_deviation+ind.T@d,
                     c.style_deviation-sty.T@d, c.style_deviation+sty.T@d,
                     2*turnover_limit-u.sum()-abs(1-old.sum())]
    fit=minimize(objective, np.r_[b,abs(b-old)], method="SLSQP", bounds=list(zip(lo,hi))+[(0.,2.)]*n,
                 constraints=[{"type":"eq","fun":lambda v:v[:n].sum()-1}, {"type":"ineq","fun":margins}],
                 options={"ftol":1e-11,"maxiter":1500})
    if np.shape(fit.x)!=(2*n,) or not np.isfinite(fit.x).all() or not np.isfinite(fit.fun):
        raise CombinationError("optimizer", "solver returned non-finite or malformed result", solver=str(fit.message))
    if (not fit.success or abs(fit.x[:n].sum()-1)>1e-7 or not np.isfinite(margins(fit.x)).all() or margins(fit.x).min() < -1e-7
            or np.any(fit.x[:n]<lo-1e-7) or np.any(fit.x[:n]>hi+1e-7)):
        raise CombinationError("optimizer", "infeasible or solver failed; constraints not relaxed", solver=str(fit.message), min_margin=float(margins(fit.x).min()))
    w=fit.x[:n]; d=w-b
    return w, {"tracking_error": float(np.sqrt(max(0,d@cov@d))), "turnover": float((abs(w-old).sum()+abs(1-old.sum()))/2),
               "industry_active": (ind.T@d).tolist(), "style_active": (sty.T@d).tolist(), "max_weight": float(w.max()),
               "max_active_weight":float(abs(d).max()), "objective":float(fit.fun), "solver":"SLSQP", "constraints_relaxed":False}
