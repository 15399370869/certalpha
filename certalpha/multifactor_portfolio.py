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
from scipy.optimize import minimize, linprog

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
        if self.weighting not in {"equal", "icir", "risk_parity"}:
            raise CombinationError("protocol", "unknown weighting")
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
                         directions: Mapping[str, int]):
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
    # Strict axes and required factor values: never shrink the universe to hide gaps.
    z = []
    for name, frame in factors.items():
        require_frame(frame, dates, codes, name, active)
        z.append(_rank_z(frame * directions[name], active).to_numpy())
    X = np.stack(z, axis=2)
    Y, M = labels.to_numpy(float), active.to_numpy(bool)
    if len(dates) <= p.horizon:
        raise CombinationError("labels", "no mature labels")
    require_frame(labels.iloc[:-p.horizon], dates[:-p.horizon], codes, "labels", M[:-p.horizon])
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
        train, mask = X[begin:stop], M[begin:stop]
        kept, residuals, transformations, events, ic_list = [], [], [], [], []
        for j, name in enumerate(names):
            original = train[:, :, j]
            # Mean absolute DAILY cross-sectional rank correlation (not IC-series correlation).
            correlations = [float(np.mean([abs(np.corrcoef(original[k, mask[k]], train[k, mask[k], old])[0, 1])
                                          for k in range(len(train))])) for old in kept]
            residual, transform = original.copy(), np.eye(len(names))[j].copy()
            for r, v in zip(residuals, transformations):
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
            if max(remaining, default=0.) > p.correlation_limit:
                events.append({"factor":name,"decision":"removed","reason":"residual_daily_correlation",
                               "max_residual_correlation":max(remaining)})
                continue
            ic = _daily_ic(residual, Y[begin:stop], mask)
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
            payoffs = np.column_stack([np.array([np.mean(r[k, mask[k]]*Y[begin+k, mask[k]]) for k in range(len(mask))]) for r in residuals])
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
        if eval_end>t:
            for j,transform in zip(kept,transformations):
                component_oos[names[j]]=float(_daily_ic(X[t:eval_end]@transform,Y[t:eval_end],M[t:eval_end]).mean())
        audits.append({"date": str(dates[t].date()), "train_start": str(dates[begin].date()),
                       "train_end": str(dates[stop-1].date()), "latest_label_date": str(dates[stop-1+p.horizon].date()),
                       "factor_weights": dict(zip(names, full.tolist())), "factor_weight_change_l1": None if previous is None else float(abs(full-previous).sum()),
                       "condition_number": condition, "events": events, "transform": np.array(transformations).tolist(),
                       "weight_basis":"orthogonal_components_in_frozen_factor_priority",
                       "risk_contribution_fractions":risk_contributions,
                       "effective_original_loadings":dict(zip(names,(np.array(transformations).T@weights).tolist())),
                       "subsequent_block_rank_ic":component_oos,
                       "training_icir": dict(zip([names[k] for k in kept], (means/np.maximum(stds, 1e-10)).tolist()))})
        previous = full
    mature_end = len(dates)-p.horizon
    if mature_end <= first:
        raise CombinationError("evaluation", "no matured evaluation labels")
    ic = _daily_ic(scores.iloc[:mature_end-first].to_numpy(), Y[first:mature_end], M[first:mature_end])
    windows = []
    for block in np.array_split(np.arange(len(ic)), min(4, len(ic))):
        windows.append({"start": str(dates[first+block[0]].date()), "end": str(dates[first+block[-1]].date()), "n": len(block), "rank_ic": float(ic[block].mean())})
    report = {"protocol_hash": content_hash(asdict(p)), "protocol": asdict(p), "refits": audits,
              "evaluation": {"rank_ic": float(ic.mean()), "icir": float(ic.mean()/ic.std(ddof=1)) if len(ic)>1 and ic.std(ddof=1)>1e-10 else None,
                             "days": len(ic), "immature_tail_days": p.horizon, "windows": windows},
              "certified": False, "scope_type": "development_walk_forward", "pool_warning": "less_than_five" if p.min_factors < 5 else None}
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
                       *, constraints: PortfolioConstraints, initial=False, eligible=None,
                       buy_capacity=None, sell_capacity=None, linear_cost=None, quadratic_cost=None):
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
    vectors = {}
    for name, value, default in (("buy_capacity", buy_capacity, 1.),
                                 ("sell_capacity", sell_capacity, 1.),
                                 ("linear_cost", linear_cost, c.cost_penalty),
                                 ("quadratic_cost", quadratic_cost, 0.)):
        vector = np.full(n, default) if value is None else np.asarray(value, dtype=float)
        if vector.shape != (n,) or not np.isfinite(vector).all() or (vector < 0).any():
            raise CombinationError("optimizer_data", "invalid execution forecast", field=name)
        if name.endswith("capacity") and (vector > 1).any():
            raise CombinationError("optimizer_data", "capacity must be an equity fraction", field=name)
        vectors[name] = vector
    lo = np.maximum.reduce([np.zeros(n), b-c.max_active_weight, old-vectors["sell_capacity"]])
    hi = np.minimum.reduce([np.full(n,c.max_weight), b+c.max_active_weight, old+vectors["buy_capacity"]])
    if eligible is not None:
        if np.shape(eligible)!=(n,) or not np.isin(eligible,[True,False]).all():
            raise CombinationError("optimizer_data", "eligible must contain known boolean states")
        # An excluded holding can remain when a sell restriction prevents liquidation.
        excluded_cap = np.maximum(0., old-vectors["sell_capacity"])
        hi = np.minimum(hi, np.where(eligible, 1., excluded_cap))
    if np.any(lo>hi) or lo.sum()>1+1e-9 or hi.sum()<1-1e-9:
        raise CombinationError("optimizer", "stock limits infeasible", failure_kind="bounds_infeasible",
                               conflicting_indices=np.flatnonzero(lo>hi).tolist(),
                               lower_sum=float(lo.sum()), upper_sum=float(hi.sum()))
    turnover_limit = c.initial_turnover if initial else c.turnover
    # Auxiliary |w-old| variables make transaction cost and turnover linear.
    def objective(v):
        w, u = v[:n],v[n:]; d=w-b
        return float(-a@w + c.risk_aversion*(d@cov@d) + vectors["linear_cost"]@u + vectors["quadratic_cost"]@((w-old)**2))
    def objective_gradient(v):
        w = v[:n]
        return np.r_[-a+2*c.risk_aversion*(cov@(w-b))
                     +2*vectors["quadratic_cost"]*(w-old), vectors["linear_cost"]]

    def margins(v):
        w,u=v[:n],v[n:]; d=w-b
        return np.r_[u-(w-old), u+(w-old), c.tracking_error**2-d@cov@d,
                     c.industry_deviation-ind.T@d, c.industry_deviation+ind.T@d,
                     c.style_deviation-sty.T@d, c.style_deviation+sty.T@d,
                     2*turnover_limit-u.sum()-abs(1-old.sum())]
    # Prove linear infeasibility independently of the nonlinear solver.
    eye = np.eye(n)
    zeros = np.zeros((ind.shape[1], n))
    style_zeros = np.zeros((sty.shape[1], n))
    A = np.vstack([np.c_[eye,-eye], np.c_[-eye,-eye],
                   np.c_[ind.T,zeros], np.c_[-ind.T,zeros],
                   np.c_[sty.T,style_zeros], np.c_[-sty.T,style_zeros],
                   np.r_[np.zeros(n),np.ones(n)][None,:]])
    rhs = np.r_[old,-old,c.industry_deviation+ind.T@b,c.industry_deviation-ind.T@b,
                c.style_deviation+sty.T@b,c.style_deviation-sty.T@b,
                2*turnover_limit-abs(1-old.sum())]
    bounds = list(zip(lo,hi))+[(0.,2.)]*n
    feasible = linprog(np.zeros(2*n), A_ub=A, b_ub=rhs,
                       A_eq=np.r_[np.ones(n),np.zeros(n)][None,:], b_eq=[1.],
                       bounds=bounds, method="highs")
    if not feasible.success:
        raise CombinationError("optimizer", "linear constraints infeasible or solver failed",
                               failure_kind="linear_infeasible" if feasible.status == 2 else "linear_solver_failed",
                               solver=str(feasible.message))
    start = np.r_[b,abs(b-old)]
    if (b<lo).any() or (b>hi).any() or margins(start).min() < -1e-7:
        start = feasible.x
    te_diagnostics = {"tracking_error_feasibility":"verified_at_start"}
    if margins(start).min() < -1e-7:
        def variance(v):
            active = v[:n]-b
            return float(active@cov@active)

        def variance_gradient(v):
            return np.r_[2*cov@(v[:n]-b), np.zeros(n)]

        linear_constraints = [
            {"type":"eq", "fun":lambda v:v[:n].sum()-1,
             "jac":lambda v:np.r_[np.ones(n),np.zeros(n)]},
            {"type":"ineq", "fun":lambda v:rhs-A@v, "jac":lambda v:-A}]
        risk_fit = minimize(variance, feasible.x, jac=variance_gradient, method="SLSQP",
                            bounds=bounds, constraints=linear_constraints,
                            options={"ftol":1e-13,"maxiter":1500})
        point = np.asarray(risk_fit.x)
        if point.shape != (2*n,) or not np.isfinite(point).all():
            raise CombinationError("optimizer", "TE feasibility solver returned invalid values",
                                   failure_kind="te_feasibility_unresolved")
        gradient = variance_gradient(point)
        tangent = linprog(gradient, A_ub=A, b_ub=rhs,
                          A_eq=np.r_[np.ones(n),np.zeros(n)][None,:], b_eq=[1.],
                          bounds=bounds, method="highs")
        # Convex variance lies above every tangent. Allow numerical tolerance.
        lower = None
        if tangent.success and np.isfinite(tangent.fun):
            lower = max(0., variance(point)+float(tangent.fun)-float(gradient@point)-1e-8)
            if lower > c.tracking_error**2+1e-8:
                raise CombinationError("optimizer", "tracking error limit infeasible",
                                       failure_kind="tracking_error_infeasible",
                                       tracking_error_lower_bound=float(np.sqrt(lower)),
                                       tracking_error_limit=c.tracking_error)
        valid = (abs(point[:n].sum()-1)<=1e-7 and (point[:n]>=lo-1e-7).all()
                 and (point[:n]<=hi+1e-7).all() and (rhs-A@point>=-1e-7).all()
                 and margins(point).min()>=-1e-7)
        if not valid:
            raise CombinationError("optimizer", "TE feasibility could not be established",
                                   failure_kind="te_feasibility_unresolved",
                                   variance_lower_bound=lower, solver=str(risk_fit.message))
        start = point
        te_diagnostics = {"tracking_error_feasibility":"verified_after_risk_minimization",
                          "variance_lower_bound":lower}
    fit=minimize(objective, start, jac=objective_gradient, method="SLSQP", bounds=bounds,
                 constraints=[{"type":"eq","fun":lambda v:v[:n].sum()-1}, {"type":"ineq","fun":margins}],
                 options={"ftol":1e-11,"maxiter":1500})
    if np.shape(fit.x)!=(2*n,) or not np.isfinite(fit.x).all() or not np.isfinite(fit.fun):
        raise CombinationError("optimizer", "solver returned non-finite or malformed result", solver=str(fit.message))
    if (not fit.success or abs(fit.x[:n].sum()-1)>1e-7 or not np.isfinite(margins(fit.x)).all() or margins(fit.x).min() < -1e-7
            or np.any(fit.x[:n]<lo-1e-7) or np.any(fit.x[:n]>hi+1e-7)):
        raise CombinationError("optimizer", "infeasible or solver failed; constraints not relaxed", failure_kind="objective_solver_failed", solver=str(fit.message), min_margin=float(margins(fit.x).min()))
    w=fit.x[:n]; d=w-b
    return w, {**te_diagnostics, "tracking_error": float(np.sqrt(max(0,d@cov@d))), "turnover": float((abs(w-old).sum()+abs(1-old.sum()))/2),
               "industry_active": (ind.T@d).tolist(), "style_active": (sty.T@d).tolist(), "max_weight": float(w.max()),
               "max_active_weight":float(abs(d).max()), "objective":float(fit.fun), "solver":"SLSQP", "constraints_relaxed":False,
               "linear_feasibility":"verified", "minimum_constraint_margin":float(margins(fit.x).min()),
               "binding_stock_bounds":int(np.sum((w-lo<1e-7)|(hi-w<1e-7))),
               "estimated_linear_cost":float(vectors["linear_cost"]@abs(w-old)),
               "estimated_quadratic_cost":float(vectors["quadratic_cost"]@((w-old)**2))}
