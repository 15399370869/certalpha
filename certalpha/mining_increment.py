"""Development-only four-arm increment inference. No admission or holdout access."""
import numpy as np
import pandas as pd

from .prescreen import daily_rank_ic
from .statistical_validation import hac_mean, InferencePolicy
from .validation_study_metrics import paired_execution, paired_scores


def arms(base, candidate, substitute, members):
    original = paired_scores(base, base[0], members)['baseline']
    observed = members.eq(True) & np.isfinite(substitute) & np.isfinite(candidate)
    paired = paired_scores(base, candidate, observed)
    alt = paired_scores(base, substitute, observed)['augmented']
    return dict(**paired, original=original, substitute=alt)


def bound(values, policy, floor=0.0):
    x = np.asarray(values, dtype=float)
    stats = hac_mean(x, direction=1, policy=policy, null_mean=floor)
    if 'ci_lower' not in stats:
        if np.isfinite(x).sum() >= policy.min_obs and np.nanstd(x) == 0:
            value = float(np.nanmean(x))
            return dict(mean=value, lower=value, upper=value, n=int(np.isfinite(x).sum()),
                        decision='无变化' if value == 0 else '证据不足', degenerate=True)
        raise ValueError(stats['reason'])
    lo, hi = stats['ci_lower'], stats['ci_upper']
    return dict(mean=stats['mean'], lower=lo, upper=hi, n=stats['n'], se=stats['se_hac'],
                decision='通过' if lo>floor else '未通过' if hi<floor else '证据不足')


def conditional(x, controls, industry, returns):
    """Daily rank residual, conditional top-bottom spread and control correlations."""
    rows, spreads, correlations = [], [], []
    for t in x.index:
        table = pd.concat([a.loc[t] for a in [x,*controls]],axis=1,ignore_index=True)
        table = table.replace([np.inf,-np.inf],np.nan).dropna().rank(pct=True)
        g = industry.loc[t].reindex(table.index).dropna()
        table = table.loc[g.index]
        y = table.iloc[:,0].to_numpy()
        z = pd.concat([table.iloc[:,1:],pd.get_dummies(g,dtype=float)],axis=1).to_numpy()
        if len(y) < max(30, z.shape[1]+10):
            raise ValueError('条件回归样本不足')
        fit, _, rank, _ = np.linalg.lstsq(z, y, rcond=None)
        if rank < z.shape[1]:
            raise ValueError('控制变量共线，需复核')
        residual = y-z@fit
        if residual.std()<1e-9:
            raise ValueError('候选可由已有暴露完全解释')
        rows.append(pd.Series(residual, index=g.index, name=t))
        correlations.append(table.iloc[:,1:].corrwith(table.iloc[:,0]).to_numpy())
        # Sort within five baseline buckets, without conditioning on future labels.
        bucket = np.ceil(5*table.iloc[:,1]).clip(upper=5)
        inside = table.iloc[:,0].groupby(bucket).rank(pct=True)
        r = returns.loc[t].reindex(g.index)
        spreads.append(r[inside>.8].groupby(bucket).mean().sub(
            r[inside<=.2].groupby(bucket).mean()).mean())
    residual_ic = daily_rank_ic(pd.DataFrame(rows).reindex_like(x), returns).reindex(x.index)
    return residual_ic, np.asarray(spreads), np.nanmean(correlations,axis=0).tolist()


def net_series(port, start):
    j = port['trade_journal']
    equity = pd.Series([j['initial_cash_cents']]+[d['equity_cents'] for d in j['daily']],
                       index=[j['initial_date'],*j['dates']]).loc[start:]
    if equity.index.has_duplicates or not equity.index.is_monotonic_increasing or (equity<=0).any():
        raise ValueError('净值日历或金额无效')
    return equity.pct_change(fill_method=None).iloc[1:] * 10000


def signal_stats(plan,scores,candidate,controls,industry,labels):
    h = plan['horizon']
    rules = plan['increment_rules']
    policy = InferencePolicy(horizon=h, lag=rules['lag'], alpha=rules['alpha']/rules['comparisons'])
    prediction = (daily_rank_ic(scores['augmented'],labels).reindex(labels.index) -
                  daily_rank_ic(scores['baseline'],labels).reindex(labels.index))
    masked = candidate.where(scores['baseline'].notna())
    residual, spread, corr = conditional(masked, controls, industry, labels)
    return dict(correlations=corr,residual=bound(residual.iloc[:-h],policy),
                double_sort=bound(spread[:-h],policy),
                prediction=bound(prediction.iloc[:-h],policy,rules['min_rankic']))


def audit(plan, scores, ports, candidate, controls, industry, labels, *, signals=None):
    start = str(labels.index[0].date())
    h = plan['horizon']
    rules = plan['increment_rules']
    policy = InferencePolicy(horizon=h, lag=rules['lag'], alpha=rules['alpha']/rules['comparisons'])
    metrics = {}
    for key in ('original','substitute','augmented'):
        pair = paired_execution(dict(baseline=ports['baseline'],augmented=ports[key]), evaluation_start=start)
        metrics[key] = pair['augmented']
        metrics['baseline'] = pair['baseline']
    daily = {k:net_series(p,start) for k,p in ports.items()}
    b, a, original, alt = (daily[k] for k in ('augmented','baseline','original','substitute'))
    out = dict(signals or signal_stats(plan,scores,candidate,controls,industry,labels),metrics=metrics,
               net=bound(b-a,policy,rules['min_bp']), scope=bound(a-original,policy),
               total=bound(b-original,policy,rules['min_bp']), substitute=bound(b-alt,policy))
    out['daily_bp'] = {str(k):v for k,v in pd.DataFrame(daily).to_dict(orient='index').items()}
    out['common_vs_original'] = [int(scores[k].count(axis=1).min()) for k in ('baseline','original')]
    out['turnover_change'] = metrics['augmented']['turnover']-metrics['original']['turnover']
    out['drawdown_change'] = metrics['augmented']['drawdown']-metrics['original']['drawdown']
    out['risk_ok'] = (out['drawdown_change']<=rules['max_extra_drawdown'] and
                      out['turnover_change']<=rules['max_extra_turnover'])
    tests = [out[k]['decision'] for k in ('residual','double_sort','prediction','net','total','substitute')]
    out['decision'] = ('未通过' if not out['risk_ok'] or '未通过' in tests else
                       'review' if all(v=='通过' for v in tests) else '证据不足')
    return out
