"""Causal D2 input assembly. Market data never imply admission or membership."""
from __future__ import annotations
import ast
import numpy as np
import pandas as pd
from certalpha.public_factor_values import PublicFactorEvaluator
from certalpha.orchestrator import compile_expression
from certalpha.pku_factor_runtime import FactorSpec
from certalpha import d2_factor_learning as learn

FIELDS = ('open', 'high', 'low', 'close', 'volume', 'amount')


def history_requirement(manifest, buffer_sessions=20, *, strict=False):
    """Conservative nested lookback, including shift + rolling combinations."""
    shifts={'Ref','delay','ts_delta'}
    rolling={'Mean','Std','Sum','Max','Min','Quantile','Rank','Corr','IdxMax','IdxMin','Slope','Rsquare','Resi',
             'ts_mean','ts_std','ts_sum','ts_max','ts_min','ts_rank','corr','covariance','ts_argmax','ts_argmin'}
    pointwise={'Abs','Log','Greater','Less','rank','abs','sign','clip'}
    def depth(node):
        children=[depth(c) for c in ast.iter_child_nodes(node)]
        base=max(children,default=1)
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
            name=node.func.id
            if strict and name not in shifts | rolling | pointwise:
                raise ValueError('history requirement is undefined for '+name)
            if name in shifts|rolling:
                position=2 if name in {'Corr','corr','covariance'} else 1
                if len(node.args)<=position or not isinstance(node.args[position],ast.Constant):raise ValueError('nonconstant lookback')
                window=node.args[position].value
                if not isinstance(window,int) or window<=0:raise ValueError('invalid lookback')
                return base+window-(0 if name in shifts else 1)
        return base
    per_feature={e['feature_id']:depth(ast.parse(e['expression'].replace('$',''),mode='eval')) for e in manifest['features']}
    required=max(per_feature.values())
    return dict(formula_sessions=required,buffer_sessions=buffer_sessions,warmup_sessions=required+buffer_sessions,per_feature=per_feature)


def assemble(raw, eligibility, manifest, dates, stocks, progress=None):
    """Retain the frozen 240-name context; caller supplies verified PIT eligibility.

    Public factors are ranked within this context before the model-pool rank.
    This reduction must pass frozen historical parity; it is not assumed valid
    for arbitrary future formulas with cross-sectional operators.
    States deliberately begin at dates[0], matching the training adapter.
    """
    dates = pd.DatetimeIndex(dates)
    if dates.empty or not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError('invalid decision dates')
    if len(stocks) != len(set(stocks)):
        raise ValueError('duplicate stocks')
    frames = {}
    for field in FIELDS:
        frame = raw[field]
        if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
            raise ValueError('invalid raw date index')
        if set(stocks) - set(frame.columns) or not dates.isin(frame.index).all():
            raise ValueError('missing raw axes')
        frames[field] = frame.loc[:dates[-1], stocks].astype(float)
    index = frames['close'].index
    if any(not f.index.equals(index) for f in frames.values()):
        raise ValueError('unaligned raw fields')
    eligible = eligibility.loc[index, stocks]
    if eligible.isna().any().any() or not all(t == bool for t in eligible.dtypes):
        raise ValueError('eligibility must be explicit boolean, never inferred by filling')
    ids = [e['feature_id'] for e in manifest['features']]
    if ids != manifest['feature_contract']['feature_ids'] or len(ids) != len(set(ids)):
        raise ValueError('feature order mismatch')
    evaluator = PublicFactorEvaluator(frames)
    panel = pd.concat(frames, axis=1); panel.columns.names = ['field', 'code']
    features = []
    for j, entry in enumerate(manifest['features']):
        if j < manifest['public_count']:
            values = evaluator.evaluate(entry['expression']).where(eligible)
            values = values.rank(axis=1, pct=True, method='average') * 2 - 1
        else:
            values = compile_expression(FactorSpec(entry['expression']), panel)(panel)
        if not values.index.equals(index) or list(values.columns) != list(stocks):
            raise ValueError('factor axes mismatch: ' + entry['feature_id'])
        features.append(values.loc[dates].to_numpy(np.float32))
        if progress and j % 50 == 0: progress(j, len(ids))
    em = eligible.loc[dates].to_numpy(bool)
    x = np.stack(features, axis=-1); x[~em] = np.nan
    close = frames['close'].loc[dates]
    mr = close.pct_change(fill_method=None).where(eligible.loc[dates]).mean(axis=1)
    states = np.stack([mr.rolling(20, min_periods=5).mean()*100,
                       mr.rolling(20, min_periods=5).std()*100,
                       (close.pct_change(20, fill_method=None)>0).where(eligible.loc[dates]).mean(axis=1),
                       em.mean(axis=1)], axis=1)
    return dict(x=x, eligible=em, states=np.nan_to_num(states).astype(np.float32),
                dates=dates.strftime('%Y-%m-%d').to_numpy(dtype='U10'), stocks=np.array(stocks, dtype='U16'))


def model_inputs(pack, model, manifest):
    if model['code_sha256'] != learn.model_digest():
        raise ValueError('frozen model implementation changed')
    if model['feature_contract_sha256'] != manifest['feature_contract_sha256'] or model['feature_ids'] != manifest['feature_contract']['feature_ids']:
        raise ValueError('frozen feature contract mismatch')
    columns = [list(pack['stocks']).index(c) for c in model['stocks']]
    x = pack['x'][:, columns].copy()
    for j in range(x.shape[-1]): x[:, :, j] = learn.rank_panel(x[:, :, j])
    return x, pack['eligible'][:, columns], pack['states']


def predict_calendar_day(pack, model, manifest, day, sessions):
    """Continue the ORIGINAL policy episode grid using a bound session calendar.

    Stateless expert predictions need only the current episode, not all past
    episodes. States must already be built with the training context and enough
    preceding sessions. Caller owns source/calendar admission.
    """
    sessions=list(sessions); dates=list(pack['dates'])
    if len(sessions)!=len(set(sessions)) or sessions!=sorted(sessions):
        raise ValueError('invalid policy session calendar')
    anchor=sessions.index(model['outer_start']);end=sessions.index(day)
    if end<anchor:raise ValueError('day precedes policy anchor')
    period=model['config']['episode_sessions']
    start=anchor+(end-anchor)//period*period
    episode=sessions[start:end+1]
    positions=[dates.index(d) for d in episode]
    if positions!=list(range(positions[0],positions[-1]+1)):
        raise ValueError('incomplete policy episode')
    prefix={k:pack[k][positions] for k in ('x','eligible','states')};prefix['stocks']=pack['stocks']
    x,e,s=model_inputs(prefix,model,manifest)
    predictions,decisions=learn.predict_fold(model,x,e,s)
    return dict(scores={name:values[-1] for name,values in predictions.items()},
                policy_episode_start=episode[0],decision=decisions[-1])
