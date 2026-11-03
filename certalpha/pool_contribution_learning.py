"""Small, auditable research navigator. No forward data or promotion authority."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from .pool_conditioned import digest


@dataclass(frozen=True)
class LearningPolicy:
    min_examples: int = 100
    min_pool_versions: int = 10
    min_families: int = 4
    min_time_blocks: int = 3
    ridge_alpha: float = 10.


def training_readiness(rows, policy=None):
    p=policy or LearningPolicy()
    if any(isinstance(getattr(p,k),bool) or not isinstance(getattr(p,k),int) or getattr(p,k)<1
           for k in ['min_examples','min_pool_versions','min_families','min_time_blocks']):
        raise ValueError('invalid learning coverage policy')
    needed={'example_id','pool_hash','family','time_block','feature_asof','reward_start',
            'label_available','evidence_track','features','target'}
    blockers=[]
    if any(not needed<=set(r) for r in rows):
        return {'status':'CONDITION_INSUFFICIENT','blockers':['incomplete example provenance']}
    if any(r['evidence_track']!='development' for r in rows):
        return {'status':'CONDITION_INSUFFICIENT','blockers':['evaluation-track data prohibited']}
    if len({r['example_id'] for r in rows})!=len(rows): blockers.append('duplicate examples')
    if any(pd.Timestamp(r['feature_asof'])>=pd.Timestamp(r['reward_start'])
           or pd.Timestamp(r['label_available'])<pd.Timestamp(r['reward_start']) for r in rows):
        blockers.append('features contain outcome-period information or invalid maturity')
    # Composite action labels must not create artificial new economic families.
    families={f for r in rows for f in r['family'].split('+') if f}
    counts={'examples':len(rows),'pools':len({r['pool_hash'] for r in rows}),
            'families':len(families),'time_blocks':len({r['time_block'] for r in rows})}
    for key,minimum in [('examples',p.min_examples),('pools',p.min_pool_versions),
                         ('families',p.min_families),('time_blocks',p.min_time_blocks)]:
        if counts[key]<minimum: blockers.append(f'{key}<{minimum}')
    return {'status':'READY_FOR_DEVELOPMENT_FIT' if not blockers else 'CONDITION_INSUFFICIENT',
            'counts':counts,'blockers':blockers,'policy':asdict(p),
            'boundary':'engineering minimum only; not proof of statistical sufficiency'}


def fit_navigator(rows, *, cutoff, withheld_families, feature_names, policy=None):
    """Strict time + family exclusion. This is a ridge surrogate, not an RL agent."""
    p=policy or LearningPolicy()
    if not withheld_families or not feature_names or len(feature_names)!=len(set(feature_names)):
        raise ValueError('explicit held-out families and unique feature names required')
    selected=[r for r in rows if pd.Timestamp(r['label_available'])<pd.Timestamp(cutoff)
              and not set(r['family'].split('+')) & set(withheld_families)]
    ready=training_readiness(selected,p)
    if ready['status']!='READY_FOR_DEVELOPMENT_FIT': return ready
    if any(set(r['features'])!=set(feature_names) for r in selected):
        raise ValueError('unfrozen feature schema')
    x=np.array([[r['features'][k] for k in feature_names] for r in selected],float)
    y=np.array([r['target'] for r in selected],float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('missing data cannot be silently imputed in the navigator')
    center=x.mean(axis=0);scale=x.std(axis=0);scale[scale<1e-12]=1
    z=(x-center)/scale;intercept=float(y.mean())
    if not np.isfinite(p.ridge_alpha) or p.ridge_alpha<=0: raise ValueError('invalid alpha')
    coef=np.linalg.solve(z.T@z+p.ridge_alpha*np.eye(z.shape[1]),z.T@(y-intercept))
    model={'status':'RESEARCH_NAVIGATOR_ONLY','schema':'pool-contribution-navigator@1.0.1',
           'cutoff':cutoff,'withheld_families':sorted(withheld_families),'features':list(feature_names),
           'center':center.tolist(),'scale':scale.tolist(),'coefficients':coef.tolist(),'intercept':intercept,
           'training_examples':sorted(r['example_id'] for r in selected),
           'uncertainty':'not calibrated; scores only prioritize actual evaluation',
           'policy':asdict(p),'release_allowed':False}
    return dict(model,model_hash=digest(model))


def predict_priority(model, features):
    if model.get('model_hash')!=digest({k:v for k,v in model.items() if k!='model_hash'}):
        raise ValueError('navigator identity drift')
    if set(features)!=set(model['features']): raise ValueError('feature identity mismatch')
    x=np.array([features[k] for k in model['features']],float)
    if not np.isfinite(x).all(): raise ValueError('undefined navigator input')
    return float(((x-model['center'])/model['scale'])@np.array(model['coefficients'])+model['intercept'])
