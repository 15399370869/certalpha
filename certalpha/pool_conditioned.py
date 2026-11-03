"""Pool-conditional research observations; no acceptance or production authority.

An observation belongs to (before-pool, after-pool, protocol, data, calendar).
Never pool overlapping folds, remove bad dates, or reward an unavailable run.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

VERSION = 'pool-conditioned-research@1.0.1'


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                             allow_nan=False, ensure_ascii=False).encode()).hexdigest()


def frame_hash(frame):
    # The payload includes identities and dtypes; hash_pandas_object alone does not.
    return digest({'index': list(map(str, frame.index)), 'columns': list(map(str, frame.columns)),
                   'dtypes': list(map(str, frame.dtypes)),
                   'values': sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()})


def freeze_pool(members, *, protocol_hash, data_hash, code_hash, eligibility_hash,
                interval, model_rule='equal_signed_normalized_outputs', evidence_track='development'):
    if evidence_track != 'development':
        raise ValueError('this exploration API cannot grant independent/forward evidence')
    required = {'candidate_id', 'expression', 'direction', 'output_hash', 'family'}
    rows = []
    for item in members:
        if not required <= set(item) or item['direction'] not in (-1, 1):
            raise ValueError('incomplete member or invalid fixed direction')
        row = {k: item[k] for k in sorted(required)}
        if any(not row[k] for k in required):
            raise ValueError('empty member identity')
        if not isinstance(row['output_hash'],str) or len(row['output_hash'])!=64:
            raise ValueError('invalid output fingerprint')
        rows.append(row)
    if not rows or len({x['candidate_id'] for x in rows}) != len(rows):
        raise ValueError('pool must have nonempty unique members')
    if len({(x['expression'], x['direction']) for x in rows}) != len(rows):
        raise ValueError('exact formula aliases cannot inflate a pool')
    if not all(isinstance(h, str) and len(h) == 64 for h in
               [protocol_hash, data_hash, code_hash, eligibility_hash]):
        raise ValueError('complete binding hashes required')
    if len(interval) != 2 or pd.Timestamp(interval[0]) > pd.Timestamp(interval[1]):
        raise ValueError('invalid pool interval')
    body = {'schema': VERSION, 'members': sorted(rows, key=lambda x: x['candidate_id']),
            'protocol_hash': protocol_hash, 'data_hash': data_hash, 'code_hash': code_hash,
            'eligibility_hash': eligibility_hash, 'interval': list(interval),
            'model_rule': model_rule, 'evidence_track': 'development', 'status': 'RESEARCH_ONLY'}
    return dict(body, pool_hash=digest(body))


def validate_pool(pool):
    if pool.get('pool_hash') != digest({k: v for k, v in pool.items() if k != 'pool_hash'}):
        raise ValueError('pool hash mismatch')
    again = freeze_pool(pool['members'], **{k: pool[k] for k in
                        ['protocol_hash', 'data_hash', 'code_hash', 'eligibility_hash',
                         'interval', 'model_rule', 'evidence_track']})
    if again != pool:
        raise ValueError('unsupported pool identity')


def paired_pools(before, after):
    validate_pool(before); validate_pool(after)
    for key in ['protocol_hash', 'data_hash', 'code_hash', 'eligibility_hash', 'interval', 'model_rule']:
        if before[key] != after[key]:
            raise ValueError('unfair paired comparison: ' + key)
    b = {x['candidate_id']: x for x in before['members']}
    a = {x['candidate_id']: x for x in after['members']}
    if any(b[k] != a[k] for k in set(b) & set(a)):
        raise ValueError('shared member semantics changed')
    added, removed = sorted(set(a)-set(b)), sorted(set(b)-set(a))
    if len(added) > 1 or len(removed) > 1:
        raise ValueError('v1 supports at most one add and one removal')
    kind = 'replace' if added and removed else 'add' if added else 'remove' if removed else 'stop'
    return {'kind': kind, 'added': added, 'removed': removed,
            'before': before['pool_hash'], 'after': after['pool_hash']}


@dataclass(frozen=True)
class RewardPolicy:
    block_length: int = 5
    bootstrap_draws: int = 1000
    seed: int = 20261030
    min_days_per_fold: int = 20
    min_folds: int = 3
    kappa: float = 1.645
    min_positive_fold_share: float = 2/3
    max_added_missing_share: float = 0.0
    duplicate_similarity: float = 0.995

    def validate(self):
        for k in ['block_length', 'bootstrap_draws', 'seed', 'min_days_per_fold', 'min_folds']:
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError('invalid integer policy: '+k)
        if self.bootstrap_draws < 100 or self.min_days_per_fold < 3*self.block_length:
            raise ValueError('insufficient bootstrap design')
        if not np.isfinite(self.kappa) or self.kappa < 0:
            raise ValueError('invalid kappa')
        if not 0 < self.min_positive_fold_share <= 1 or not 0 <= self.max_added_missing_share <= 1:
            raise ValueError('invalid coverage/fold rule')
        if not 0 < self.duplicate_similarity <= 1:
            raise ValueError('invalid similarity rule')


def _returns(series, dates):
    if not isinstance(series, pd.Series) or not series.index.equals(dates):
        raise ValueError('exact frozen return dates required; no intersection/dropna')
    x = series.to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x <= -1).any():
        raise ValueError('missing, infinite or bankrupt returns')
    return x


def _compound(x):
    return float(np.expm1(np.log1p(x).sum()))


def paired_reward(before_pool, after_pool, folds, *, expected_dates, policy=None,
                  added_missing_share=0.0, novelty=None, technical_failures=None):
    """Each fold has exact dates plus base/stress before/after daily net returns.

    Resample the SAME blocks in all four legs, within each fold only. The scalar
    search utility is mean fold compound-return increment. Overall compound
    increment is separately reported; neither is independent confirmation.
    """
    p = policy or RewardPolicy(); p.validate()
    action = paired_pools(before_pool, after_pool)
    identity = {'schema': VERSION, 'action': action, 'policy': asdict(p),
                'dates': {str(k): list(map(str, v)) for k, v in expected_dates.items()}}
    insufficient = lambda reason: dict(identity, status='CONDITION_INSUFFICIENT', reason=reason,
                                      reward_vector=None, independent_evidence=False)
    if technical_failures:
        return insufficient({'technical_failures': technical_failures})
    if not set(folds) == set(expected_dates) or len(folds) < p.min_folds:
        return insufficient('complete frozen folds required')
    if not np.isfinite(added_missing_share) or not 0 <= added_missing_share <= 1:
        return insufficient('invalid missingness provenance')
    if added_missing_share > p.max_added_missing_share:
        return insufficient('new missing outputs violate fixed eligibility')
    if novelty is not None and (not np.isfinite(novelty) or not 0 <= novelty <= 1):
        return insufficient('undefined novelty cannot count as diversity')
    rows=[]; boot=[]; all_values=[]; previous=None; raw_hashes={}
    rng = np.random.default_rng(p.seed)
    keys = ['base_before', 'base_after', 'stress_before', 'stress_after']
    try:
        for fid in expected_dates:  # frozen chronological order, never lexical sort of fold ids
            dates = pd.DatetimeIndex(expected_dates[fid])
            if dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing:
                raise ValueError('invalid/duplicate fold dates')
            if len(dates) < p.min_days_per_fold or (previous is not None and dates[0] <= previous):
                raise ValueError('short, overlapping or nonchronological folds')
            if dates[0]<pd.Timestamp(before_pool['interval'][0]) or dates[-1]>pd.Timestamp(before_pool['interval'][1]):
                raise ValueError('fold outside frozen pool interval')
            previous=dates[-1]
            if set(folds[fid]) != set(keys):
                raise ValueError('all base and stress legs required')
            vals=np.stack([_returns(folds[fid][k],dates) for k in keys],axis=1)
            all_values.append(vals)
            raw_hashes[str(fid)]=frame_hash(pd.DataFrame(vals,index=dates,columns=keys))
            means=[_compound(vals[:,i]) for i in range(4)]
            rows.append({'fold_id':str(fid),'n_days':len(dates),'start':str(dates[0].date()),
                         'end':str(dates[-1].date()), **dict(zip(keys,means)),
                         'delta_u':means[1]-means[0], 'stress_delta_u':means[3]-means[2]})
            n=len(dates); b=p.block_length
            starts=rng.integers(0,n-b+1,size=(p.bootstrap_draws,(n+b-1)//b))
            idx=(starts[:,:,None]+np.arange(b)).reshape(p.bootstrap_draws,-1)[:,:n]
            samples=np.expm1(np.log1p(vals[idx]).sum(axis=1))
            boot.append(np.column_stack([samples[:,1]-samples[:,0],samples[:,3]-samples[:,2]]))
    except (ValueError, TypeError) as e:
        return insufficient(str(e))
    deltas=np.array([r['delta_u'] for r in rows]); stress=np.array([r['stress_delta_u'] for r in rows])
    estimates=np.mean(boot,axis=0); se=float(estimates[:,0].std(ddof=1))
    mean=float(deltas.mean()); lcb=mean-p.kappa*se
    combined=np.concatenate(all_values); totals=[_compound(combined[:,i]) for i in range(4)]
    fails=[]
    if action['kind']=='stop': fails.append('no_change_action')
    if lcb<=0: fails.append('nonpositive_development_lcb')
    if np.mean(deltas>0)+1e-12<p.min_positive_fold_share: fails.append('fold_consistency')
    if stress.min()<=0: fails.append('stress_increment')
    if totals[1]<=0 or totals[3]<=0: fails.append('absolute_net_or_stress_net')
    if np.max(np.abs(combined[:,1]-combined[:,0]))<=1e-14:
        fails.append('no_realized_contribution')
    if action['added'] and novelty is None: fails.append('novelty_evidence_missing')
    if action['added'] and novelty is not None and novelty<=1-p.duplicate_similarity:
        fails.append('highly_redundant_output')
    # Do not penalize cost twice: all returns above already include protocol fees.
    vec={'net_increment_lcb':lcb,'worst_fold_increment':float(deltas.min()),
         'worst_stress_increment':float(stress.min()),'novelty':novelty}
    result=dict(identity,status='COMPUTED',folds=rows,raw_return_hashes=raw_hashes,
                mean_fold_delta_u=mean,paired_bootstrap_se=se,
                descriptive_bootstrap_95ci=np.quantile(estimates[:,0],[.025,.975]).tolist(),
                whole_period_delta_u=totals[1]-totals[0],whole_period_stress_delta_u=totals[3]-totals[2],
                after_net_return=totals[1],after_stress_net_return=totals[3],
                reward_vector=vec,failed_rules=fails,
                search_status='RESEARCH_SHORTLIST' if not fails else 'RESEARCH_NOT_SHORTLISTED',
                independent_evidence=False,formal_acceptance=False,
                uncertainty_scope='descriptive development estimate; no correction for adaptive search',
                added_missing_share=added_missing_share)
    result['observation_hash']=digest(result)
    return result


def pool_state(outputs, member_ids, *, asof, min_stocks=20):
    """Numerical state without labels; unavailable correlations stay unavailable."""
    ids=sorted(member_ids)
    if not ids or len(ids)!=len(set(ids)) or not set(ids)<=set(outputs):
        raise ValueError('invalid state members')
    frames={k:outputs[k].loc[:asof] for k in ids}; first=frames[ids[0]]
    if first.empty or first.index.has_duplicates or first.columns.has_duplicates or not first.index.is_monotonic_increasing:
        raise ValueError('empty/duplicate state data')
    if any(not f.index.equals(first.index) or not f.columns.equals(first.columns) for f in frames.values()):
        raise ValueError('state alignment')
    pairs=[]
    for i,a in enumerate(ids):
        for b in ids[i+1:]:
            x,y=frames[a],frames[b]; valid=np.isfinite(x)&np.isfinite(y)
            ar=x.where(valid).rank(axis=1);br=y.where(valid).rank(axis=1)
            corr=ar.corrwith(br,axis=1).where(valid.sum(axis=1)>=min_stocks).dropna()
            pairs.append({'left':a,'right':b,'valid_days':len(corr),
                          'mean_abs_rank_corr':float(corr.abs().mean()) if len(corr) else None})
    valid=[x['mean_abs_rank_corr'] for x in pairs if x['mean_abs_rank_corr'] is not None]
    return {'members':ids,'asof':str(pd.Timestamp(asof).date()),'n_days':len(first),
            'mean_pair_similarity':float(np.mean(valid)) if valid else None,
            'pairs':pairs,'missing_share':{k:float(1-np.isfinite(v).to_numpy().mean()) for k,v in frames.items()},
            'state_hash':digest({k:frame_hash(v) for k,v in frames.items()})}


def candidate_novelty(outputs, member_ids, candidate_id, *, asof, min_day_share=.8):
    state=pool_state(outputs,list(member_ids)+[candidate_id],asof=asof)
    pairs=[r for r in state['pairs'] if candidate_id in (r['left'],r['right'])]
    if len(pairs)!=len(member_ids) or any(r['valid_days']<state['n_days']*min_day_share
                                          or r['mean_abs_rank_corr'] is None for r in pairs):
        return None
    return float(1-max(r['mean_abs_rank_corr'] for r in pairs))


def pareto_front(records, *, keys=('net_increment_lcb','worst_fold_increment','worst_stress_increment')):
    """Within-context frontier. Never compare rewards across pools or protocols."""
    if not records: return []
    contexts={(r['action']['before'],digest(r['policy']),digest(r['dates'])) for r in records}
    if len(contexts)!=1: raise ValueError('Pareto ranking requires one pool/protocol/date context')
    valid=[r for r in records if r.get('status')=='COMPUTED'
           and all(r['reward_vector'].get(k) is not None and np.isfinite(r['reward_vector'][k]) for k in keys)]
    result=[]
    for a in valid:
        x=np.array([a['reward_vector'][k] for k in keys])
        dominated=any(np.all(np.array([b['reward_vector'][k] for k in keys])>=x)
                      and np.any(np.array([b['reward_vector'][k] for k in keys])>x) for b in valid)
        if not dominated: result.append(a['observation_hash'])
    return sorted(set(result))


class ObservationStore:
    """Append-only observations with content identities; aliases do not inflate n."""
    def __init__(self,path):
        self.path=Path(path); self.path.parent.mkdir(parents=True,exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS observations (id TEXT PRIMARY KEY, payload TEXT NOT NULL)')

    def append(self, record):
        body={k:v for k,v in record.items() if k!='observation_hash'}
        if record.get('observation_hash')!=digest(body) or record.get('independent_evidence') is not False:
            raise ValueError('invalid research observation')
        with sqlite3.connect(self.path) as db:
            encoded=json.dumps(record,sort_keys=True,allow_nan=False)
            row=db.execute('SELECT payload FROM observations WHERE id=?',(record['observation_hash'],)).fetchone()
            if row and row[0]!=encoded: raise ValueError('observation collision')
            db.execute('INSERT OR IGNORE INTO observations VALUES (?,?)',(record['observation_hash'],encoded))

    def read(self):
        with sqlite3.connect(self.path) as db:
            result=[json.loads(r[0]) for r in db.execute('SELECT payload FROM observations ORDER BY id')]
        for r in result:
            if digest({k:v for k,v in r.items() if k!='observation_hash'})!=r['observation_hash']:
                raise ValueError('observation database altered')
        return result
