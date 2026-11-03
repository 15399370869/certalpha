"""Frozen development diagnostics. Never opens or certifies a sealed holdout."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha import pku_data as data

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def save(path, obj):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)

def candidate(cfg, out):
    c = cfg['candidate']
    close, y = data.development_forward_returns(data.load_panel('train','close'), c['label_horizon'])
    families = data.load_feature_manifest()['families']
    names = sorted(n for v in families.values() for n in v)
    family = {n:f for f,v in families.items() for n in v}
    target = y.rank(axis=1)
    ic, coverage = {}, {}
    for i,n in enumerate(names):
        x = data.load_registered_parquet(data.DATA/'features'/f'{n}.parquet').reindex_like(close)
        ic[n] = x.rank(axis=1).corrwith(target,axis=1).to_numpy()
        # Coverage inputs use only contemporaneously observed close, never future labels.
        coverage[n] = (x.notna() & close.notna()).sum(axis=1).div(close.notna().sum(axis=1)).to_numpy()
        print(f'feature {i+1}/{len(names)}',flush=True)
    rows=[]
    h,past,future = c['label_horizon'],c['past_sessions'],c['future_sessions']
    for episode, t in enumerate(range(past+h,len(close)-future-h,future+h)):
        for n in names:
            history=np.asarray(ic[n][t-past:t-h],float)
            history=history[np.isfinite(history)]
            outcome=np.asarray(ic[n][t:t+future],float)
            outcome=outcome[np.isfinite(outcome)]
            if len(history)<past//2 or len(outcome)<future//2: continue
            direction=1.0 if history.mean()>=0 else -1.0
            rows.append(dict(episode=episode,candidate=n,family=family[n],decision_pos=t,
                label_end_pos=t+future-1+h,decision_date=str(close.index[t].date()),
                latest_feature_label_exit=str(close.index[t-1].date()),
                x_ic=float(abs(history.mean())),x_std=float(history.std()),
                x_coverage=float(np.nanmean(coverage[n][t-past:t])),direction=direction,
                future_signed_ic=float(direction*outcome.mean())))
    samples=pd.DataFrame(rows)
    samples.to_parquet(out/'candidate_asof_samples.parquet',index=False)
    features=['x_ic','x_std','x_coverage']
    evaluations=[]; predictions=[]
    for episode in sorted(samples.episode.unique()):
        current=samples[samples.episode==episode]
        t=int(current.decision_pos.iloc[0])
        for fam in sorted(families):
            train=samples[(samples.label_end_pos<t)&(samples.family!=fam)]
            valid=current[current.family==fam]
            if len(train)<c['minimum_training_rows'] or valid.empty: continue
            a=train[features].to_numpy(); b=valid[features].to_numpy()
            mean=a.mean(0); std=a.std(0); std[std==0]=1
            a=np.column_stack([(a-mean)/std,np.ones(len(a))])
            b=np.column_stack([(b-mean)/std,np.ones(len(b))])
            penalty=np.eye(a.shape[1])*c['alpha']; penalty[-1,-1]=0
            beta=np.linalg.solve(a.T@a+penalty,a.T@train.future_signed_ic.to_numpy())
            pred=b@beta
            chosen=int(np.argmax(pred)); heuristic=int(np.argmax(valid.x_ic.to_numpy()))
            passed=(valid.future_signed_ic.to_numpy()>=c['acceptance_signed_ic']).astype(float)
            evaluations.append(dict(episode=int(episode),family=fam,model=float(passed[chosen]),
                random=float(passed.mean()),heuristic=float(passed[heuristic]),
                selected=str(valid.candidate.iloc[chosen]),n_train=len(train),n_candidates=len(valid),
                max_train_label_end=int(train.label_end_pos.max()),decision_pos=t))
            predictions.extend(dict(episode=int(episode),candidate=n,prediction=float(v)) for n,v in zip(valid.candidate,pred))
    ev=pd.DataFrame(evaluations)
    if ev.empty: raise RuntimeError('insufficient chronological training episodes')
    ev.to_parquet(out/'candidate_comparisons.parquet',index=False)
    pd.DataFrame(predictions).to_parquet(out/'candidate_predictions.parquet',index=False)
    grouped=ev.groupby('episode')[['model','random','heuristic']].mean()
    rng=np.random.default_rng(c['bootstrap_seed']); n=len(grouped)
    boot=[]
    for _ in range(c['bootstrap_repetitions']):
        starts=rng.integers(0,n,size=(n+1)//2)
        indices=np.concatenate([(np.arange(2)+s)%n for s in starts])[:n]
        v=grouped.iloc[indices].mean()
        boot.append([v['model']-v['random'],v['model']-v['heuristic']])
    lower=np.quantile(np.asarray(boot),0.025,axis=0)
    return dict(status='DEVELOPMENT_DIAGNOSTIC_COMPLETE',independent_efficacy_claim=False,
        n_episodes=n,n_candidate_rows=len(samples),n_family_evaluations=len(ev),
        mean_acceptance=grouped.mean().to_dict(),uplift_lower_bounds=lower.tolist(),
        diagnostic_pass=bool(n>=8 and np.all(lower>0)),
        limits=['previously inspected market history','family grouping does not certify behavioral deduplication','no formal power calculation','pass label is signed IC only, not cost-adjusted efficacy'])

def portfolio(cfg,out):
    from certalpha.pit_data import get_panel,get_corporate_actions
    from certalpha.portfolio_execution import REQUIRED_FIELDS,run_portfolio_execution
    c=cfg['portfolio']; base=ROOT/c['prediction_run']
    manifest=json.loads((base/'execution_manifest.json').read_text())
    registered={v['rel']:v['sha256'] for v in manifest['artifacts']}
    panels=[]
    for name in manifest['outer_split_ids']:
        rel=f'predictions/{name}.npz'; path=base/rel
        if sha(path)!=registered[rel]: raise RuntimeError('prediction hash mismatch')
        with np.load(path,allow_pickle=False) as x:
            panels.append(pd.DataFrame(x['predictions'],index=pd.to_datetime(x['dates']),columns=x['codes'].astype(str)))
    scores=pd.concat(panels).sort_index()
    if scores.index.has_duplicates: raise RuntimeError('overlapping outer predictions')
    print('loading PIT execution fields',flush=True)
    pit=get_panel(fields=sorted(REQUIRED_FIELDS|{'limit_status_known'}),universe=c['universe'],
        start=str(scores.index.min().date()),end=str(scores.index.max().date()),asof_rule='after_close',
        adjustment='csmar_total_return',availability_lag=0)
    prices=pit.field('close')
    missing=sorted(set(scores.columns)-set(prices.columns))
    extra=sorted(set(prices.columns)-set(scores.columns))
    finite_missing=int(np.isfinite(scores[missing].to_numpy()).sum()) if missing else 0
    save(out/'universe_alignment.json',dict(prediction_columns=len(scores.columns),pit_columns=len(prices.columns),
        missing_columns=missing,extra_columns=extra,finite_predictions_in_missing_columns=finite_missing,
        rule='only all-NaN prediction columns may be removed; all finite predictions must have execution data'))
    if extra or finite_missing:
        raise RuntimeError(f'universe mismatch affecting predictions: extra={len(extra)}, finite missing={finite_missing}')
    scores=scores.reindex(columns=prices.columns)
    actions=get_corporate_actions(codes=pit.bundle.codes,start=str(scores.index.min().date()),end=str(scores.index.max().date()))
    print('executing frozen portfolio',flush=True)
    result=run_portfolio_execution(scores,pit.data,corporate_actions=actions['rows'],
        top_n=c['top_n'],rebalance_days=c['rebalance_days'],capital_cny=c['capital_cny'],
        participation_rate=c['participation_rate'],protocol_ref=c['protocol_ref'])
    save(out/'ridge_portfolio.json',dict(configuration=c,pit_metadata=pit.metadata,result=result))
    return dict(status='COMPUTED',summary=result['summary'],independent_confirmation=False)

def pit_check(cfg,out):
    from certalpha.pit_data import get_panel
    from certalpha.portfolio_execution import REQUIRED_FIELDS
    c=cfg['pit']; fields=sorted(REQUIRED_FIELDS|{'limit_status_known'})
    def load(end):
        return get_panel(fields=fields,universe=c['universe'],start=c['start'],end=end,
            asof_rule=c['asof_rule'],adjustment=c['adjustment'],availability_lag=0)
    full=load(c['full_end']); checks=[]
    for cutoff in c['cutoffs']:
        short=load(cutoff)
        for name in fields:
            a=full.field(name).loc[:cutoff]; b=short.field(name)
            common=a.columns.intersection(b.columns)
            av=a.reindex(index=b.index,columns=common); bv=b[common]
            equal=(av.eq(bv)|(av.isna()&bv.isna())).fillna(False).to_numpy(dtype=bool)
            checks.append(dict(cutoff=cutoff,field=name,same_columns=set(a.columns)==set(b.columns),
                same_dates=a.index.equals(b.index),mismatched_cells=int((~equal).sum()),common_columns=len(common)))
    save(out/'pit_prefix_checks.json',checks)
    return dict(status='SCOPED_CHECK_COMPLETE',checks=len(checks),
        all_checked_prefixes_equal=all(x['same_columns'] and x['same_dates'] and not x['mismatched_cells'] for x in checks),
        known_limits=full.metadata.get('known_limits'),complete_pit_claim=False)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=['candidate','portfolio','pit']); ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=False)
    protocol=ROOT/'profiles/pku_certalpha/ordered_validation_v1.json'
    cfg=json.loads(protocol.read_text(encoding='utf-8'))
    bindings=dict(protocol_sha256=sha(protocol),runner_sha256=sha(__file__),data_manifest_sha256=data.batch_data_manifest_hash())
    save(args.out/'frozen_before_execution.json',dict(bindings=bindings,protocol=cfg))
    try:
        result={'candidate':candidate,'portfolio':portfolio,'pit':pit_check}[args.stage](cfg,args.out)
    except Exception as exc:
        save(args.out/'result.json',dict(status='BLOCKED',error=f'{type(exc).__name__}: {exc}',bindings=bindings))
        raise
    save(args.out/'result.json',dict(result=result,bindings=bindings))
    print(json.dumps(result,ensure_ascii=False,default=str),flush=True)

if __name__=='__main__': main()
