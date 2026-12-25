"""Prospective tsfresh evaluation with repeatable preflight and exact-input recovery.

Default invocation only checks readiness. --execute may claim the shared slot
only after maturity, environment, source and immutable-input checks succeed.
--recover resumes the same attempt and cannot select new inputs or models.
"""
from __future__ import annotations
import argparse
from datetime import date
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__' and (ROOT/'outputs/forward_execution_release_20261025.json').is_file():
    import hashlib
    import subprocess
    pointer=json.loads((ROOT/'outputs/forward_execution_release_20261025.json').read_text(encoding='utf-8'))
    release=Path(pointer['release_root'])
    entry=release/'scripts'/Path(__file__).name
    if (hashlib.sha256((release/'snapshot_manifest.json').read_bytes()).hexdigest()!=pointer['snapshot_manifest_sha256']
            or hashlib.sha256(entry.read_bytes()).hexdigest()!=pointer['entrypoints'][Path(__file__).name]):
        raise RuntimeError('registered execution release identity mismatch')
    raise SystemExit(subprocess.call([sys.executable,str(entry),*sys.argv[1:]],cwd=release))
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from certalpha.tsfresh_abcd import build_causal_windows, extract_tsfresh_features, load_protocol
from certalpha.tsfresh_formula_dsl import compile_feature_registry, evaluate_formula
from certalpha.tsfresh_forward_contract import paired_acceptance, validate_calendar
from certalpha.tsfresh_execution_guard import (
    RUN, BUNDLE, freeze_execution_bundle, preflight, execute, read,
)
from replay_tsfresh_frozen_model import _load_bound_inputs, _predict, _transform_with_parameters


class ForwardEvidenceInsufficient(ValueError):
    """A mature evaluated sample cannot support the registered statistic."""


def _daily_rankic(prediction,target,dates):
    result=[]
    for asof,labels in dates.groupby(dates,sort=True).groups.items():
        ids=list(labels); x,y=prediction.loc[ids],target.loc[ids]
        valid=x.notna()&y.notna()&np.isfinite(x)&np.isfinite(y)
        if int(valid.sum())<20: raise ForwardEvidenceInsufficient(f'{asof}: fewer than 20 paired stocks')
        corr=x[valid].corr(y[valid],method='spearman')
        if not np.isfinite(corr): raise ForwardEvidenceInsufficient(f'{asof}: undefined daily RankIC')
        result.append((str(pd.Timestamp(asof).date()),float(corr)))
    return [x[0] for x in result],[x[1] for x in result]


def _run(bundle,snapshot,root):
    """Called only after the central ledger records input access."""
    def asset(role): return root/bundle['assets'][role]['relative']
    contract=read(asset('contract')); method=read(asset('method')); frozen=read(asset('model'))
    cfg=bundle['config']['data']; codes=bundle['codes']
    panels={field:pd.read_parquet(root/'input_snapshot'/f'{field}.parquet').loc[:,codes]
            for field in ('close','high','low','volume','amount')}
    selected_dates=pd.DatetimeIndex(snapshot['selected_dates'])
    calendar=pd.DatetimeIndex(snapshot['calendar']); eligible=pd.DatetimeIndex(snapshot['eligible_dates'])
    validate_calendar(selected_dates,eligible,verified_trading_calendar=calendar,
                      verified_eligible_dates=eligible,today=date.today())
    long,sample_map=build_causal_windows(panels,asof_dates=selected_dates,
        lookback=int(cfg['window_sessions']),minimum_observations=int(cfg['minimum_observations']))
    # Explicit snapshot asset, never the current default protocol.
    extracted=extract_tsfresh_features(long,protocol=load_protocol(asset('extraction_protocol')),n_jobs=8)
    registry=compile_feature_registry(read(asset('feature_registry')))
    if registry.registry_sha256!=frozen['raw_registry_sha256']:
        raise RuntimeError('feature registry differs from frozen model')
    if set(extracted.columns)!=set(registry.name_aliases):
        raise RuntimeError('extracted column set differs from frozen registry')
    extracted=extracted.reindex(columns=sorted(registry.name_aliases))
    sample_map=sample_map.loc[extracted.index]
    raw=_transform_with_parameters(extracted,pd.read_parquet(asset('raw_preprocessing')))
    dates=pd.Series(sample_map['asof'],index=sample_map.index)
    formulas=pd.DataFrame({f"dsl::{row['ast_hash'][:16]}":evaluate_formula(
        row['expression'],raw,dates,registry,max_depth=3,max_leaves=4)*int(row['direction'])
        for row in frozen['selected_formulas']},index=raw.index)
    formula_features=_transform_with_parameters(formulas,pd.read_parquet(asset('formula_preprocessing')))
    x=pd.concat([raw,formula_features],axis=1)
    baseline=_predict(frozen['baseline'],x); candidate=_predict(frozen['candidate'],x)
    close=panels['close']; label_panel=close.shift(-5).div(close).sub(1.0)
    target=pd.Series(label_panel.to_numpy()[
        close.index.get_indexer(pd.DatetimeIndex(sample_map['asof'])),
        close.columns.get_indexer(sample_map['security_id'].astype(str))],index=sample_map.index,dtype=float)
    def finite(v): return float(v) if np.isfinite(v) else None
    raw_samples=[{'sample_id':str(i),'asof':str(pd.Timestamp(sample_map.loc[i,'asof']).date()),
                  'security_id':str(sample_map.loc[i,'security_id']),
                  'baseline_prediction':finite(baseline.loc[i]),'candidate_prediction':finite(candidate.loc[i]),
                  'label':finite(target.loc[i])} for i in sample_map.index]
    try:
        days_b,ic_b=_daily_rankic(baseline,target,dates); days_c,ic_c=_daily_rankic(candidate,target,dates)
    except ForwardEvidenceInsufficient as exc:
        return {'status':'INSUFFICIENT','reason':str(exc),'raw_sample_predictions':raw_samples,
            'contract_sha256':contract['contract_sha256'],'execution_bundle_sha256':bundle['sha256'],
            'input_snapshot_sha256':snapshot['sha256'],
            'claim_boundary':'Mature evaluation is statistically untestable; sealed without replacing dates or models.'}
    if days_b!=days_c or days_b!=snapshot['selected_dates']:
        raise RuntimeError('paired dates differ from frozen eligible window')
    acceptance=paired_acceptance(ic_b,ic_c,method=method)
    return {'schema':'certalpha.tsfresh-prospective-forward-result/v2',
        'contract_id':contract['contract_id'],'contract_sha256':contract['contract_sha256'],
        'execution_bundle_sha256':bundle['sha256'],'input_snapshot_sha256':snapshot['sha256'],
        'frozen_model_bundle_sha256':bundle['assets']['model']['sha256'],
        'method_addendum_sha256':bundle['assets']['method']['sha256'],
        'extraction_protocol_sha256':bundle['assets']['extraction_protocol']['sha256'],
        'stock_order':codes,'forward_data_query_hash':snapshot['source_metadata']['query_hash'],
        'forward_source_manifest_anchor':snapshot['source_metadata']['source_manifest_anchor'],
        'first_126_signal_dates':days_b,'baseline_daily_rankic':ic_b,'candidate_daily_rankic':ic_c,
        'raw_sample_predictions':raw_samples,
        'acceptance':acceptance,'status':acceptance['status'],'one_logical_evaluation':True,
        'result_feedback_to_frozen_model':False,
        'claim_boundary':'Prediction-layer forward result only; no net-profit, capacity, or complete PIT claim.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--freeze-execution',action='store_true')
    mode.add_argument('--execute',action='store_true')
    p.add_argument('--recover',action='store_true')
    args=p.parse_args()
    if args.recover and not args.execute: p.error('--recover requires --execute')
    if args.freeze_execution:
        _,config,_=_load_bound_inputs(RUN)
        result=freeze_execution_bundle(config)
        result={k:result[k] for k in ('schema','sha256','contract_sha256','registered_at_utc','central_ledger_path')}
    elif args.execute: result=execute(_run,recover=args.recover)
    else: result=preflight()
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0


if __name__=='__main__': raise SystemExit(main())
