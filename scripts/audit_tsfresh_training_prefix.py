"""Real development-data probes of the active Ridge training primitives.

Deliberately PARTIAL: cached tsfresh inputs are explicit, GA candidate selection,
raw extraction and the portfolio adapter are not silently certified by this run.
No prospective labels or frozen model files are rewritten.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from run_tsfresh_stability_search import _fit_preprocessor, _transform_with_parameters, _freeze_ridge, _panel_values
from run_tsfresh_abcd_pilot import top_relevant
from certalpha.full_pipeline_lookahead import _compare_value
from certalpha.replay_io_guard import deny_external_io


def snapshot(features, samples, close, asof):
    # Clip before label creation, completeness filtering, fit and selection.
    history = close.loc[:asof]
    positions = history.index.get_indexer(pd.DatetimeIndex(samples['asof']))
    mature = (positions >= 0) & (positions + 5 < len(history))
    train_map = samples.loc[mature]
    y = _panel_values(history.shift(-5).div(history).sub(1), train_map)
    ids = y.index[y.notna() & np.isfinite(y)]
    train, state = _fit_preprocessor(features.loc[ids])
    selected = top_relevant(train, y.loc[ids], limit=250)
    model = _freeze_ridge('T_DIRECT_PREFIX_AUDIT', train[selected], y.loc[ids], 10.)
    test_ids = samples.index[samples['asof'] == asof]
    test = _transform_with_parameters(features.loc[test_ids], state)[selected]
    prediction = test.to_numpy() @ np.array(model['coefficients']) + model['intercept']
    if not len(prediction) or not np.isfinite(prediction).all():
        raise ValueError('empty/nonfinite prediction')
    return {'training_sample_ids': ids.tolist(), 'cleaned':train,
        'preprocessing_state':state, 'selected_features':selected,
        'hyperparameters':{'alpha':10., 'selection_limit':250},
        'model_state':model, 'prediction':prediction,
        'maximum_training_label_date':str(history.index[positions[mature].max()+5])}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    protocol=ROOT/'profiles/pku_certalpha/tsfresh_stability_search_v1.json'
    cfg=json.loads(protocol.read_text(encoding='utf-8'))['development_inputs']
    paths={k:ROOT/cfg[k] for k in ('feature_matrix','sample_map','label_source')}
    features=pd.read_parquet(paths['feature_matrix'])
    samples=pd.read_parquet(paths['sample_map'])
    samples['asof']=pd.to_datetime(samples['asof'])
    close=pd.read_parquet(paths['label_source'])
    if not samples.index.equals(features.index): raise ValueError('sample map mismatch')
    dates=pd.DatetimeIndex(sorted(samples['asof'].unique()))
    probes=[dates[int((len(dates)-1)*p)] for p in (.60,.75,.90)]
    sources=[Path(__file__),ROOT/'certalpha/replay_io_guard.py',
        ROOT/'scripts/run_tsfresh_stability_search.py', ROOT/'scripts/run_tsfresh_abcd_pilot.py',
        ROOT/'certalpha/full_pipeline_lookahead.py']
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    plan={'scope':'active baseline training primitives on cached DEVELOPMENT features',
        'input_sha256':{str(p):sha(p) for p in paths.values()},
        'code_sha256':{str(p):sha(p) for p in sources}, 'protocol_sha256':sha(protocol),
        'probes':[str(d.date()) for d in probes], 'random_seed':20261026,
        'independent_evaluation':False,'canonical_model_modified':False}
    (args.out/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    # Preload numerical backends before banning all audited file I/O.
    snapshot(features,samples,close,probes[0])
    results=[]
    for asof in probes:
        prefix=samples['asof']<=asof
        future=samples['asof']>asof
        mutated=features.copy()
        rng=np.random.default_rng(20261026)
        noise=rng.normal(size=mutated.loc[future].shape)
        noise[rng.random(noise.shape)<.2]=np.nan
        mutated.loc[future]=noise
        mutated_close=close.copy()
        late=close.index>asof
        noise=rng.uniform(1,200,size=mutated_close.loc[late].shape)
        noise[rng.random(noise.shape)<.2]=np.nan
        mutated_close.loc[late]=noise
        try:
            with deny_external_io():
                full=snapshot(features,samples,close,asof)
                cut=snapshot(features.loc[prefix],samples.loc[prefix],close.loc[:asof],asof)
                perturb=snapshot(mutated,samples,mutated_close,asof)
                repeat=snapshot(features.loc[prefix],samples.loc[prefix],close.loc[:asof],asof)
            comparisons={name:_compare_value(full,value) for name,value in
                         [('truncate',cut),('future_perturbation',perturb),('repeat',repeat)]}
            results.append({'asof':str(asof.date()),'passed':all(v['equal'] for v in comparisons.values()),
                'comparisons':comparisons,'training_rows':len(full['training_sample_ids']),
                'selected_features':len(full['selected_features'])})
        except Exception as exc:
            results.append({'asof':str(asof.date()),'passed':False,'error':f'{type(exc).__name__}: {exc}'})
    report={**plan,'status':'PARTIAL_TRAINING_PREFIX_PROBES', 'points':results,
        'all_probes_passed':all(p['passed'] for p in results),
        'end_to_end_no_lookahead_certified':False,
        'not_checked':['raw-to-tsfresh recomputation','GA selection and direction search',
            'historical universe reconstruction','portfolio targets and orders','native/OS file-access sandbox'],
        'claim_boundary':'Engineering development probe of shared Ridge primitives. Neither the frozen GA model nor all project chains are certified.'}
    # Reject concurrent source/input drift, not just numerical drift.
    report['bindings_unchanged']=all(sha(Path(p))==s for p,s in
        {**plan['input_sha256'],**plan['code_sha256'],str(protocol):plan['protocol_sha256']}.items())
    (args.out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status','all_probes_passed','bindings_unchanged','end_to_end_no_lookahead_certified')}))
    return 0 if report['all_probes_passed'] and report['bindings_unchanged'] else 2


if __name__=='__main__': raise SystemExit(main())
