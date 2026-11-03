"""Rebuild real development inputs from registered raw panels and compare saved training inputs."""
from __future__ import annotations
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from certalpha import pku_data as data, d2_factor_learning as learn
from certalpha.d2_input_assembly import assemble,model_inputs,predict_calendar_day,FIELDS
from certalpha.public_factor_catalog import file_sha
from scripts.run_d2_factor_learning import load_pack
from scripts.d2_factor_shadow_daily import predict_day
BASE=ROOT/'certalpha_runs/d2_factor_learning_20261030'
OUT=ROOT/'certalpha_runs/d2_input_acceptance_20261031'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest,pack=load_pack(BASE/'inputs_v1');stocks=pack['stocks'].tolist();dates=pd.to_datetime(pack['dates'])
    raw={k:data.load_panel('train',k).loc[:dates[-1],stocks] for k in FIELDS}
    eligibility=data.load_panel('train','universe_member').loc[raw['close'].index,stocks].eq(True)&np.isfinite(raw['close'])&raw['close'].gt(0)
    t=time.monotonic()
    rebuilt=assemble(raw,eligibility,manifest,dates,stocks,lambda j,n:print('features',j,'/',n,round(time.monotonic()-t,1),flush=True))
    np.savez_compressed(OUT/'rebuilt_development_inputs.npz',**rebuilt)
    np.testing.assert_array_equal(rebuilt['eligible'],pack['eligible'])
    np.testing.assert_array_equal(rebuilt['states'],pack['states'])
    # Raw future perturbation: recompute every feature and market state using a shorter prefix.
    cut=dates[300];changed={k:f.copy() for k,f in raw.items()}
    for f in changed.values():f.loc[f.index>cut]=999999
    short=assemble(changed,eligibility,manifest,dates[:301],stocks,lambda j,n:print('prefix',j,'/',n,flush=True))
    np.testing.assert_array_equal(short['x'],rebuilt['x'][:301])
    np.testing.assert_array_equal(short['states'],rebuilt['states'][:301])
    records=[];first_inputs=None
    for path in sorted((BASE/'matrix_v1').glob('*/model.json')):
        model=json.loads(path.read_text(encoding='utf-8'));x,e,s=model_inputs(rebuilt,model,manifest);ref,ee,ss=model_inputs(pack,model,manifest)
        equal=np.isclose(x,ref,atol=0,rtol=0,equal_nan=True)
        mismatch=int((~equal).sum())
        rec=dict(model=model['id'],model_sha256=file_sha(path),ranked_feature_mismatches=mismatch,
                 unequal_features=[manifest['feature_contract']['feature_ids'][j] for j in np.where((~equal).any(axis=(0,1)))[0]])
        if mismatch:
            rec['status']='INPUT_PARITY_FAILED';records.append(rec);continue
        start=pack['dates'].tolist().index(model['outer_start']);end=pack['dates'].tolist().index(model['outer_end'])+1
        pred,decisions=learn.predict_fold(model,x[start:end],e[start:end],s[start:end])
        for method,values in pred.items():
            saved=pd.read_parquet(path.parent/(method+'_predictions.parquet')).to_numpy()
            np.testing.assert_array_equal(values,saved)
        # Daily calls retain original episode anchor rather than resetting policy every day.
        for position in (start,start+19,start+20,end-1):
            result=predict_day(model,manifest,rebuilt,str(pack['dates'][position]))
            expected=pred['policy_blend'][position-start]
            actual=np.array([result['scores'].get(c,np.nan) for c in model['stocks']])
            np.testing.assert_array_equal(actual,expected)
            window=predict_calendar_day(rebuilt,model,manifest,str(pack['dates'][position]),pack['dates'].tolist())
            for method in pred:np.testing.assert_array_equal(window['scores'][method],pred[method][position-start])
        rec.update(status='PASS',all_six_prediction_methods_exact=True,daily_policy_boundary_checks=4);records.append(rec)
        if first_inputs is None:first_inputs=(model,x,e,s)
        print('model',model['id'],rec['status'],flush=True)
    refit=False
    if first_inputs:
        model,x,e,s=first_inputs;cols=[stocks.index(c) for c in model['stocks']]
        fitted=learn.fit_fold(x,learn.rank_panel(pack['y'][:,cols]),pack['returns'][:,cols],e,s,model['training_end_exclusive'],manifest['public_count'],model['seed'],model['config'])
        refit=all(value==model[key] for key,value in fitted.items())
    report=dict(status='PASS' if len(records)==18 and all(r['status']=='PASS' for r in records) and refit else 'FAIL',
        context_stocks=len(stocks),sessions=len(dates),features=len(manifest['features']),models=records,
        eligibility_and_states_exact=True,all_features_future_perturbation_exact=True,refit_matches_frozen_model=refit,
        input_manifest_sha256=file_sha(BASE/'inputs_v1/manifest.json'),raw_manifest_sha256=data.batch_data_manifest_hash(),
        assembly_code_sha256=file_sha(ROOT/'certalpha/d2_input_assembly.py'),rebuilt_sha256=file_sha(OUT/'rebuilt_development_inputs.npz'),
        scope='registered CSMAR development raw panels -> 455 factors -> model ranks -> fitted weights -> all predictions and anchored daily policy',
        independent_evaluation=False,formal_delta_u=None,live_source_equivalence_proven=False,production_use_allowed=False)
    (OUT/'training_inference_parity.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('ACCEPTANCE',report['status'],flush=True)
if __name__=='__main__':main()
