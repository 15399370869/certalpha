"""Actual 455-feature development model prefix audit, without independent-claim promotion."""
import json,sys,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from certalpha import d2_factor_learning as learn
from scripts.run_d2_factor_learning import load_pack
from scripts.d2_factor_shadow_daily import predict_day
OUT=ROOT/'certalpha_runs/local_remaining_acceptance_20261031';OUT.mkdir(exist_ok=True)
BASE=ROOT/'certalpha_runs/d2_factor_learning_20261030'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
    manifest,pack=load_pack(BASE/'inputs_v1')
    binding=json.loads((BASE/'matrix_v1/00_registered_run.json').read_text());cfg=binding['config']
    records=[]
    for path in sorted((BASE/'matrix_v1').glob('*/model.json')):
        model=json.loads(path.read_text());day=model['outer_end']
        original=predict_day(model,manifest,pack,day)
        changed={k:pack[k].copy() for k in pack.files};end=pack['dates'].tolist().index(day)+1
        changed['x'][end:]=1e6;changed['states'][end:]=-1e6;changed['eligible'][end:]=False
        assert predict_day(model,manifest,changed,day)==original
        clipped={k:(v[:end] if k!='stocks' else v) for k,v in changed.items()}
        assert predict_day(model,manifest,clipped,day)==original
        score=np.array([[original['scores'].get(s,np.nan) for s in model['stocks']]])
        first=learn.research_returns(score,np.zeros_like(score),top_k=cfg['top_k'])['weights']
        second=learn.research_returns(score,np.full_like(score,np.nan),top_k=cfg['top_k'])['weights']
        np.testing.assert_array_equal(first,second)
        records.append({'model':str(path.relative_to(ROOT)),'sha256':sha(path),'day':day,
                        'prediction_and_policy_prefix_equal':True,'target_weights_future_return_invariant':True})
        print('inference '+model['id'],flush=True)
    # Refit one preselected registered cell, all actual features and original hyperparameters.
    saved=json.loads((BASE/'matrix_v1/p101_s17_f0/model.json').read_text())
    cols=[pack['stocks'].tolist().index(s) for s in saved['stocks']]
    x=pack['x'][:,cols].copy();y=learn.rank_panel(pack['y'][:,cols]);r=pack['returns'][:,cols]
    e=pack['eligible'][:,cols];s=pack['states'];stop=saved['training_end_exclusive']
    for j in range(x.shape[-1]):x[:,:,j]=learn.rank_panel(x[:,:,j])
    a=learn.fit_fold(x,y,r,e,s,stop,manifest['public_count'],17,cfg)
    xx=x.copy();yy=y.copy();rr=r.copy();ee=e.copy();ss=s.copy()
    xx[stop:]=1e6;yy[stop:]=-1e6;rr[stop:]=999;ee[stop:]=False;ss[stop:]=999
    b=learn.fit_fold(xx,yy,rr,ee,ss,stop,manifest['public_count'],17,cfg)
    assert a==b
    equal_saved=all(a[key]==saved[key] for key in a)
    report={'status':'PASS' if equal_saved else 'REFIT_DRIFT','models':records,'inference_model_count':len(records),
            'public_features':manifest['public_count'],'mined_features':manifest['mined_count'],
            'refit_cell':'p101_s17_f0','future_perturbed_refit_identical':True,'refit_matches_saved_model':equal_saved,
            'inputs_sha256':sha(BASE/'inputs_v1/manifest.json'),'model_code_sha256':learn.model_digest(),
            'scope':'verified prepared feature cube -> ranking -> expert/policy fit -> prediction -> research target weights',
            'raw_448_feature_recomputation_tested':False,'three_source_live_features_admitted':False,
            'actual_fills_tested':False,'independent_evaluation':False,'formal_delta_u':None}
    (OUT/'d2_actual_chain.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='models'}),flush=True)
if __name__=='__main__':main()
