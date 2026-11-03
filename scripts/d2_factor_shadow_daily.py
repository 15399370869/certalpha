"""Replay a frozen multi-factor candidate through the same inference path.

Input is a bound feature package, not a claim of an operational AKShare feature
feed. This development adapter never labels a record independent or live.
"""
from __future__ import annotations
import argparse,json,sys,hashlib
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from certalpha import d2_factor_learning as learn
from certalpha.public_factor_catalog import file_sha,json_sha
from scripts.run_d2_factor_learning import load_pack
from certalpha.d2_input_assembly import model_inputs


def predict_day(model,manifest,pack,day):
    if model['code_sha256']!=learn.model_digest():raise ValueError('frozen inference code changed')
    if model['feature_contract_sha256']!=manifest['feature_contract_sha256'] or model['feature_ids']!=manifest['feature_contract']['feature_ids']:raise ValueError('feature schema/contract mismatch')
    dates=pack['dates'].tolist()
    if day not in dates or day<model['outer_start']:raise ValueError('missing day or date precedes frozen prediction boundary')
    cols=[pack['stocks'].tolist().index(code) for code in model['stocks']]
    end=dates.index(day)+1;start=dates.index(model['outer_start'])
    # Future rows are removed before preprocessing, experts and policy replay.
    prefix={k:pack[k][:end] for k in ('x','eligible','states')};prefix['stocks']=pack['stocks']
    x,_,_=model_inputs(prefix,model,manifest)
    preds,decisions=learn.predict_fold(model,x[start:end],pack['eligible'][start:end,cols],pack['states'][start:end])
    scores=preds['policy_blend'][-1]
    return {'day':day,'model_id':model['id'],'mode':'DEVELOPMENT_HISTORICAL_REPLAY',
        'scores':{code:float(v) for code,v in zip(model['stocks'],scores) if np.isfinite(v)},
        'policy_decision':decisions[-1],'feature_contract_sha256':manifest['feature_contract_sha256'],
        'input_prefix_sha256':hashlib.sha256(np.nan_to_num(x,nan=1234567.).tobytes()+pack['eligible'][:end,cols].tobytes()+pack['states'][:end].tobytes()).hexdigest(),
        'independent_evaluation':False,'production_use_allowed':False}


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--model-sha256',required=True)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--day',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if file_sha(a.model)!=a.model_sha256:raise ValueError('model file hash mismatch')
    model=json.loads(a.model.read_text(encoding='utf-8'));m,pack=load_pack(a.inputs)
    result=predict_day(model,m,pack,a.day);result['model_sha256']=a.model_sha256
    a.out.mkdir(parents=True,exist_ok=True);target=a.out/(a.day+'.json')
    if target.exists():
        prior=json.loads(target.read_text(encoding='utf-8'));prior.pop('created_at',None)
        if prior!=result:raise ValueError('conflicting daily prediction; use a new model version and account')
        status='IDENTICAL_REPLAY'
    else:
        result['created_at']=datetime.now(timezone.utc).isoformat()
        with target.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
        status='PREDICTION_RECORDED'
    print(json.dumps({'status':status,'receipt':str(target),'mode':'DEVELOPMENT_HISTORICAL_REPLAY'}))
if __name__=='__main__':main()
