import json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from certalpha.external_market import create_bundle
from certalpha.online_shadow import features
OUT=ROOT/'certalpha_runs/local_remaining_acceptance_20261031'
run=Path(json.loads((ROOT/'certalpha_runs/three_source_daily/latest.json').read_text(encoding='utf-8'))['run'])
spec=json.loads((run/'capture/capture_spec.json').read_text(encoding='utf-8'))
report=create_bundle(OUT/'current_execution_input_audit',spec['plan'],spec['captures'],evidence=spec['evidence'])
states=json.loads((run/'capture/state_observations.json').read_text(encoding='utf-8'))['rows']
actions=json.loads((run/'capture/corporate_actions.json').read_text(encoding='utf-8'))
panel=pd.read_parquet(run/'close.parquet');model=json.loads((run/'model.json').read_text(encoding='utf-8'))
x=np.array([features(panel)[k].iloc[-1].to_numpy() for k in model['features']]).T
distance=np.abs((x-np.array(model['mean']))/np.array(model['scale']))
result={'source_run':str(run),'state_rows':len(states),'ST_known':sum(r['is_st'] is not None for r in states),
    'suspension_known':sum(r['is_suspended'] is not None for r in states),'corporate_event_rows':len(actions['events']),
    'corporate_complete_coverage_rows':len(actions['coverage']),'execution_input_report_status':report.get('status'),
    'trading_authorized':False,'missing':['verified complete corporate-action coverage','listing/delisting lifecycle coverage',
        'historical availability at order time','execution-grade price limits/reference and settlement semantics'],
    'drift_diagnostic':{'metric':'absolute latest feature minus training mean divided by training scale',
        'max':float(distance.max()),'per_feature_max':dict(zip(model['features'],distance.max(axis=0).tolist())),
        'calibrated_alarm_policy':False,'production_drift_certified':False},
    'permissions':{'independent_service_identity':False,'evidence':['principal.json','interactive_identity.txt','account_acl.txt']},
    'independent_effect':{'formal_delta_u':None,'new_matured_forward_outcomes':0,
        'basis':'current run replays 2026-10-30 data captured 2026-10-31; no prospective matured returns',
        'holdout_values_accessed':False},'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [run/'model.json',run/'capture/state_observations.json',run/'capture/corporate_actions.json']}}
(OUT/'remaining_input_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=True))
