"""Bound report of feature and universe gaps; never changes the saved D2 schema."""
import json,sys,hashlib,re
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.public_factor_values import parse_expression
OUT=ROOT/'certalpha_runs/optimization_publication_v1';OUT.mkdir(parents=True,exist_ok=True)
base=ROOT/'certalpha_runs/d2_factor_learning_20261030'
manifest=json.loads((base/'inputs_v1/manifest.json').read_text(encoding='utf-8'))
run=Path(json.loads((ROOT/'certalpha_runs/three_source_daily/latest.json').read_text(encoding='utf-8'))['run'])
admission=json.loads((run/'source_admission.json').read_text(encoding='utf-8'))
entries=[]
for e in manifest['features'][:manifest['public_count']]:
    _,fields=parse_expression(e['expression'])
    entries.append({'feature_id':e['feature_id'],'fields':sorted(fields),'unadmitted_fields':sorted(fields-{'close'}),
                    'field_names_covered':fields<={'close'},'semantics_certified':False})
models=[]
for p in sorted((base/'matrix_v1').glob('*/model.json')):
    m=json.loads(p.read_text());missing=sorted(set(m['stocks'])-set(admission['stocks']))
    models.append({'model':m['id'],'registered_stocks':len(m['stocks']),'missing_stocks':missing,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
result={'status':'BLOCKED_FOR_LIVE_D2','public_features':len(entries),'close_only_public_count':sum(e['field_names_covered'] for e in entries),
        'additional_public_fields_required':dict(Counter(f for e in entries for f in e['unadmitted_fields'])),
        'mined_features':manifest['mined_count'],'available_sessions':len(admission['sessions']),
        'known_long_window_expression':next(e for e in manifest['feature_contract']['mined_expressions'] if '250' in e),
        'known_required_window':250,'features':entries,'models':models,
        'remaining':['OHLC/volume/amount and adjustment semantics admission','full model universe and eligibility/state equivalence',
                     '250-session warm-up for the mined long-window feature','same preprocessing and complete 455-feature schema'],
        'model_or_feature_schema_modified':False,'trading_authorized':False,
        'inputs_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [base/'inputs_v1/manifest.json',run/'source_admission.json']}}
(OUT/'d2_live_compatibility.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:result[k] for k in ['status','public_features','close_only_public_count','additional_public_fields_required','available_sessions','known_required_window']}))
