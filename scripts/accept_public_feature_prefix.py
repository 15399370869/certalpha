"""All registered public expressions on a fixed five-stock real development probe."""
import json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd
from certalpha import pku_data
from certalpha.public_factor_values import PublicFactorEvaluator
base=ROOT/'certalpha_runs/d2_factor_learning_20261030'
manifest=json.loads((base/'inputs_v1/manifest.json').read_text(encoding='utf-8'))
model=json.loads((base/'matrix_v1/p101_s17_f0/model.json').read_text(encoding='utf-8'));stocks=model['stocks'][:5]
panels={k:pku_data.load_panel('train',k).loc[:,stocks].iloc[:350].copy() for k in ('open','high','low','close','volume','amount')}
cut=300;short={k:v.iloc[:cut].copy() for k,v in panels.items()};perturbed={k:v.copy() for k,v in panels.items()}
for frame in perturbed.values():frame.iloc[cut:]=999999
evaluators=[PublicFactorEvaluator(x) for x in [panels,short,perturbed]]
results=[]
for entry in manifest['features'][:manifest['public_count']]:
    try:
        values=[e.evaluate(entry['expression']) for e in evaluators]
        for value in values[1:]:
            pd.testing.assert_frame_equal(values[0].iloc[:cut],value.iloc[:cut],check_exact=False,atol=1e-8,rtol=1e-6)
            pd.testing.assert_frame_equal(values[0].rank(axis=1,pct=True).iloc[:cut],value.rank(axis=1,pct=True).iloc[:cut])
        results.append({'id':entry['feature_id'],'status':'PASS'})
    except Exception as exc:results.append({'id':entry['feature_id'],'status':'FAIL','error':str(exc)})
report={'status':'PASS' if all(r['status']=='PASS' for r in results) else 'FAIL','checks':results,'stocks':stocks,
        'probe_start':str(panels['close'].index[0].date()),'probe_end':str(panels['close'].index[-1].date()),
        'prefix_end':str(short['close'].index[-1].date()),'raw_feature_and_cs_rank_tested':True,
        'scope':'448 expression implementations on five stocks; not full-universe dataset reproduction',
        'source_manifest_sha256':pku_data.batch_data_manifest_hash(),'evaluator_sha256':hashlib.sha256((ROOT/'certalpha/public_factor_values.py').read_bytes()).hexdigest()}
out=ROOT/'certalpha_runs/local_remaining_acceptance_20261031/public_feature_prefix.json'
out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':report['status'],'passed':sum(r['status']=='PASS' for r in results),'total':len(results)}))
