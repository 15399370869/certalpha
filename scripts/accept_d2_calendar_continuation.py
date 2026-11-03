"""Check a bounded daily episode against original frozen multi-day predictions."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from certalpha.d2_input_assembly import predict_calendar_day
from certalpha.public_factor_catalog import file_sha
from scripts.run_d2_factor_learning import load_pack
BASE=ROOT/'certalpha_runs/d2_factor_learning_20261030'
OUT=ROOT/'certalpha_runs/d2_input_acceptance_20261031'

def main():
    manifest,training=load_pack(BASE/'inputs_v1')
    pack=np.load(OUT/'rebuilt_development_inputs.npz',allow_pickle=False)
    records=[]
    for path in sorted((BASE/'matrix_v1').glob('*/model.json')):
        model=json.loads(path.read_text(encoding='utf-8'));saved={name:pd.read_parquet(path.parent/(name+'_predictions.parquet')) for name in ('public_ridge','all_ridge','all_mlp','failure_memory','static_blend','policy_blend')}
        checks=[]
        for offset in (19,20,62):
            day=str(saved['policy_blend'].index[offset])
            result=predict_calendar_day(pack,model,manifest,day,training['dates'].tolist())
            for name,scores in result['scores'].items():np.testing.assert_array_equal(scores,saved[name].iloc[offset].to_numpy())
            checks.append(dict(day=day,episode_start=result['policy_episode_start'],all_six_methods_exact=True))
        records.append(dict(model=model['id'],sha256=file_sha(path),checks=checks));print('calendar',model['id'],'PASS',flush=True)
    report=dict(status='PASS',models=records,assembly_sha256=file_sha(ROOT/'certalpha/d2_input_assembly.py'),
                inputs_sha256=file_sha(OUT/'rebuilt_development_inputs.npz'),independent_evaluation=False,production_use_allowed=False)
    (OUT/'calendar_continuation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
if __name__=='__main__':main()
