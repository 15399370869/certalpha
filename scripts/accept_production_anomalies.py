"""Read existing captured data; write a new P0-3 acceptance without changing old evidence."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.production_anomalies import audit_rows,action_rows,policy_hash
from certalpha.d2_daily_gate import assess
from certalpha.public_factor_catalog import file_sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    def read(path):return json.loads(path.read_text(encoding='utf-8'))
    def save(name,doc):(a.out/name).write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    run=ROOT/'certalpha_runs/d2_daily_20261102'
    d2=assess(run);save('d2_actual_gate.json',d2)
    assert d2['status']=='STAGED_BLOCKED' and not d2['production_use_allowed']
    assert d2['production_anomalies']['policy_sha256']==policy_hash()
    events=run/'other_sources/corporate_actions.json';doc=read(events)
    normalized=action_rows(doc['events'])
    days=[r['date'] for r in normalized if r.get('date')]
    ca=audit_rows(normalized,kind='corporate_action',source=str(events),source_sha256=file_sha(events),start=min(days),end=max(days))
    save('captured_corporate_actions.json',ca)
    assert ca['status']=='BLOCKED' and ca['reason_counts']['CORPORATE_ACTION_INCOMPLETE']>0
    old=ROOT/'certalpha_runs/data_acceptance_2015_20261103/all_observed_codes_strict_settlement.json'
    rejected=read(old)['rejected'];legacy=next(r for r in rejected if r['event_key'][0]=='302132')
    rawpath=Path(legacy['source_ref'].split('#row=')[0]);row_index=int(legacy['source_ref'].split('#row=')[1])
    assert file_sha(rawpath)==legacy['source_sha256'],'original legacy source changed'
    import pandas as pd
    raw=pd.read_parquet(rawpath).iloc[row_index]
    assert str(raw['Stkcd'])=='302132'
    day=str(pd.Timestamp(raw['Exdistdt']).date())
    identity=audit_rows([dict(instrument=str(raw['Stkcd']),date=day)],kind='identity',
        source=legacy['source_ref'],source_sha256=file_sha(rawpath),start=day,end=day)
    save('legacy_ipo_identity.json',identity)
    assert identity['reason_counts']=={'SECURITY_ID_UNRESOLVED':1}
    paths=['certalpha/production_anomalies.py','certalpha/d2_daily_gate.py','certalpha/three_source_gate.py',
        'certalpha/production_candidate.py','certalpha/external_market.py','certalpha/execution_adapter.py',
        'certalpha/execution_data_quality.py','certalpha/strict_execution_inputs.py',
        'scripts/online_shadow_daily.py','scripts/d2_daily_update.py',str(Path(__file__).relative_to(ROOT))]
    save('acceptance.json',dict(status='PASS_SCOPED_P0_3_ENGINEERING',created_at=datetime.now(timezone.utc).isoformat(),
        policy_sha256=policy_hash(),scope='registered local production-candidate/shadow, source admission, D2 daily and execution loaders',
        d2_session=d2['session'],d2_reasons=d2['production_anomalies']['reason_counts'],
        external_action_observations=ca['observations'],external_action_interval=[min(days),max(days)],
        external_action_reasons=ca['reason_counts'],legacy_instrument='302132',legacy_date=day,
        source_files_sha256={str(p):file_sha(p) for p in [events,old,rawpath,run/'other_sources/state_observations.json']},
        code_sha256={p:file_sha(ROOT/p) for p in paths},
        artifacts_sha256={p.name:file_sha(p) for p in a.out.iterdir() if p.is_file()},
        data_anomalies_resolved=False,trading_authorized=False,formal_delta_u=None))
    print(json.dumps(read(a.out/'acceptance.json'),ensure_ascii=True,indent=2))
if __name__=='__main__':main()
