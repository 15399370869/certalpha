import hashlib
import json
from certalpha.workspace_data_contracts import overview

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')

def test_missing_contracts_are_not_marked_healthy(tmp_path):
    result=overview(tmp_path)
    assert len(result['rows'])==3
    assert {row['state'] for row in result['rows']}=={'unregistered'}

def test_one_broken_contract_does_not_hide_other_rows(tmp_path):
    write(tmp_path/'certalpha_runs/d2_hmm_research/latest.json',{'report':'../../../../outside.json','sha256':'bad'})
    rows=overview(tmp_path)['rows']
    assert rows[0]['state']=='blocked'
    assert rows[1]['state']=='unregistered'
    assert 'outside.json' not in rows[0]['reason']

def test_daily_identity_and_historical_interval(tmp_path):
    root=tmp_path/'certalpha_runs/d2_daily_20261102'
    report=root/'contract/report.json'
    write(report,dict(official_feature_last_session='2026-09-11',requested_session='2026-11-02',
                     csmar_last_session='2026-09-11',status='PARTIAL_OFFICIAL_INPUTS'))
    write(root/'csmar_contract_latest.json',dict(directory='contract',report_sha256=hashlib.sha256(report.read_bytes()).hexdigest()))
    row=overview(tmp_path)['rows'][2]
    assert row['state']=='bound'
    assert row['interval']==['2026-09-11','2026-11-02']
    report.write_text('{}',encoding='utf-8')
    assert overview(tmp_path)['rows'][2]['state']=='blocked'

