import copy
import pytest
import hashlib,json
from pathlib import Path
import pandas as pd
from certalpha.three_source_gate import evaluate

def observations():
    return [{'source':s,'instrument':'000001','date':d,'open':10.,'high':11.,'low':9.,'close':10.5,
             'volume':100.,'amount':1050.} for d in ['2026-10-29','2026-10-30']
            for s in (['SINA','BAOSTOCK'] if d=='2026-10-29' else ['SINA','BAOSTOCK','TENCENT'])]

def run(rows):return evaluate(rows,['000001'],['2026-10-29','2026-10-30'])

def test_same_basis_three_upstreams_pass():
    report=run(observations());assert report['status']=='PASS' and report['compared_price_cells']==8

@pytest.mark.parametrize('mutation',['missing','same_upstream','conflict','nonfinite','bad_range','wrong_day'])
def test_invalid_source_blocks(mutation):
    rows=observations()
    if mutation=='missing':rows.pop()
    elif mutation=='same_upstream':rows[-1]['source']='ANOTHER_SINA_WRAPPER'
    elif mutation=='conflict':rows[-1]['close']=10.6
    elif mutation=='nonfinite':rows[-1]['close']=float('nan')
    elif mutation=='bad_range':rows[-1]['high']=9.
    elif mutation=='wrong_day':rows[-1]['date']='2026-10-31'
    assert run(rows)['status']=='BLOCKED'

def test_duplicate_observation_refused():
    rows=observations();rows.append(copy.deepcopy(rows[0]))
    with pytest.raises(ValueError,match='DUPLICATE'):run(rows)

def test_volume_conflict_disclosed_not_admitted_as_model_input():
    rows=observations();rows[-1]['volume']=99999
    report=run(rows)
    assert report['admitted_model_fields']==['raw_close'] and not report['trading_authorized']
    assert max(r['spread'] for r in report['volume_amount_diagnostics'])>100

@pytest.mark.parametrize('failure',[None,'bytes','expired','stale','panel'])
def test_bound_admission_rechecks_at_inference(tmp_path,monkeypatch,failure):
    from certalpha import three_source_gate as gate,online_shadow as shadow
    monkeypatch.setattr(shadow,'now',lambda:'2026-10-31T12:00:00+00:00')
    rows=observations();obs=tmp_path/'observations.json';obs.write_text(json.dumps({'rows':rows}))
    panel=tmp_path/'close.parquet'
    pd.DataFrame({'000001':[10.5,10.6 if failure=='panel' else 10.5]},index=pd.to_datetime(['2026-10-29','2026-10-30'])).to_parquet(panel)
    calendar=tmp_path/'calendar.json';calendar.write_text(json.dumps({'sessions':['2026-10-29','2026-10-30']+(['2026-10-31'] if failure=='stale' else [])}))
    job={'source_admission_id':'test','observations':str(obs),'close_parquet':str(panel)}
    contract={'stocks':['000001'],'sessions':['2026-10-29','2026-10-30'],'collected_at':'2026-10-30T10:00:00+00:00',
        'max_age_seconds':1 if failure=='expired' else 72*3600,'calendar_path':str(calendar),'job_sha256':shadow.digest(job),
        'gate_code_sha256':hashlib.sha256(Path(gate.__file__).read_bytes()).hexdigest(),
        'file_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [obs,panel,calendar]}}
    if failure=='bytes':obs.write_text('{}')
    class Service:
        def get(self,*args):return contract
    if failure:
        with pytest.raises(ValueError,match={'bytes':'SOURCE_BYTES_CHANGED','expired':'EXPIRED','stale':'LATEST_SESSION','panel':'PANEL_OBSERVATION'}[failure]):
            gate.validate_job(job,Service())
    else:
        # Price agreement alone cannot admit unknown execution state/action coverage.
        from certalpha.production_anomalies import ProductionDataBlocked
        with pytest.raises(ProductionDataBlocked) as exc:gate.validate_job(job,Service())
        assert 'LIMIT_STATE_UNKNOWN' in exc.value.report['reason_counts']
        assert 'COVERAGE_UNKNOWN' in exc.value.report['reason_counts']
