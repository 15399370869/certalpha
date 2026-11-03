import json
import numpy as np
import pandas as pd
import pytest

from certalpha.d2_csmar_contract import training_fields, lifecycle_rows, compare_adjustment
from certalpha.d2_daily_gate import verified_csmar_contract
from certalpha.public_factor_catalog import file_sha


def test_same_day_total_return_prices_and_market_scope():
    dates=pd.to_datetime(['2026-01-05','2026-01-06'])
    rows=pd.DataFrame([
        dict(Stkcd='000001',Trddt=str(d.date()),Opnprc=8,Hiprc=12,Loprc=7,
             Clsprc=10,Adjprcwd=20+i*10,Dnshrtrd=100,Dnvaltrd=1000,Markettype=m)
        for i,(d,m) in enumerate(zip(dates,[4,2]))])
    raw,e,_,_=training_fields(rows,dates,['000001','000002'])
    assert raw['open'].iloc[0,0]==16 and raw['high'].iloc[0,0]==24
    assert raw['close'].iloc[0,0]==20 and raw['volume'].iloc[0,0]==100
    assert e.iloc[0,0] and not e.iloc[1,0] and not e['000002'].any()
    assert all(f.iloc[1].isna().all() for f in raw.values())
    with pytest.raises(ValueError,match='duplicate'):
        training_fields(pd.concat([rows,rows]),dates,['000001'])


def test_qualification_unknown_not_filled_and_official_rule_preserved():
    dates=pd.to_datetime(['2026-09-11','2026-09-14'])
    stocks=['000001','000002','000003','000004','000005']
    master=pd.DataFrame([
        dict(code='sz.'+s,ipoDate='2020-01-01',outDate='2026-09-12' if s=='000002' else '',type='1',status='1')
        for s in stocks[:-1]])
    states=pd.DataFrame([
        dict(date='2026-09-14',security_id='000001.SZ',is_suspended=False),
        dict(date='2026-09-14',security_id='000003.SZ',is_suspended=True)])
    observed=pd.DataFrame(True,index=dates,columns=stocks)
    official=pd.DataFrame(False,index=dates,columns=stocks)
    official.loc[dates[0],'000002']=True
    q=lifecycle_rows(dates,stocks,master,states,observed,official,dates[0])
    q=q.set_index(['date','instrument'])
    assert q.loc[('2026-09-11','000002'),'eligible']==True
    assert q.loc[('2026-09-14','000002'),'reason']=='DELISTED'
    assert q.loc[('2026-09-14','000003'),'reason']=='REPORTED_FULL_DAY_SUSPENSION'
    assert q.loc[('2026-09-14','000001'),'eligible']==True
    assert pd.isna(q.loc[('2026-09-14','000004'),'eligible'])
    assert pd.isna(q.loc[('2026-09-14','000005'),'eligible'])
    assert not q.historical_publication_authenticated.any()
    with pytest.raises(ValueError,match='duplicate daily'):
        lifecycle_rows(dates,stocks,master,pd.concat([states,states]),observed,official,dates[0])


def test_external_adjustments_cannot_backfill_future_event_or_grant_equivalence():
    overlap=pd.DataFrame(dict(date=pd.to_datetime(['2026-01-05','2026-01-06','2026-01-07']),
                              Adjprcwd=[20.,20.,21.],Clsprc=[10.,10.,10.]))
    events=pd.DataFrame(dict(dividOperateDate=['2026-01-06'],backAdjustFactor=['2.'],foreAdjustFactor=['1.']))
    out=compare_adjustment(overlap,events)
    assert out['backAdjustFactor']['rows']==2
    assert out['backAdjustFactor']['mismatches_at_1e_8']==1
    assert out['backAdjustFactor']['status']=='DIAGNOSTIC_ONLY'


def evidence(tmp_path):
    folder=tmp_path/'contract';folder.mkdir()
    q=pd.DataFrame([dict(date='2026-11-02',instrument='000001',eligible=True,reason='LISTED_TRADING_QUOTE_PRESENT'),
                    dict(date='2026-11-02',instrument='000002',eligible=False,reason='DELISTED')])
    q.to_parquet(folder/'daily_qualification.parquet')
    for name in ['eligibility_nullable.parquet','official_inputs.npz','official_adjusted_panel.parquet','external_adjustment_comparison.json','daily_reason_counts.csv']:
        (folder/name).write_text('fixture',encoding='utf-8')
    source=tmp_path/'source.json';source.write_text('{}',encoding='utf-8')
    r=dict(schema='d2-csmar-contract-reconciliation/v2',requested_session='2026-11-02',
        csmar_last_session='2026-09-11',official_feature_last_session='2026-09-11',
        training_parity={'close':'EXACT'},training_eligibility_parity=True,parity_sessions=80,parity_stocks=2,
        historical_publication_authenticated=False,external_qualification_training_equivalence_proven=False,
        current_adjusted_input_ready=False,qualification_scope='fixture',adjustment_scope='fixture',
        official_input_shape=[1,2,455],official_latest_eligible=1,official_latest_complete_eligible=1,
        artifact_sha256={p.name:file_sha(p) for p in folder.iterdir()},source_files_sha256={str(source):file_sha(source)})
    (folder/'report.json').write_text(json.dumps(r),encoding='utf-8')
    (tmp_path/'csmar_contract_latest.json').write_text(json.dumps(dict(directory='contract',report_sha256=file_sha(folder/'report.json'))),encoding='utf-8')
    return folder,source


def test_bound_evidence_excludes_known_delisting_without_admitting_current_input(tmp_path):
    evidence(tmp_path)
    out=verified_csmar_contract(tmp_path,['000001','000002'],['2026-11-02'],['000001'])
    assert out['latest_eligible']==out['latest_excluded']==1
    assert out['diagnostic_incomplete_eligible']==[]
    assert out['current_adjusted_input_ready'] is False
    with pytest.raises(ValueError,match='axes mismatch'):
        verified_csmar_contract(tmp_path,['000001'],['2026-11-02'],[])


@pytest.mark.parametrize('target',['source','artifact','report'])
def test_changed_evidence_rejected(tmp_path,target):
    folder,source=evidence(tmp_path)
    path={'source':source,'artifact':folder/'official_inputs.npz','report':folder/'report.json'}[target]
    path.write_text('changed',encoding='utf-8')
    with pytest.raises(ValueError,match='changed'):
        verified_csmar_contract(tmp_path,['000001','000002'],['2026-11-02'],[])
