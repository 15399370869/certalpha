import pandas as pd
import pytest
import json
import hashlib

from certalpha.forward_csmar_history import load_history, missing_reference_dates
from certalpha.forward_mcp_priority import merge_bars


def test_csmar_supplies_observed_history_and_reference_but_no_halt_fill(tmp_path):
    folder = tmp_path / 'TRD_Dalyr'
    folder.mkdir()
    pd.DataFrame([dict(Stkcd='000001',Trddt=d,Opnprc=10,Hiprc=11,Loprc=9,Clsprc=10,
                       Dnshrtrd=100,Dnvaltrd=1000,PreClosePrice=9.9)
                  for d in ['2026-11-05','2026-11-10']]).to_parquet(folder/'2026_p000.parquet',index=False)
    history,sources=load_history(tmp_path,{'000001'},'2026-11-05','2026-11-09')
    assert len(history['000001']) == 1
    assert history['000001'][0]['preclose'] == 9.9
    assert 'tradestatus' not in history['000001'][0]
    assert len(sources) == 1
    preferred=[dict(date='2026-11-05',instrument='000001',source_ref='observed-mcp',open=10.5)]
    combined,_,conflicts=merge_bars(preferred,history['000001'],'000001')
    assert combined[0]['preclose'] == 9.9
    assert conflicts[0]['field'] == 'open'
    assert missing_reference_dates(combined,['2026-11-05','2026-11-06'],'2026-11-05') == ['2026-11-06']


def test_duplicate_csmar_versions_require_reconciliation(tmp_path):
    folder = tmp_path / 'TRD_Dalyr'
    folder.mkdir()
    row=dict(Stkcd='000001',Trddt='2026-11-05',Opnprc=10,Hiprc=11,Loprc=9,Clsprc=10,
             Dnshrtrd=100,Dnvaltrd=1000,PreClosePrice=9.9)
    for name in ['2026_p000.parquet','2026_p001.parquet']:
        pd.DataFrame([row]).to_parquet(folder/name,index=False)
    with pytest.raises(ValueError,match='duplicate CSMAR'):
        load_history(tmp_path,{'000001'},'2026-11-05','2026-11-09')


def test_registered_halt_uses_hashed_observation_and_rejects_changed_bytes(tmp_path):
    source=tmp_path/'source';source.mkdir()
    raw={'error_code':'0','endpoint':'query_history_k_data_plus',
         'parameters':{'code':'sz.000001','start_date':'2026-11-05','end_date':'2026-11-09','adjustflag':'3','frequency':'d'},
         'fields':['date','code','open','high','low','close','preclose','volume','amount','tradestatus','isST'],
         'rows':[['2026-11-06','sz.000001','10','10','10','10','10','','','0','0']]}
    path=source/'data.json';path.write_text(json.dumps(raw))
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    (source/'success.json').write_text(json.dumps({'day':'2026-11-09','job':{'kind':'bars','code':'000001','start':'2026-11-05'},'files':{'data.json':digest(path)}}))
    package=tmp_path/'observations.json';package.write_text(json.dumps({'observations':[{'code':'000001','date':'2026-11-06','source':str(path)}]}))
    (tmp_path/'forward_history_supplements.json').write_text(json.dumps({'schema':'observed-halt-history-registry/v1','packages':[{'path':str(package),'sha256':digest(package)}]}))
    rows,sources=load_history(tmp_path,{'000001'},'2026-11-05','2026-11-09')
    assert rows['000001'][0]['tradestatus']=='0'
    assert rows['000001'][0]['close']==10
    assert rows['000001'][0]['volume']==rows['000001'][0]['amount']==0
    assert rows['000001'][0]['normalization_evidence']['derived_zero_fields']==['volume','amount']
    assert str(path) in sources
    path.write_text('{}')
    with pytest.raises(ValueError,match='source bytes changed'):
        load_history(tmp_path,{'000001'},'2026-11-05','2026-11-09')
