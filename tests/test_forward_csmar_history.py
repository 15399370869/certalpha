import pandas as pd
import pytest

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
