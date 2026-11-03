from copy import deepcopy
import pytest
from certalpha.d2_daily_gate import compare_fields

def rows():
    out=[]
    for date in ['2026-10-30','2026-11-02']:
        for code in ['000001','000002']:
            for source in (['SINA','BAOSTOCK'] if date=='2026-10-30' else ['SINA','BAOSTOCK','TENCENT']):
                out.append(dict(date=date,instrument=code,source=source,open=10.,high=11.,low=9.,close=10.5,volume=1000.,amount=10500.))
    return out

def check(data):return compare_fields(data,['000001','000002'],['2026-10-30','2026-11-02'])

def test_history_two_sources_latest_three_and_all_six_fields():
    out=check(rows())
    assert out['status']=='PASS' and len(out['fields'])==12
    assert {r['expected'] for r in out['fields'] if r['source']=='TENCENT'}=={2}

@pytest.mark.parametrize('field', ['volume','amount','close'])
def test_non_close_fields_are_admission_gates(field):
    data=rows();data[-1][field]+=100
    out=check(data)
    assert out['status']=='BLOCKED'
    assert any(r['field']==field and r['conflicts']==1 for r in out['fields'])

def test_missing_frozen_stock_not_dropped_and_duplicate_rejected():
    data=[r for r in rows() if not (r['source']=='BAOSTOCK' and r['instrument']=='000002')]
    assert check(data)['status']=='BLOCKED'
    with pytest.raises(ValueError, match='duplicate'):check(rows()+[deepcopy(rows()[0])])
