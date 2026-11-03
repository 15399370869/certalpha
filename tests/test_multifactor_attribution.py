from pathlib import Path
import json
import pandas as pd
import pytest
from certalpha.multifactor_attribution import index_reference,cost_attribution

def test_next_open_excludes_signal_overnight_gap():
    ix=pd.date_range('2023-01-01',periods=3)
    frame=pd.DataFrame({'open':[99,120,121],'close':[100,126,132]},index=ix)
    result=index_reference(frame,ix[0],ix[1:])
    assert result.iloc[0]==1
    assert result.iloc[-1]==pytest.approx(132/120)

def test_missing_benchmark_date_never_forward_filled():
    ix=pd.date_range('2023-01-01',periods=3)
    f=pd.DataFrame({'open':[100,110],'close':[100,110]},index=ix[[0,2]])
    with pytest.raises(ValueError,match='Missing'):index_reference(f,ix[0],ix[1:])

def test_duplicate_benchmark_rejected():
    ix=pd.to_datetime(['2023-01-01','2023-01-01'])
    f=pd.DataFrame({'open':[1,1],'close':[1,1]},index=ix)
    with pytest.raises(ValueError,match='Duplicate'):index_reference(f,ix[0],['2023-01-02'])

def test_embedded_costs_close_once_to_gross():
    root=Path(__file__).resolve().parents[1]/'certalpha_runs/multifactor_pilot_20261028/v2'
    d=json.loads((root/'executions/B_equal__base.json').read_text(encoding='utf-8'))
    reg=json.loads((root/'execution_registry.json').read_text(encoding='utf-8'))
    cm=next(p['cost_model'] for p in reg['protocols'] if p['protocol_id']=='portfolio_execution')
    a=cost_attribution(d,cm)
    assert sum(a['fees_cny'].values())==pytest.approx(5156760.79)
    assert a['net_return']+a['cost_drag']==pytest.approx(d['summary']['gross_return'])
    assert a['two_sided_turnover_on_initial']==pytest.approx(d['summary']['turnover'])

def test_reported_cost_tamper_rejected():
    root=Path(__file__).resolve().parents[1]/'certalpha_runs/multifactor_pilot_20261028/v2'
    d=json.loads((root/'executions/B_equal__base.json').read_text(encoding='utf-8'))
    d['cost_detail']['total_cny']+=1
    cm={'half_spread_bps_per_edge':2,'residual_slippage_bps_per_edge':3}
    with pytest.raises(ValueError,match='reported total'):cost_attribution(d,cm)
