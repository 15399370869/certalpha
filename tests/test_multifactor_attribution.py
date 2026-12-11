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

@pytest.fixture
def synthetic_cost_ledger():
    path = Path(__file__).parent / "fixtures/cost_ledger_synthetic_v1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["result"], data["cost_model"]


def test_embedded_costs_close_once_to_gross(synthetic_cost_ledger):
    ledger, model = synthetic_cost_ledger
    a = cost_attribution(ledger, model)
    assert a["fees_cny"] == pytest.approx(dict(commission=124.29, stamp_tax=199.09,
        spread=183.99, residual_slippage=275.99, impact=34.02))
    assert a["buy_notional_cny"] == 297775
    assert a["sell_notional_cny"] == 199287
    assert a["two_sided_turnover_on_initial"] == pytest.approx(4.97062)
    assert a["net_return"] == pytest.approx(-.0042338)
    assert a["net_return"] + a["cost_drag"] == pytest.approx(.00394)


def test_reported_cost_tamper_rejected(synthetic_cost_ledger):
    ledger, model = synthetic_cost_ledger
    ledger["cost_detail"]["total_cny"] += .01
    with pytest.raises(ValueError, match="reported total"):
        cost_attribution(ledger, model)
