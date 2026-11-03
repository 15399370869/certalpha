import importlib.util
from pathlib import Path
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
def module(name,file):
    s=importlib.util.spec_from_file_location(name,ROOT/'scripts'/file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
download=module('ak_backfill','akshare_market_backfill.py')
bridge=module('ak_bridge','akshare_forward_bridge.py')

def rows():return [dict(date='2026-09-14T00:00:00Z',open=10,high=10,low=10,close=10,volume=0,amount=0),
                   dict(date='2026-09-16T00:00:00Z',open=10,high=10,low=10,close=10,volume=None,amount=None)]

def test_same_ohlc_on_different_days_and_real_zero_are_preserved():
    f=download.normalize(rows(),'2026-09-14','2026-09-16')
    assert len(f)==2
    assert f.iloc[0].volume==0
    assert pd.isna(f.iloc[1].volume)
    assert pd.Timestamp('2026-09-15') not in set(f.date)

def test_duplicate_identity_and_invalid_prices_rejected():
    with pytest.raises(ValueError,match='duplicate'):download.normalize(rows()+rows()[:1],'2026-09-14','2026-09-16')
    r=rows();r[0]['close']=11
    with pytest.raises(ValueError,match='OHLC'):download.normalize(r,'2026-09-14','2026-09-16')

def test_factor_carries_event_state_without_using_future_event():
    f=download.normalize(rows(),'2026-09-14','2026-09-16')
    g=download.attach_factor(f,[{'d':'2026-09-15','f':'3'},{'d':'2026-01-01','f':'2'}])
    assert list(g.adjustment_factor)==[2,3]
    assert list(g.close)==[10,10]

def test_provider_snapshot_does_not_invent_historical_membership():
    ix=pd.bdate_range('2026-09-14',periods=3)
    p=pd.DataFrame({(k,'000001'):[2.,2.,2.] for k in ['open','high','low','close','volume','amount','adjustment_factor']},index=ix)
    q=bridge.make_signal_panel(p)
    assert q['universe_member','000001'].iloc[:2].isna().all()
    assert bool(q['universe_member','000001'].iloc[-1])
    assert list(q['close','000001'])==[4,4,4]
    assert list(q['volume','000001'])==[2,2,2]
