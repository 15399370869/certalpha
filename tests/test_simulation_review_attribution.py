import sys
from pathlib import Path
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/simulation_dashboard'))
from attribution import relative, stock_sources
from data import REASONS
from certalpha.execution_schema import LedgerReason

def test_every_reason_translated():
    assert set(REASONS) == {reason.value for reason in LedgerReason}
    assert all(any('\u4e00' <= c <= '\u9fff' for c in name) for name in REASONS.values())

def files():
    return dict(market=b'date,benchmark_return,opening_beta,risk_free_return\n2026-11-04,0.01,1,0\n2026-11-05,0.00,1.2,0\n',
        sector=b'date,sector,portfolio_weight,benchmark_weight,portfolio_return,benchmark_return\n2026-11-04,a,0.75,0.5,0.04,0.02\n2026-11-04,b,0.25,0.5,0,0\n2026-11-05,a,0.5,0.5,0.02,0\n2026-11-05,b,0.5,0.5,-0.06,0\n',
        style=b'date,factor,active_exposure,factor_return\n2026-11-04,value,0.5,0.04\n2026-11-05,value,-1,0.02')

def test_relative_views_and_signed_effects():
    rows=dict(relative({'2026-11-04':.03,'2026-11-05':-.02},files()))
    assert rows['组合相对基准的累计超额收益']==pytest.approx(1.03*.98-1.01)
    for k,v in rows.items():
        if '差额' in k: assert abs(v)<1e-12
    assert rows['行业配置贡献']>0
    assert rows['风格贡献 · value']==pytest.approx(rows['组合相对基准的累计超额收益'])

def test_equal_returns_link_and_bad_calendar():
    src=files()
    rows=dict(relative({'2026-11-04':.01,'2026-11-05':0},{'market':src['market']}))
    assert rows['市场分解链接对账差额']==0
    with pytest.raises(ValueError):
        relative({'2026-11-04':.02},src)
    with pytest.raises(ValueError):
        relative({'2026-11-04':.02,'2026-11-05':0},{**src,'sector':src['sector'].replace(b'0.75',b'0.76')})

def test_stock_bridge_uses_closed_positions_and_pending_rights():
    t=dict(instrument='x',commission_cents=1,stamp_tax_cents=0)
    j=dict(initial_cash_cents=1000,daily=[dict(date='d',equity_cents=1023,receivable_cents=5)],
        trades=[dict(t,side='BUY',notional_cents=100),dict(t,side='SELL',notional_cents=120)],actions=[],positions=[])
    assert stock_sources(j)==([('x',.018)],.005,0)
    j['daily'][0]['equity_cents']+=1
    with pytest.raises(ValueError):stock_sources(j)
