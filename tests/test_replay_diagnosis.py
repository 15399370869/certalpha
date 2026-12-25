from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/simulation_dashboard'))
import replay_diagnosis as diag


def test_horizon_excludes_selected_peers_and_incomplete_windows():
    days=['2026-11-04','2026-11-05','2026-11-06']
    codes=list('abcd')
    def matrix(v):
        return pd.DataFrame(v,index=days,columns=codes,dtype=float)
    bars=dict(open=matrix(10),preclose=matrix(10),close=matrix(10))
    bars['close'].loc[days[0]]=[11,19,9,10]
    bars['close'].loc[days[1],'b']=None
    groups=pd.Series('industry',index=codes)
    result=diag.signal_path(bars,groups,days,0,codes[:2],3)
    assert result['a']['peer']==pytest.approx(-.05)
    assert result['a']['value']==pytest.approx(.1)
    assert 'b' not in result and diag.signal_path(bars,groups,days,0,codes[:2],5)=={}


def test_event_after_close_not_available_to_signal_or_same_day_pnl():
    def item(seen):
        return dict(id=seen,stock='000001',title='测试',published_day='2026-11-03',
                    first_seen=seen,url='https://static.cninfo.com.cn/file.pdf')
    rows=[dict(instrument='000001',signal='2026-11-03')]
    records=[item('2026-11-03T07:01:00+00:00'),item('2026-11-03T06:00:00+00:00'),
             item('2026-11-05T00:00:00+00:00'),item('2026-11-06T06:00:00+00:00'),item('bad')]
    context={'daily':[dict(date='2026-11-03',stock_pnl_cents={'000001':0}),
                      dict(date='2026-11-04',stock_pnl_cents={'000001':-200}),
                      dict(date='2026-11-05',stock_pnl_cents={})]}
    events,excluded=diag.announcements(records,rows,context)
    assert excluded==2
    assert events[0]['next_signal'] is None and events[0]['day']=='2026-11-04'
    assert events[1]['next_signal']=='2026-11-03'
    assert events[2]['tag']=='退出后收录' and events[2]['pnl_cents'] is None


def test_prior_holdings_style_not_today_trades_and_exact_reconciliation():
    prior='2026-11-03'
    day='2026-11-04'
    sectors=pd.DataFrame([['A','A','A','B']],index=[prior],columns=list('abcd'))
    prices={key:pd.DataFrame([vals],index=[day],columns=list('abcd')) for key,vals in
            [('close',[9,10,10,11]),('preclose',[10]*4)]}
    journal=dict(positions=[dict(date=prior,instrument='a',market_value_cents=10000),
                            dict(date=day,instrument='d',market_value_cents=50000)])
    ctx=dict(initial_cash_cents=10000,daily=[dict(date=day,pnl_cents=-1003)],
             fills=[dict(exec_date=day,commission_cents=3,stamp_tax_cents=0,impact_cents=0,slippage_cents=0)])
    rows=diag.day_style(ctx,journal,dict(prior=[prior],sector=sectors,prices=prices))
    assert rows[0]['lead']=='A' and rows[0]['selection']==pytest.approx(-.1)
    assert rows[0]['size_coverage']==0 and rows[0]['small_weight'] is None
    parts=diag.bridge(ctx,rows)
    assert parts['selection']==-1000 and parts['execution']==-3
    assert sum(parts.values())==-1003 and parts['other']==0
