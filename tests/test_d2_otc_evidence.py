import numpy as np
import pytest
from certalpha.d2_otc_evidence import daily_evidence
from certalpha.d2_research_ledger import replay

def fixture():
    body=dict(rc=0,data=dict(code='400239',klines=['2024-10-23,0.36,0.36,0.36,0.36,35427,1275372','2024-10-25,0.36,0.36,0.36,0.36,0,0']))
    manifest=dict(request=dict(fqt=0),requested_start='2024-08-16',requested_end='2025-12-31',source_page='provider-page',response_sha256='source-hash',retrieved_at='2026-11-06')
    return body,manifest

def test_no_trade_and_missing_dates_never_carry_otc_price():
    b,m=fixture();rows=daily_evidence(['2024-10-23','2024-10-24','2024-10-25'],b,m)
    assert rows[0]['evidence_state']=='OBSERVED_MARKET_PRICE'
    assert 'OTC_NOT_MAINBOARD_EQUIVALENT' in rows[0]['quality_flags']
    assert rows[0]['liquidity_quality'].startswith('LIMITED_OTC')
    assert all(r['evidence_state']=='UNKNOWN' and r['observed_market_price'] is None for r in rows[1:])
    assert not any(r['execution_evidence'] for r in rows)

def test_adjusted_or_duplicate_prices_rejected():
    b,m=fixture();m['request']['fqt']=1
    with pytest.raises(ValueError):daily_evidence(['2024-10-23'],b,m)
    m['request']['fqt']=0;b['data']['klines'].append(b['data']['klines'][0])
    with pytest.raises(ValueError):daily_evidence(['2024-10-23'],b,m)

def test_zero_trade_with_missing_ohlc_is_unknown():
    b,m=fixture();b['data']['klines']=['2024-10-23,-,-,-,-,0,0']
    r=daily_evidence(['2024-10-23'],b,m)[0]
    assert r['evidence_state']=='UNKNOWN' and r['observed_market_price'] is None

def test_observed_otc_price_does_not_create_fill_or_known_nav():
    dates=['2024-10-21','2024-10-22','2024-10-23','2024-10-24'];a=np.array([[10.],[10.],[np.nan],[np.nan]])
    d=np.array([[False],[False],[True],[True]]);s=np.zeros_like(d)
    b,m=fixture();e=daily_evidence(dates,b,m)
    r=replay(dates,['002280'],np.ones_like(a),a,a,~d,s,d,top_k=1,otc_evidence=e)
    held=[p for p in r['positions'] if p['date']=='2024-10-23'][0]
    assert held['price_evidence_state']=='OBSERVED_MARKET_PRICE' and held['observed_market_price']==.36
    assert held['mark'] is None and held['value'] is None
    assert r['days'][-1]['nav'] is None
    assert r['days'][-1]['decision_status']=='BLOCKED_UNPRICED_PRIOR_EQUITY'
    assert len(r['fills'])==1 and r['summary']['net_return'] is None
