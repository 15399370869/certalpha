from datetime import datetime, timedelta, timezone
import pytest
from certalpha import web_mcp_quote as service


def stock(code, name):
    return dict(thscode=code, name=name, asset_type='a-share')


def test_user_choice_before_price_request(monkeypatch):
    def meta(domain, tool, args):
        assert (domain,tool,args['asset_type']) == ('meta','get_meta_tickers_search','a-share')
        return {'data':{'item':[stock('000001.SZ','平安银行'), stock('601318.SH','中国平安')]}}
    monkeypatch.setattr(service,'mcp_call',meta)
    assert len(service.quote('平安')['choices']) == 2


def test_latest_quote_preserves_vendor_time_and_identity(monkeypatch):
    ready = datetime.now(timezone.utc) - timedelta(days=2)
    stamp = int(ready.timestamp()*1000)
    row = dict(thscode='600519.SH',last_price=10.1,prev_price=10,open_price=10,low_price=10,
               high_price=10.2,price_change=.1,price_change_ratio_pct=1,volume=102)
    def call(domain, tool, args):
        if domain == 'meta':
            assert args['q'] == '600519'
            return {'data':{'item':[stock('600519.SH','贵州茅台')]}}
        assert (tool,args) == ('get_a_share_prices_snapshot',{'thscodes':'600519.SH'})
        return {'code':0,'request_id':'test','data':{'timestamp':stamp,'item':[row]}}
    monkeypatch.setattr(service,'mcp_call',call)
    snap = service.quote('600519')
    assert snap['age_seconds'] > 900 and snap['quote']['last_price']==10.1
    assert datetime.fromisoformat(snap['ready_at']).timestamp() == stamp / 1000
    row['thscode']='000001.SZ'
    with pytest.raises(service.QuoteUnavailable): service.quote('600519')


def test_invalid_query_never_calls_vendor(monkeypatch):
    monkeypatch.setattr(service,'mcp_call',lambda *a:pytest.fail('unexpected vendor call'))
    for bad in ('  ', None, [], 'a'*41):
        with pytest.raises(ValueError): service.quote(bad)
