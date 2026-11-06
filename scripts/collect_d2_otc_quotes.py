"""Archive a provider's raw OTC daily bars; no price carry or execution inference."""
import argparse,json,time
from datetime import datetime,timezone
from pathlib import Path
import requests
from certalpha.public_factor_catalog import file_sha

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--code',default='400239');p.add_argument('--start',default='2024-08-16');p.add_argument('--end',required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    params=dict(secid='0.'+a.code,klt=101,fqt=0,beg=a.start.replace('-',''),end=a.end.replace('-',''),
                fields1='f1,f2,f3,f4,f5,f6,f7',fields2='f51,f52,f53,f54,f55,f56,f57,f58,f59,f60')
    url='https://push2his.eastmoney.com/api/qt/stock/kline/get'
    for attempt in range(3):
        try:
            response=requests.get(url,params=params,timeout=(10,30));(a.out/f'response_{attempt}.body').write_bytes(response.content)
            response.raise_for_status();body=response.json()
            if body.get('rc')!=0 or body.get('data',{}).get('code')!=a.code:raise ValueError('OTC business/identity failure')
            break
        except (requests.RequestException,ValueError):
            if attempt==2:raise
            time.sleep(attempt+1)
    (a.out/'response.json').write_text(json.dumps(body,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest=dict(schema='d2-otc-capture/v1',provider='Eastmoney public OTC quote page',market='NEEQ_DELISTED_BOARD',
        endpoint=url,request=params,source_page='https://xinsanban.eastmoney.com/QuoteCenter/'+a.code+'.html',
        source_script='https://xinsanban.eastmoney.com/content/js/quotecenter/stock.js',
        requested_start=a.start,requested_end=a.end,retrieved_at=datetime.now(timezone.utc).isoformat(),
        response_sha256=file_sha(a.out/'response.json'),fields=['date','open','close','high','low','volume_provider_units','amount_cny','amplitude','change_percent','change'],
        price_type='UNADJUSTED_DAILY_LAST_TRADE_AGGREGATE',volume_unit='PROVIDER_UNITS_NOT_INDEPENDENTLY_VERIFIED',
        exchange_tick_verification=False,execution_evidence=False)
    (a.out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(code=a.code,rows=len(body['data'].get('klines',[])),name=body['data'].get('name'))))
