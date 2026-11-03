"""AKShare / Hithink MCP fallback snapshots, with explicit admission gaps."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from certalpha.forward_financial_snapshots import save, sha
from certalpha.hithink_increment import envelope


def normalize(records, source, codes):
    mapping = (dict(code='ticker',open='open_price',high='high_price',low='low_price',close='last_price',
                    preclose='prev_price',volume='volume',amount='turnover') if source=='hithink' else
               dict(code='代码',open='今开',high='最高',low='最低',close='最新价',preclose='昨收',volume='成交量',amount='成交额'))
    rows=[];seen=set()
    for item in records:
        code=str(item.get(mapping['code'],''))
        if code not in codes:continue
        if code in seen:raise ValueError('duplicate snapshot security '+code)
        seen.add(code);row={'code':code,'source':source,'raw_adjustment':'none'}
        reasons=[]
        for field,key in mapping.items():
            if field=='code':continue
            value=item.get(key)
            try:
                value=float(value)
                if not math.isfinite(value):raise ValueError()
                if field=='volume' and source=='akshare':value*=100 # Eastmoney lots -> shares
                row[field]=value
            except (TypeError,ValueError):row[field]=None;reasons.append('UNKNOWN_'+field.upper())
        if all(row[k] is not None for k in ('open','high','low','close')):
            if not 0<row['low']<=min(row['open'],row['close'])<=max(row['open'],row['close'])<=row['high']:
                reasons.append('INVALID_OHLC_OR_SUSPENSION_REQUIRES_STATUS')
        if any(row[k] is not None and row[k]<0 for k in ('volume','amount')):
            reasons.append('INVALID_VOLUME_OR_AMOUNT')
        row.update(reasons=reasons,individual_trade_date_verified=False,production_use_allowed=False)
        rows.append(row)
    return rows


def compare(left,right):
    lookup={r['code']:r for r in right};issues=[];pairs=0
    for row in left:
        other=lookup.get(row['code'])
        if other is None:continue
        pairs+=1
        for field in ('open','high','low','close','preclose','volume','amount'):
            a,b=row[field],other[field]
            tolerance=.011 if field not in ('volume','amount') else (100 if field=='volume' else max(1,abs(a or 0)*.0001))
            if a is None or b is None or abs(a-b)>tolerance:
                issues.append(dict(code=row['code'],field=field,akshare=a,hithink=b,tolerance=tolerance))
    return dict(paired_stocks=pairs,differences=issues,diagnostic_only=True)


def worker(a):
    a.out.mkdir(parents=True,exist_ok=True)
    if a.worker=='akshare':
        import requests
        original=requests.sessions.Session.request;counter=0
        def request(session,method,url,**kwargs):
            nonlocal counter
            kwargs['timeout']=(10,20)
            r=original(session,method,url,**kwargs);counter+=1
            wire=a.out/f'wire_{counter}.body';wire.write_bytes(r.content)
            save(wire.with_suffix('.json'),dict(url=r.url,status=r.status_code,sha256=sha(wire)))
            return r
        requests.sessions.Session.request=request
        import akshare as ak
        frame=ak.stock_zh_a_spot_em()
        records=json.loads(frame.to_json(orient='records',force_ascii=False))
        save(a.out/'response.json',dict(endpoint='AKShare/stock_zh_a_spot_em',sdk_version=ak.__version__,records=records))
    else:
        from collect_hithink_d2_increment import MCP
        meta=MCP('meta');mapping={};offset=0
        while True:
            result=meta.call('get_meta_tickers_list',{'asset_type':'a-share','limit':10000,'offset':offset})
            save(a.out/f'catalog_{offset}.json',result)
            items=envelope(result)['data']['item']
            for item in items:
                key=(item['ticker'],item['exchange'])
                if key in mapping and mapping[key]!=item['thscode']:raise ValueError('ambiguous catalog security')
                mapping[key]=item['thscode']
            if len(items)<10000:break
            offset+=10000
            if offset>30000:raise ValueError('unexpected catalog size')
        roster=json.loads(a.roster.read_text(encoding='utf-8'))['roster']
        codes=[mapping[(r['code'],r['exchange'])] for r in roster if (r['code'],r['exchange']) in mapping]
        client=MCP('a-share');records=[]
        # Some deployments enumerate only a small default set. Explicit batches
        # are bound to the exchange roster and resolved upstream catalog instead.
        for offset in range(0,len(codes),50):
            args={'thscodes':','.join(codes[offset:offset+50])}
            response=client.call('get_a_share_prices_snapshot',args)
            save(a.out/f'page_{offset}.json',dict(request=args,response=response))
            body=envelope(response);batch=body['data']['item']
            if any(r['thscode'] not in codes[offset:offset+50] for r in batch):raise ValueError('snapshot response outside request')
            records.extend(batch)
            time.sleep(.1)
        save(a.out/'response.json',dict(endpoint='HITHINK_MCP/get_a_share_prices_snapshot',records=records))
    stamp=datetime.now(timezone.utc).isoformat()
    from zoneinfo import ZoneInfo
    if datetime.fromisoformat(stamp).astimezone(ZoneInfo('Asia/Shanghai')).date().isoformat()!=a.day:
        raise ValueError('snapshot crossed observation day')
    roster=json.loads(a.roster.read_text(encoding='utf-8'))['roster'];codes={r['code'] for r in roster}
    rows=normalize(records,a.worker,codes)
    save(a.out/'normalized.json',dict(day=a.day,observed_at_utc=stamp,rows=rows,
        requested=len(codes),captured=len(rows),missing=sorted(codes-{r['code'] for r in rows}),
        source=a.worker,production_use_allowed=False))
    save(a.out/'success.json',dict(day=a.day,roster_sha256=sha(a.roster),
        files={p.name:sha(p) for p in a.out.iterdir() if p.is_file() and p.name!='worker.log'}))


def main():
    p=argparse.ArgumentParser();p.add_argument('--day',required=True);p.add_argument('--roster',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--worker',choices=['akshare','hithink'])
    a=p.parse_args();a.out=a.out.resolve();a.roster=a.roster.resolve()
    if a.worker:worker(a);return 0
    from zoneinfo import ZoneInfo
    if a.day!=datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat():raise ValueError('fallback cannot backfill prior days')
    if json.loads(a.roster.read_text(encoding='utf-8'))['day']!=a.day:raise ValueError('roster day mismatch')
    run=a.out/('attempt_'+str(time.time_ns()));run.mkdir(parents=True)
    results={};normalized={}
    for source in ('akshare','hithink'):
        folder=run/source;folder.mkdir()
        cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--day',a.day,'--roster',str(a.roster),'--out',str(folder),'--worker',source]
        with (folder/'worker.log').open('w',encoding='utf-8') as log:
            try:
                child=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=120 if source=='akshare' else 300,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),env={**os.environ,'PYTHONIOENCODING':'utf-8'})
                if child.returncode:raise ValueError('provider failed; see worker.log')
                receipt=json.loads((folder/'success.json').read_text(encoding='utf-8'))
                if not all(sha(folder/n)==h for n,h in receipt['files'].items()):raise ValueError('fallback bytes changed')
                data=json.loads((folder/'normalized.json').read_text(encoding='utf-8'));normalized[source]=data['rows']
                results[source]={k:v for k,v in data.items() if k!='rows'}
            except (ValueError,subprocess.TimeoutExpired) as exc:
                results[source]={'status':'FAILED','reason':str(exc),'path':str(folder)}
                save(folder/'failure.json',results[source])
    comparison=compare(normalized['akshare'],normalized['hithink']) if len(normalized)==2 else None
    if comparison:save(run/'comparison.json',comparison)
    report=dict(day=a.day,results=results,comparison_path=str(run/'comparison.json') if comparison else None,
        status='FALLBACK_CAPTURED_NOT_EXECUTION_QUALIFIED' if normalized else 'FALLBACK_UNAVAILABLE',
        unresolved=['PER_SECURITY_TRADE_DATE_AND_TRADE_STATUS','CSMAR_TOTAL_RETURN_HISTORY_AND_ACTION_COVERAGE',
                    'DIVIDEND_PAYMENT_AND_SHARE_AVAILABILITY_DATES'],production_use_allowed=False,run_path=str(run))
    save(run/'result.json',report)
    tmp=a.out/'latest.tmp';tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,a.out/'latest.json')
    print(json.dumps({'status':report['status'],'results':{k:{n:v for n,v in r.items() if n!='missing'} for k,r in results.items()},
                      'report':str(a.out/'latest.json')},ensure_ascii=False))
    return 0 if normalized else 2


if __name__=='__main__':raise SystemExit(main())
