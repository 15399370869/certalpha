"""Bounded MCP collector for the frozen roster; original JSON retained, no prediction publish."""
from pathlib import Path
import argparse, hashlib, json, os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd
import requests
from certalpha.hithink_increment import envelope, normalize_raw


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def credential():
    key=os.environ.get('HITHINK_FINANCE_API_KEY')
    if key:return key
    # Scheduled tasks inherit the service environment, not the freshly edited
    # user environment; read the persisted User value without printing it.
    if os.name=='nt':
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,'Environment') as handle:
                value,_=winreg.QueryValueEx(handle,'HITHINK_FINANCE_API_KEY')
            if value:return str(value)
        except (OSError, ValueError):pass
    p=Path(os.environ.get('APPDATA',''))/'hithink-finance/credentials.env'
    if p.is_file():
        for line in p.read_text(encoding='utf-8-sig').splitlines():
            k,sep,v=line.partition('=')
            if sep and k.strip()=='HITHINK_FINANCE_API_KEY':return v.strip().strip('"\'')
    raise RuntimeError('configured Hithink credential missing')


class MCP:
    def __init__(self,domain):
        self.session=requests.Session();self.url='https://fuyao.aicubes.cn/mcp/'+domain;self.n=0
        self.session.headers.update({'X-api-key':credential(),'Accept':'application/json, text/event-stream'})
        self.rpc('initialize',{'protocolVersion':'2024-11-05','capabilities':{},'clientInfo':{'name':'certalpha-bound-collector','version':'1'}})
        self.session.post(self.url,json={'jsonrpc':'2.0','method':'notifications/initialized'},timeout=(10,45)).raise_for_status()
    def rpc(self,method,params):
        self.n+=1
        response=self.session.post(self.url,json={'jsonrpc':'2.0','id':self.n,'method':method,'params':params},timeout=(10,60))
        response.raise_for_status()
        if response.headers.get('Mcp-Session-Id'):self.session.headers['Mcp-Session-Id']=response.headers['Mcp-Session-Id']
        if 'text/event-stream' in response.headers.get('content-type',''):
            items=[json.loads(line[5:].strip()) for line in response.text.splitlines() if line.startswith('data:')]
            matches=[x for x in items if x.get('id')==self.n]
            if len(matches)!=1:raise ValueError('ambiguous MCP response')
            body=matches[0]
        else:body=response.json()
        if 'error' in body:raise ValueError('MCP RPC error: '+str(body['error'].get('code')))
        return body['result']
    def call(self,name,args):return self.rpc('tools/call',{'name':name,'arguments':args})


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--start',default='2026-08-01');p.add_argument('--end',default='2026-11-02');p.add_argument('--limit',type=int)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    codes=json.loads(a.plan.read_text(encoding='utf-8'))['context_stocks'];codes=codes[:a.limit] if a.limit else codes
    meta=MCP('meta');catalog=meta.call('get_meta_tickers_list',{'asset_type':'a-share','limit':10000,'offset':0})
    save(a.out/'catalog.json',catalog);items=envelope(catalog)['data']['item']
    if len(items)>=10000:raise ValueError('catalog pagination required')
    mapping={x['ticker']:x['thscode'] for x in items}
    save(a.out/'request.json',{'codes':codes,'start':a.start,'end':a.end,'plan_sha256':hashlib.sha256(a.plan.read_bytes()).hexdigest(),
        'observed_at':datetime.now(timezone.utc).isoformat(),'source':'HITHINK_MCP','adjustments':['none','backward'],'production_use_allowed':False})
    local=threading.local()
    def one(code):
        folder=a.out/code;folder.mkdir();frames=[]
        try:
            if code not in mapping:raise ValueError('not in current upstream catalog; lifecycle review required')
            if not hasattr(local,'client'):local.client=MCP('a-share')
            client=local.client
            for adjust in ('none','backward'):
                args={'thscode':mapping[code],'interval':'1d','adjust':adjust,
                    'start':int(pd.Timestamp(a.start,tz='Asia/Shanghai').timestamp()*1000),
                    'end':int((pd.Timestamp(a.end,tz='Asia/Shanghai')+pd.Timedelta(hours=23,minutes=59,seconds=59)).timestamp()*1000)}
                result=client.call('get_a_share_prices_historical',args);save(folder/(adjust+'.json'),{'request':args,'response':result})
                body=envelope(result)
                if adjust=='none':
                    raw=normalize_raw(body,code,a.start,a.end);raw.to_parquet(folder/'raw.parquet',index=False)
                time.sleep(.15)
            args={'thscode':mapping[code],'from':a.start,'to':a.end}
            result=client.call('get_a_share_corporate_actions_adjustment_factors',args);save(folder/'actions.json',{'request':args,'response':result})
            try:
                action_body=envelope(result)
                action_status='EVENTS_RETURNED' if action_body['data']['item'] else 'EMPTY_RESPONSE_NOT_COVERAGE_PROOF'
            except ValueError:
                action_status='UNAVAILABLE_NOT_ZERO_EVENTS'
            return {'code':code,'status':'CAPTURED','rows':len(raw),'latest':raw.date.max() if len(raw) else None,'action_status':action_status}
        except Exception as exc:
            # Never include request headers or credentials in failure receipts.
            err={'code':code,'status':'FAILED','error_type':type(exc).__name__,'detail':str(exc)[:350]}
            save(folder/'failure.json',err);return err
    results=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(one,c) for c in codes]):
            results.append(future.result());print(json.dumps(results[-1]),flush=True)
    frames=[pd.read_parquet(a.out/r['code']/'raw.parquet') for r in results if r['status']=='CAPTURED']
    if frames:pd.concat(frames,ignore_index=True).to_parquet(a.out/'raw_bars.parquet',index=False)
    hashes={str(p.relative_to(a.out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in a.out.rglob('*') if p.is_file()}
    save(a.out/'receipt.json',{'results':sorted(results,key=lambda r:r['code']),'files_sha256':hashes,'production_use_allowed':False,
        'raw_volume_unit':'shares','amount_unit':'CNY','backward_price_and_volume':'diagnostic only; never splice into frozen CSMAR model'})


if __name__=='__main__':main()
