"""Current Shanghai/Shenzhen A-share bulk observations; no Beijing/delisted requests.

Each source runs in one bounded child process. Preserve wire replies and failures;
query success is not historical PIT certification or all-field state coverage.
"""
import argparse,json,os,subprocess,sys,hashlib
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
QUERIES={'sh_main':('stock_info_sh_name_code',{'symbol':'主板A股'}),
    'sh_star':('stock_info_sh_name_code',{'symbol':'科创板'}),
    'sz':('stock_info_sz_name_code',{'symbol':'A股列表'}),
    'st':('stock_zh_a_st_em',{}),'suspension':('stock_tfp_em',{}),
    'limit_up':('stock_zt_pool_em',{}),'limit_down':('stock_zt_pool_dtgc_em',{}),
    'baostock_states':None}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def save(p,v):
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False,default=str)
def worker(a):
    folder=a.out/a.worker;folder.mkdir(parents=True,exist_ok=False)
    if a.deps:sys.path.insert(0,str(a.deps))
    if a.worker=='baostock_states':
        import socket;socket.setdefaulttimeout(40)
        import baostock as bs
        login=bs.login()
        if login.error_code!='0':raise ValueError(login.error_msg)
        try:
            q=bs.query_all_stock(day=a.day);rows=[]
            while q.error_code=='0' and q.next():rows.append(q.get_row_data())
            save(folder/'data.json',{'source':'Baostock query_all_stock','requested_day':a.day,
                'columns':q.fields,'rows':rows,'error_code':q.error_code,'error_msg':q.error_msg,'retrieved_at':now()})
            if q.error_code!='0':raise ValueError(q.error_msg)
        finally:bs.logout()
    else:
        import requests
        original=requests.sessions.Session.request;counter=0
        def request(session,method,url,**kwargs):
            nonlocal counter
            kwargs['timeout']=(10,25)
            response=original(session,method,url,**kwargs);counter+=1
            path=folder/f'wire_{counter:03d}.body';path.write_bytes(response.content)
            save(folder/f'wire_{counter:03d}.json',{'url':response.url,'status':response.status_code,
                'sha256':sha(path),'retrieved_at':now()})
            return response
        requests.sessions.Session.request=request
        import akshare as ak
        name,params=QUERIES[a.worker];params=dict(params)
        if a.worker in ('suspension','limit_up','limit_down'):params['date']=a.day.replace('-','')
        frame=getattr(ak,name)(**params)
        save(folder/'data.json',{'source':'AKShare/'+name,'sdk_version':ak.__version__,'parameters':params,
            'retrieved_at':now(),'table':json.loads(frame.to_json(orient='split',date_format='iso',force_ascii=False))})
    save(folder/'success.json',{'status':'CAPTURED','data_sha256':sha(folder/'data.json'),'retrieved_at':now()})
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--day',required=True)
    p.add_argument('--deps',type=Path);p.add_argument('--worker',choices=QUERIES);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.worker:return worker(a)
    a.out.mkdir(parents=True,exist_ok=a.resume);results=[]
    for key in QUERIES:
        target=a.out/key
        if (target/'success.json').exists():
            prior=json.loads((target/'success.json').read_text(encoding='utf-8'))
            if prior['data_sha256']!=sha(target/'data.json'):raise ValueError('captured bytes changed')
            results.append({'query':key,'status':'ALREADY_CAPTURED'});continue
        if target.exists():
            results.append({'query':key,'status':'FAILED_PREVIOUS_CAPTURE_RETAINED'});continue
        cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--out',str(a.out.resolve()),'--day',a.day,'--worker',key]
        if a.deps:cmd+=['--deps',str(a.deps)]
        try:
            result=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=150,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),env={**os.environ,'PYTHONIOENCODING':'utf-8'})
            row={'query':key,'status':'CAPTURED' if result.returncode==0 else 'FAILED','returncode':result.returncode,
                'stdout':result.stdout,'stderr':result.stderr}
        except subprocess.TimeoutExpired:row={'query':key,'status':'TIMEOUT_150_SECONDS'}
        save(a.out/(key+'_attempt.json'),row);results.append(row);print(key,row['status'],flush=True)
    save(a.out/('collection_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'.json'),
        {'day':a.day,'scope':'CURRENT_SH_SZ_A_SHARES_NO_BJ_NO_DELISTED','results':results,
         'source_vintage':'current_query_not_historical_publication',
         'files_sha256':{str(p.relative_to(a.out)):sha(p) for p in a.out.rglob('*') if p.is_file()}})
if __name__=='__main__':main()
