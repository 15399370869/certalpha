"""Capture exchange lists and supplier page source for B-line semantic review."""
from pathlib import Path
from datetime import datetime,timezone
import io,json,re
from urllib.parse import urljoin
import requests,pandas as pd
from certalpha.daily_sim_campaign import save_new,sha

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'certalpha_runs/parallel_abcd_20261030/B'
OUT=BASE/'authoritative_runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')

def get(key,url,params=None,referer=None):
    r=requests.get(url,params=params,headers={'User-Agent':'Mozilla/5.0','Referer':referer or 'https://www.sse.com.cn/'},timeout=(5,18))
    p=OUT/(key+'.body');p.write_bytes(r.content)
    save_new(OUT/(key+'.json'),{'url':r.url,'status_code':r.status_code,'observed_at_utc':datetime.now(timezone.utc).isoformat(),'sha256_body':sha(p)})
    r.raise_for_status();return r

def main():
    OUT.mkdir(parents=True)
    for market in ('1','8'):
        try:
            r=get('sse_'+market,'https://query.sse.com.cn/sseQuery/commonQuery.do',{'STOCK_TYPE':market,'sqlId':'COMMON_SSE_CP_GPJCTPZ_GPLB_GP_L','COMPANY_STATUS':'2,4,5,7,8','type':'inParams','isPagination':'true','pageHelp.pageSize':10000,'pageHelp.pageNo':1})
            rows=r.json()['result'];pd.DataFrame(rows).to_parquet(OUT/('sse_'+market+'.parquet'),index=False)
            print('SSE',market,'rows',len(rows),'keys',list(rows[0]),flush=True)
        except Exception as exc:save_new(OUT/('sse_'+market+'_failure.json'),{'error':str(exc)})
    try:
        r=get('szse','https://www.szse.cn/api/report/ShowReport',{'SHOWTYPE':'xlsx','CATALOGID':'1110','TABKEY':'tab1'},'https://www.szse.cn/')
        frame=pd.read_excel(io.BytesIO(r.content));frame.to_parquet(OUT/'szse.parquet',index=False)
        print('SZSE',len(frame),frame.columns.tolist(),flush=True)
    except Exception as exc:save_new(OUT/'szse_failure.json',{'error':str(exc)})
    for key,url in [('tencent_page','https://gu.qq.com/sh600018/gp'),('sse_risk_page','https://www.sse.com.cn/assortment/stock/list/risk/'),('sse_suspend_page','https://www.sse.com.cn/disclosure/dealinstruc/suspension/')]:
        try:
            r=get(key,url);sources=re.findall(r'<script[^>]+src=[\"\x27]([^\"\x27]+)',r.text)
            save_new(OUT/(key+'_scripts.json'),{'scripts':[urljoin(url,s) for s in sources]})
            print(key,len(r.content),'scripts',sources[-12:],flush=True)
        except Exception as exc:save_new(OUT/(key+'_failure.json'),{'error':str(exc)})
    (BASE/'authority_probe_latest.json').write_text(json.dumps({'run':str(OUT.resolve())}),encoding='utf8')
    print('OUT',str(OUT.resolve()),flush=True)

if __name__=='__main__':main()
