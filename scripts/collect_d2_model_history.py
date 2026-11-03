"""Capture the frozen D2 context roster, full raw history and original responses."""
from __future__ import annotations
import argparse, json, sys, threading, time
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import requests
from scripts.collect_frozen_akshare import MOD, normalize, attach_factor
from scripts.run_d2_factor_learning import load_pack
from certalpha.public_factor_catalog import file_sha
from certalpha.d2_input_assembly import history_requirement

def write(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--models',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--start',default='2024-01-01');p.add_argument('--end',required=True)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=a.resume)
    manifest,pack=load_pack(a.inputs);codes=pack['stocks'].tolist()
    history=history_requirement(manifest)
    models=sorted(a.models.glob('*/model.json'))
    if not models:raise ValueError('no frozen models')
    union=set()
    for path in models:
        m=json.loads(path.read_text(encoding='utf-8'))
        if m['feature_contract_sha256']!=manifest['feature_contract_sha256'] or set(m['stocks'])-set(codes):raise ValueError('model/context mismatch')
        union.update(m['stocks'])
    plan=dict(context_stocks=codes,model_union=sorted(union),start=a.start,end=a.end,
        models={str(p.resolve()):file_sha(p) for p in models},input_manifest_sha256=file_sha(a.inputs/'manifest.json'),
        observed_at=datetime.now(timezone.utc).isoformat(),minimum_warmup_sessions=history['warmup_sessions'],history_requirement=history,
        adjustment='raw OHLC plus separately archived Sina hfq factors; NOT CSMAR total-return equivalence',
        production_use_allowed=False,independent_evaluation=False)
    if (a.out/'plan.json').exists():
        old=json.loads((a.out/'plan.json').read_text(encoding='utf-8'))
        if any(old[k]!=plan[k] for k in ('context_stocks','model_union','start','end','models','input_manifest_sha256')):raise ValueError('resume binding mismatch')
    else:write(a.out/'plan.json',plan)
    decoder=MOD.py_mini_racer.MiniRacer();decoder.eval(MOD.hk_js_decode);lock=threading.Lock()
    def get(url,folder,name):
        r=requests.get(url,timeout=(8,35));(folder/(name+'.body')).write_bytes(r.content)
        write(folder/(name+'.json'),dict(url=r.url,status=r.status_code,sha256=file_sha(folder/(name+'.body')),received_at=datetime.now(timezone.utc).isoformat()))
        r.raise_for_status();return r
    r=get('https://finance.sina.com.cn/realstock/company/klc_td_sh.txt',a.out,'calendar')
    sessions=decoder.call('d',r.text.split('=')[1].split(';')[0].replace('"',''))
    dates=pd.DatetimeIndex(pd.to_datetime(sessions,utc=True)).tz_localize(None).normalize()
    dates=dates[(dates>=a.start)&(dates<=a.end)].sort_values().unique()
    if len(dates)<=history['warmup_sessions'] or str(dates[-1].date())!=a.end:raise ValueError('calendar insufficient or end is not a session')
    write(a.out/'sessions.json',dates.strftime('%Y-%m-%d').tolist())
    def fetch(code):
        folder=a.out/'stocks'/code;folder.mkdir(parents=True,exist_ok=a.resume);errors=[]
        if a.resume and (folder/'receipt.json').exists():
            receipt=json.loads((folder/'receipt.json').read_text(encoding='utf-8'))
            if file_sha(folder/'bars.parquet')!=receipt['sha256']:raise ValueError('resume receipt hash mismatch')
            return code,pd.read_parquet(folder/'bars.parquet'),None
        request_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
        symbol=('sh' if code.startswith('6') else 'bj' if code.startswith(('4','8','9')) else 'sz')+code
        for attempt in range(3):
            try:
                r=get(MOD.zh_sina_a_stock_hist_url.format(symbol),folder,f'bars_{request_id}_{attempt}')
                with lock:records=decoder.call('d',r.text.split('=')[1].split(';')[0].replace('"',''))
                f=normalize(records,a.start,a.end)
                if not np.isfinite(f[['open','high','low','close','volume','amount']].to_numpy()).all():raise ValueError('nonfinite source prices')
                r=get(MOD.zh_sina_a_stock_hfq_url.format(symbol),folder,f'factor_{request_id}_{attempt}')
                factors=json.loads(r.text[r.text.index('{'):r.text.rindex('}')+1])['data']
                f=attach_factor(f,factors);f['instrument']=code;f.to_parquet(folder/'bars.parquet',index=False)
                write(folder/'receipt.json',dict(rows=len(f),latest=str(f.date.max().date()),sha256=file_sha(folder/'bars.parquet'),attempt_errors=errors))
                return code,f,None
            except Exception as exc:errors.append(type(exc).__name__+': '+str(exc));time.sleep(.4)
        write(folder/'failure.json',dict(errors=errors));return code,None,errors[-1]
    frames=[];errors={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,result in enumerate(as_completed([pool.submit(fetch,c) for c in codes]),1):
            code,f,error=result.result()
            if error:errors[code]=error
            else:frames.append(f)
            if i%20==0:print('capture',i,'/',len(codes),'failed',len(errors),flush=True)
    if not frames:raise ValueError('all sources failed')
    bars=pd.concat(frames,ignore_index=True);bars.to_parquet(a.out/'bars.parquet',index=False)
    fields=['open','high','low','close','volume','amount','adjustment_factor']
    panel=pd.concat({k:bars.pivot(index='date',columns='instrument',values=k).reindex(index=dates,columns=codes) for k in fields},axis=1)
    panel.columns.names=['field','code'];panel.to_parquet(a.out/'market_panel.parquet')
    counts=panel['close'].notna().sum();latest=panel['close'].iloc[-1].notna()
    write(a.out/'report.json',dict(status='CAPTURED_FOR_INPUT_VALIDATION',requested=len(codes),successful=len(frames),failed=errors,
        sessions=len(dates),rows=len(bars),latest_covered=int(latest.sum()),latest_missing=latest.index[~latest].tolist(),
        insufficient_history=counts[counts<history['warmup_sessions']].to_dict(),missing_dates={c:dates[panel['close'][c].isna()].strftime('%Y-%m-%d').tolist() for c in codes if panel['close'][c].isna().any()},
        panel_sha256=file_sha(a.out/'market_panel.parquet'),bars_sha256=file_sha(a.out/'bars.parquet'),production_use_allowed=False,trading_authorized=False,
        unresolved=['CSMAR adjustment equivalence','point-in-time membership for frozen context','missing rows need suspension/delisting classification']))
    print(str(a.out/'report.json'),flush=True)
if __name__=='__main__':main()
