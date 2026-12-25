"""Versioned AKShare/Sina download; never alter CSMAR or backdate observations."""
import argparse,importlib,json,re,time,threading,hashlib,inspect
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone,timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests
import akshare as ak
from certalpha.daily_sim_campaign import save_new,verified,sha
from certalpha.csmar_loader import CSMAR_DIR

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'certalpha_runs/frozen_pool_market'
OLD=ROOT/'certalpha_runs/csmar_dividend_refresh_20261030/fractional_simulation_v1'
MOD=importlib.import_module(ak.stock_zh_a_daily.__module__)

def normalize(records,start,end):
    f=pd.DataFrame(records)
    needed=['date','open','high','low','close','volume','amount']
    if set(needed)-set(f):raise ValueError('upstream raw schema missing')
    f['date']=pd.to_datetime(f.date,utc=True).dt.tz_localize(None).dt.normalize()
    f=f[f.date.between(pd.Timestamp(start),pd.Timestamp(end))].copy()
    if f.empty or f.date.duplicated().any():raise ValueError('empty or duplicate source dates')
    for name in needed[1:]:f[name]=pd.to_numeric(f[name],errors='coerce')
    bad=(f[['open','high','low','close']]<=0).any(axis=1)|(f[['volume','amount']]<0).any(axis=1)
    bad|=(f.high<f[['open','close','low']].max(axis=1))|(f.low>f[['open','close','high']].min(axis=1))
    if bad.any():raise ValueError('invalid OHLC or negative volume/amount')
    return f[needed].sort_values('date')

def attach_factor(frame,records):
    factor=pd.DataFrame(records).rename(columns={'d':'date','f':'adjustment_factor'})
    factor['date']=pd.to_datetime(factor.date);factor['adjustment_factor']=pd.to_numeric(factor.adjustment_factor,errors='coerce')
    if factor.date.duplicated().any() or (factor.adjustment_factor<=0).any():raise ValueError('invalid adjustment factor')
    # Only event-state factors persist. Market rows and prices are never filled.
    return pd.merge_asof(frame.sort_values('date'),factor[['date','adjustment_factor']].sort_values('date'),on='date',direction='backward')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--start',default='2026-06-01');p.add_argument('--end');p.add_argument('--max-symbols',type=int);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    if not 1<=a.workers<=3:raise ValueError('workers must be 1..3')
    now=datetime.now(timezone.utc);local=now.astimezone(ZoneInfo('Asia/Shanghai'))
    cal=verified(OLD/'forward/collection/calendar_2026.json')
    eligible=[d for d in cal['sessions'] if d<str(local.date()) or (d==str(local.date()) and local.strftime('%H:%M')>='15:30')]
    end=a.end or max(eligible)
    if end not in eligible:raise ValueError('end must be a completed verified session')
    tag=now.strftime('%Y%m%dT%H%M%S%fZ');out=BASE/'runs'/tag;out.mkdir(parents=True)
    localdata=threading.local();original=requests.get
    decoder=MOD.py_mini_racer.MiniRacer();decoder.eval(MOD.hk_js_decode)
    decode_lock=threading.Lock()
    def capture(*args,**kwargs):
        kwargs.setdefault('timeout',(5,20));response=original(*args,**kwargs)
        folder=localdata.folder;localdata.seq+=1
        body=folder/f'http_{localdata.seq:03d}.body';body.write_bytes(response.content)
        save_new(folder/f'http_{localdata.seq:03d}.json',{'url':response.url,'status_code':response.status_code,
            'response_sha256':sha(body),'received_at_utc':datetime.now(timezone.utc).isoformat()})
        response.raise_for_status();return response
    requests.get=capture
    members_dir=out/'membership';members_dir.mkdir();localdata.folder=members_dir;localdata.seq=0
    try:
        pool_path=ROOT/'certalpha_runs/three_source_inference_v1/source_admission.json'
        pool=json.loads(pool_path.read_text(encoding='utf-8'));codes=pool['stocks']
        if len(codes)!=10 or len(set(codes))!=10:raise ValueError('frozen pool mismatch')
        save_new(members_dir/'receipt.json',{'source':'Frozen explicit 10-stock inference universe',
            'observed_at_utc':datetime.now(timezone.utc).isoformat(),'source_effective_dates':[],
            'codes':codes,'frozen_pool_path':str(pool_path),'frozen_pool_sha256':sha(pool_path),
            'current_index_membership_asserted':False,'historical_membership_backfilled':False})
        if a.max_symbols:codes=codes[:a.max_symbols]
        save_new(out/'plan.json',{'schema':'certalpha.akshare-market-backfill/v1','frozen_at_utc':now.isoformat(),
            'akshare_version':ak.__version__,'provider':'sina','start':a.start,'end':end,'codes':codes,
            'decoder':'AKShare stock_zh_a_sina.hk_js_decode and MiniRacer on original response',
            'reason':'public stock_zh_a_daily performs price ffill and row dedup; raw decoder preserves actual observations',
            'units':{'OHLC':'CNY/share raw','volume':'shares','amount':'CNY','factor':'Sina hfq multiplicative event state'},
            'code_sha256':sha(__file__),'akshare_decoder_sha256':sha(inspect.getfile(MOD)),
            'old_forward_contract_sha256':sha(OLD/'forward/contract.json'),
            'backfill_is_forward_evidence':False,'csmar_files_overwritten':False,
            'historical_pool_for_warmup':'current membership used only to request per-name history; never asserted as historical index membership'})
        def fetch(code):
            folder=out/'stocks'/code;folder.mkdir(parents=True);localdata.folder=folder;localdata.seq=0
            symbol=('sh' if code.startswith('6') else 'sz')+code
            failures=[]
            for attempt in range(2):
                try:
                    response=requests.get(MOD.zh_sina_a_stock_hist_url.format(symbol))
                    with decode_lock:
                        raw=decoder.call('d',response.text.split('=')[1].split(';')[0].replace('"',''))
                    (folder/'decoded.json').write_text(json.dumps(raw,ensure_ascii=False),encoding='utf8')
                    frame=normalize(raw,a.start,end)
                    response=requests.get(MOD.zh_sina_a_stock_hfq_url.format(symbol))
                    blob=response.text[response.text.index('{'):response.text.rindex('}')+1]
                    factors=json.loads(blob)['data']
                    frame=attach_factor(frame,factors);frame['instrument']=code
                    frame.to_parquet(folder/'bars.parquet',index=False)
                    receipt=save_new(folder/'receipt.json',{'instrument':code,'observed_at_utc':datetime.now(timezone.utc).isoformat(),
                        'sha256_bars':sha(folder/'bars.parquet'),'rows':len(frame),'latest_date':str(frame.date.max().date()),
                        'missing_cells':int(frame.isna().sum().sum()),'price_ffill':False,'missing_values_zero_filled':False,
                        'attempt_failures':failures,'source':'AKShare/Sina raw decoder'})
                    return code,frame,None
                except Exception as exc:
                    failures.append(type(exc).__name__+': '+str(exc));time.sleep(.3)
            save_new(folder/'failure.json',{'instrument':code,'errors':failures,'observed_at_utc':datetime.now(timezone.utc).isoformat()})
            return code,None,failures[-1]
        frames=[];errors={}
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for i,future in enumerate(as_completed([pool.submit(fetch,c) for c in codes]),1):
                code,f,error=future.result()
                if error:errors[code]=error
                else:frames.append(f)
                if i%25==0 or i==len(codes):print('download',i,'/',len(codes),'failed',len(errors),flush=True)
    finally:requests.get=original
    if not frames:raise ValueError('no valid downloaded histories')
    bars=pd.concat(frames,ignore_index=True);bars.to_parquet(out/'bars.parquet',index=False)
    dates=pd.DatetimeIndex([d for d in cal['sessions'] if a.start<=d<=end]);panel={}
    for field in ('open','high','low','close','volume','amount','adjustment_factor'):
        panel[field]=bars.pivot(index='date',columns='instrument',values=field).reindex(index=dates,columns=codes)
    wide=pd.concat(panel,axis=1);wide.columns.names=['field','code'];wide.to_parquet(out/'market_panel.parquet')
    # Cross-source audit uses same security/date raw quotes, never their unrelated factor levels.
    files=sorted((Path(CSMAR_DIR)/'TRD_Dalyr').glob('2026*.parquet'))
    cs=pd.concat([pd.read_parquet(p,columns=['Stkcd','Trddt','Opnprc','Hiprc','Loprc','Clsprc','Dnshrtrd','Dnvaltrd']) for p in files],ignore_index=True)
    cs['date']=pd.to_datetime(cs.Trddt);cs['instrument']=cs.Stkcd.astype(str).str.zfill(6)
    cs=cs[cs.date.between(pd.Timestamp(a.start),pd.Timestamp(end))&cs.instrument.isin(codes)]
    if cs.duplicated(['date','instrument']).any():raise ValueError('duplicate CSMAR overlap')
    overlap=bars.merge(cs,on=['instrument','date'],how='inner');checks={}
    for name,col,tol in [('open','Opnprc',.011),('high','Hiprc',.011),('low','Loprc',.011),('close','Clsprc',.011),('volume','Dnshrtrd',.5),('amount','Dnvaltrd',1.)]:
        left=pd.to_numeric(overlap[name],errors='coerce');right=pd.to_numeric(overlap[col],errors='coerce');valid=left.notna()&right.notna()
        delta=(left-right).abs();checks[name]={'compared_rows':int(valid.sum()),'outside_tolerance':int((valid&(delta>tol)).sum()),'tolerance':tol,'max_abs_difference':float(delta[valid].max()) if valid.any() else None}
    save_new(out/'overlap_audit.json',{'matched_rows':len(overlap),'checks':checks,
        'csmar_sources_sha256':{str(p.resolve()):sha(p) for p in files},'no_data_reconciled_or_overwritten':True})
    count=bars.groupby('date').instrument.nunique();gap_start='2026-09-14'
    missing={c:[str(d.date()) for d in dates if d>=pd.Timestamp(gap_start) and d not in set(bars.loc[bars.instrument==c,'date'])] for c in codes}
    missing={c:days for c,days in missing.items() if days}
    report=save_new(out/'report.json',{'status':'DOWNLOADED_WITH_AUDIT','source':'AKShare/Sina','requested_stocks':len(codes),
        'successful_stocks':len(frames),'failed_stocks':errors,'rows':len(bars),'start':a.start,'end':end,
        'gap_start':gap_start,'gap_dates_coverage':{str(d.date()):int(count.get(d,0)) for d in dates if d>=pd.Timestamp(gap_start)},
        'missing_security_dates':missing,'market_panel_sha256':sha(out/'market_panel.parquet'),
        'bars_sha256':sha(out/'bars.parquet'),'formal_evaluation_authorized':False,'backdated':False,
        'missing_execution_fields':['source price limit/reference status','verified listing/ST/suspension and delisting states','complete dated corporate actions'],
        'original_csmar_forward_contract_unchanged':True,'universe_snapshot_not_used_as_historical_membership':True})
    BASE.mkdir(parents=True,exist_ok=True);(BASE/'latest.json').write_text(json.dumps({'run':str(out.resolve()),'report_sha256':sha(out/'report.json')},indent=2),encoding='utf8')
    print(json.dumps({k:report[k] for k in ('requested_stocks','successful_stocks','rows','start','end')},indent=2),flush=True)

if __name__=='__main__':main()
