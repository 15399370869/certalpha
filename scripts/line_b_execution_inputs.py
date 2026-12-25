"""Bounded current-quote collection for daily simulation, not pre-order facts."""
import argparse,inspect,json,math
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import requests
import pandas as pd
import akshare as ak
from certalpha.daily_sim_campaign import save_new,verified,sha

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'certalpha_runs/parallel_abcd_20261030/B'
URL='https://push2.eastmoney.com/api/qt/stock/get'
FIELD_MAP={'reference_price_cny':'f60','limit_up_cny':'f51','limit_down_cny':'f52',
           'open_cny':'f46','high_cny':'f44','low_cny':'f45','close_cny':'f43'}

def positive(v):
    if isinstance(v,bool):return None
    try:n=float(v)
    except (ValueError,TypeError):return None
    return n if math.isfinite(n) and n>0 else None

def normalize(data,code,observed,source):
    if str(data.get('f57','')).zfill(6)!=code:raise ValueError('security identity mismatch')
    name=data.get('f58');name=name if isinstance(name,str) else None
    try:stamp=datetime.fromtimestamp(int(data['f86']),timezone.utc)
    except (KeyError,ValueError,TypeError,OverflowError):stamp=None
    quote_date=stamp.astimezone(ZoneInfo('Asia/Shanghai')).date().isoformat() if stamp else None
    local_observation=datetime.fromisoformat(observed).astimezone(ZoneInfo('Asia/Shanghai'))
    if stamp and stamp>datetime.fromisoformat(observed):raise ValueError('future provider timestamp')
    row={'instrument':code,'provider':'AKShare documented Eastmoney quote source',
         'observed_at_utc':observed,'provider_quote_at_utc':stamp.isoformat() if stamp else None,
         'quote_date':quote_date,'snapshot_is_current_day':quote_date==str(local_observation.date()),
         'source':source,'name':name,'name_has_st_marker':('ST' in name.upper()) if name else None,
         'name_marker_is_official_st_status':False,
         'known_before_order_submission':False,'timing_scope':'retrospective daily proxy only',
         'reference_price_definition':'provider f60 previous/reference close; independent exchange ex-right reference not certified',
         'suspended':None,'partial_suspension':None,'delisted':None,'buy_allowed':None,'sell_allowed':None,
         'M_trade':None,'auction_volume_shares':None,'actual_fill_certified':False}
    row.update({name:positive(data.get(raw)) for name,raw in FIELD_MAP.items()})
    if row['limit_up_cny'] is not None and row['limit_down_cny'] is not None and row['limit_down_cny']>row['limit_up_cny']:
        raise ValueError('inverted limit range')
    listing=str(data.get('f189') or '')
    try:row['listing_date']=datetime.strptime(listing[:8],'%Y%m%d').date().isoformat()
    except ValueError:row['listing_date']=None
    volume=data.get('f47')
    try:volume=float(volume);volume=volume if math.isfinite(volume) and volume>=0 else None
    except (TypeError,ValueError):volume=None
    row['reported_volume_lots']=volume
    row['observed_trades_in_quote_day']=(volume>0) if volume is not None else None
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    if not 1<=a.workers<=3:raise ValueError('workers must be 1..3')
    OUT.mkdir(parents=True,exist_ok=False)
    pointer=json.loads((ROOT/'certalpha_runs/akshare_market_bridge/latest.json').read_text(encoding='utf8'))
    market=Path(pointer['run']);membership=verified(market/'membership/receipt.json');codes=membership['codes']
    if len(codes)!=300 or len(set(codes))!=300:raise ValueError('not a complete CSI300 snapshot')
    source_code=OUT/'akshare_source_reference.py'
    source_code.write_text(inspect.getsource(ak.stock_bid_ask_em)+'\n'+inspect.getsource(ak.stock_individual_info_em),encoding='utf8')
    save_new(OUT/'plan.json',{'observed_start_at_utc':datetime.now(timezone.utc).isoformat(),
        'codes':codes,'akshare_version':ak.__version__,'source_map_code_sha256':sha(source_code),
        'collector_sha256':sha(__file__),'membership_sha256':sha(market/'membership/receipt.json'),
        'endpoint':URL,'same_provider_as_A_line':False,
        'use':'daily simulation supplemental quote observations only',
        'preorder_status_claim':False,'unknown_states_filled':False})
    def fetch(code):
        folder=OUT/'raw'/code;folder.mkdir(parents=True)
        for attempt in range(2):
            try:
                response=requests.get(URL,params={'secid':('1.' if code.startswith('6') else '0.')+code,
                    'fields':'f57,f58,f43,f44,f45,f46,f47,f51,f52,f60,f86,f189','fltt':2,'invt':2},timeout=(4,9))
                path=folder/f'{attempt}.body';path.write_bytes(response.content)
                observed=datetime.now(timezone.utc).isoformat()
                save_new(folder/f'{attempt}.json',{'url':response.url,'status_code':response.status_code,
                    'response_sha256':sha(path),'observed_at_utc':observed})
                response.raise_for_status();data=response.json()['data']
                if not isinstance(data,dict):raise ValueError('quote unavailable')
                return code,normalize(data,code,observed,{'path':str(path.resolve()),'sha256':sha(path)}),None
            except Exception as exc:
                save_new(folder/f'{attempt}_failure.json',{'error':str(exc),'observed_at_utc':datetime.now(timezone.utc).isoformat()})
        return code,None,str(exc) if 'exc' in locals() else 'both attempts failed'
    rows=[];failures={}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(fetch,c) for c in codes]),1):
            code,row,error=f.result()
            if error:failures[code]=error
            else:rows.append(row)
            if i%50==0:print(i,'/',len(codes),'failed',len(failures),flush=True)
    bycode={r['instrument']:r for r in rows}
    unknown=[{'instrument':code,'M_trade':None,'source_error':failures[code]} for code in failures]
    save_new(OUT/'observations.json',{'rows':sorted(rows+unknown,key=lambda r:r['instrument']),
        'unknown_is_not_false_or_zero':True})
    # Current raw quote close must agree with A's same-day raw close before use.
    bars=pd.read_parquet(market/'bars.parquet');last=bars.sort_values('date').groupby('instrument').tail(1)
    compared=0;mismatches=[];stale=[]
    for _,bar in last.iterrows():
        row=bycode.get(bar.instrument)
        if not row:continue
        if row['quote_date']!=str(bar.date.date()):stale.append(bar.instrument);continue
        if row['close_cny'] is None or pd.isna(bar.close):continue
        compared+=1
        if abs(row['close_cny']-float(bar.close))>.011:mismatches.append({'instrument':bar.instrument,'a_close':float(bar.close),'b_close':row['close_cny']})
    fields=list(FIELD_MAP)+['listing_date','provider_quote_at_utc','name_has_st_marker','suspended','delisted','buy_allowed','sell_allowed','M_trade']
    coverage={field:sum(r.get(field) is not None for r in rows) for field in fields}
    save_new(OUT/'report.json',{'status':'CURRENT_DAILY_PROXY_OBSERVATIONS_CAPTURED','requested_stocks':300,
        'successful_stocks':len(rows),'failed_stocks':failures,'field_coverage_out_of_300':coverage,
        'current_day_quotes':sum(r['snapshot_is_current_day'] for r in rows),
        'A_line_run':str(market.resolve()),'A_line_report_sha256':sha(market/'report.json'),
        'cross_source_close_compared':compared,'cross_source_close_mismatches':mismatches,'cross_source_stale_dates':stale,
        'exact_observation_files_sha256':{'observations.json':sha(OUT/'observations.json'),'plan.json':sha(OUT/'plan.json')},
        'frozen_research_code_modified':False,'formal_evaluation_authorized':False,
        'remaining':['official PIT ST/suspension/delisting and side-specific order permission',
                     'independent exchange ex-right reference semantics',
                     'pre-open timestamps and auction/fill observations required only for exact real-account replication'],
        'boundary':'f60/f51/f52 are actual vendor quote fields observed after close; not historically known pre-order facts'})
    print(json.dumps({'successful':len(rows),'coverage':coverage,'same_day_compared':compared,'mismatches':len(mismatches)},indent=2))

if __name__=='__main__':main()
