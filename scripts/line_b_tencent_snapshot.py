"""Archive Tencent quote candidates after a recorded Eastmoney transport failure."""
from datetime import datetime,timezone
from pathlib import Path
import importlib.util,json,re,time
import requests
import pandas as pd
from certalpha.daily_sim_campaign import verified,save_new,sha

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'certalpha_runs/parallel_abcd_20261030/B'
OUT=BASE/'tencent_runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')

def parse(text,observed,source):
    rows=[]
    for symbol,body in re.findall(r'v_((?:sh|sz)\d{6})="([^"\r\n]*)";',text):
        parts=body.split('~')
        if len(parts)<49:continue
        def number(i):
            try:n=float(parts[i]);return n if pd.notna(n) and n>0 else None
            except (ValueError,IndexError):return None
        try:stamp=datetime.strptime(parts[30],'%Y%m%d%H%M%S').replace(tzinfo=__import__('zoneinfo').ZoneInfo('Asia/Shanghai'))
        except ValueError:stamp=None
        if parts[2]!=symbol[2:]:raise ValueError('quote identity mismatch')
        rows.append({'instrument':parts[2],'name':parts[1],'source':source,
            'observed_at_utc':observed,'provider_quote_at':stamp.isoformat() if stamp else None,
            'quote_date':stamp.date().isoformat() if stamp else None,
            'close_cny':number(3),'reference_price_cny':number(4),
            'open_cny':number(5),'high_cny':number(33),'low_cny':number(34),
            'limit_up_cny':number(47),'limit_down_cny':number(48),
            'reference_price_definition':'Tencent previous-close position; independent exchange ex-right reference not certified',
            'field_mapping_status':'positional quote layout; OHLC independently checked against A-line; limit/reference semantic mapping awaits independent review',
            'name_has_st_marker':'ST' in parts[1].upper(),'official_st_status':None,
            'suspended':None,'delisted':None,'listing_date':None,'buy_allowed':None,'sell_allowed':None,
            'M_trade':None,'known_before_order_submission':False,
            'timing_scope':'after-close vendor snapshot; retrospective daily proxy candidate only',
            'execution_input_certified':False})
    return rows

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    pointer=json.loads((ROOT/'certalpha_runs/akshare_market_bridge/latest.json').read_text(encoding='utf8'))
    market=Path(pointer['run']);membership=verified(market/'membership/receipt.json');codes=membership['codes']
    plan={'source':'Tencent public quote endpoint','endpoint':'https://qt.gtimg.cn/q=',
        'reason':'explicitly separate provider after archived Eastmoney transport failures',
        'quote_layout_positions':{'code':2,'name':1,'close':3,'previous_close':4,'open':5,'quote_timestamp':30,'high':33,'low':34,'upper_limit':47,'lower_limit':48},
        'layout_mapping_authoritative_documentation_available':False,'codes':codes,
        'collector_sha256':sha(__file__),'membership_sha256':sha(market/'membership/receipt.json'),
        'observed_start_at_utc':datetime.now(timezone.utc).isoformat(),'frozen_protocol_modified':False}
    save_new(OUT/'plan.json',plan)
    rows=[];failed=[]
    for i in range(0,len(codes),50):
        selected=codes[i:i+50];query=','.join(('sh' if c.startswith('6') else 'sz')+c for c in selected)
        try:
            response=requests.get('https://qt.gtimg.cn/q='+query,timeout=(4,12),headers={'Referer':'https://gu.qq.com/'})
            raw=OUT/f'batch_{i//50:02d}.body';raw.write_bytes(response.content)
            observed=datetime.now(timezone.utc).isoformat()
            save_new(OUT/f'batch_{i//50:02d}.json',{'url':response.url,'status_code':response.status_code,
                'response_sha256':sha(raw),'observed_at_utc':observed})
            response.raise_for_status();response.encoding='gbk'
            rows.extend(parse(response.text,observed,{'file':str(raw.resolve()),'sha256':sha(raw)}))
        except Exception as exc:failed.append({'codes':selected,'error':str(exc)})
        time.sleep(.15)
    bycode={r['instrument']:r for r in rows}
    if len(bycode)!=len(rows):raise ValueError('duplicate returned quote')
    for c in set(codes)-set(bycode):rows.append({'instrument':c,'M_trade':None,'error':'quote not returned'})
    save_new(OUT/'observations.json',{'rows':sorted(rows,key=lambda r:r['instrument']),
        'execution_input_certified':False,'raw_positions_preserved_in_http':True})
    bars=pd.read_parquet(market/'bars.parquet');bars=bars.sort_values('date').groupby('instrument').tail(1)
    check={k:{'compared':0,'mismatched':0} for k in ('open','high','low','close')};stale=[]
    for _,b in bars.iterrows():
        q=bycode.get(b.instrument)
        if not q:continue
        if q['quote_date']!=str(b.date.date()):stale.append(b.instrument);continue
        for k in check:
            if q[k+'_cny'] is not None and pd.notna(b[k]):
                check[k]['compared']+=1
                if abs(q[k+'_cny']-float(b[k]))>.011:check[k]['mismatched']+=1
    fields=['reference_price_cny','limit_up_cny','limit_down_cny','provider_quote_at','name_has_st_marker','official_st_status','suspended','delisted','listing_date','buy_allowed','sell_allowed','M_trade']
    coverage={k:sum(r.get(k) is not None for r in rows) for k in fields}
    report={'source':'Tencent explicit supplemental provider','requested':len(codes),'returned':len(bycode),
        'transport_failures':failed,'coverage_of_vendor_layout_values':coverage,'same_day_OHLC_crosscheck':check,
        'stale_dates_against_A':stale,'vendor_reference_is_not_exchange_certification':True,
        'formal_execution_ready':False,'preorder_timing_verified':False,
        'remaining':['independent verification of limit/reference positional semantics',
            'official PIT listing/ST/suspension/delisting and side-specific permissions'],
        'source_files_sha256':{'plan.json':sha(OUT/'plan.json'),'observations.json':sha(OUT/'observations.json')}}
    save_new(OUT/'report.json',report)
    (BASE/'latest.json').write_text(json.dumps({'run':str(OUT.resolve()),'report_sha256':sha(OUT/'report.json'),
        'provider':'Tencent','status':'DAILY_PROXY_CANDIDATE_FIELDS_CAPTURED_SEMANTICS_REVIEW_PENDING'},indent=2),encoding='utf8')
    print('run:',str(OUT.resolve()),flush=True)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
