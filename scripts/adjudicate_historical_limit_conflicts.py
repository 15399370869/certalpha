"""One decision record per original conflict; independent raw OHLC cross-check."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import hashlib,json,time
import pandas as pd
import requests

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'certalpha_runs/historical_source_adjudication_20261103_v1'
OLD=ROOT/'certalpha_runs/historical_pit_hardening_20261103_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def money(x):return Decimal(str(x)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)

def main():
    cache=OUT/'tencent';cache.mkdir(exist_ok=True)
    anomalies=pd.read_csv(OLD/'market_limit_quarantine.csv',dtype=str)
    bindings={}
    def load(table,columns):
        frames=[]
        for y in (2012,2013,2014):
            for p in sorted((ROOT/'data_csmar'/table).glob(f'{y}*.parquet')):
                frames.append(pd.read_parquet(p,columns=columns));bindings[str(p.relative_to(ROOT))]=sha(p)
        return pd.concat(frames,ignore_index=True)
    raw=load('TRD_Dalyr',['Stkcd','Trddt','Opnprc','Hiprc','Loprc','Clsprc','PreClosePrice','LimitUp','LimitDown','LimitStatus','Trdsta','Dnshrtrd'])
    raw['instrument']=raw.Stkcd.str.zfill(6);raw['observed_date']=pd.to_datetime(raw.Trddt).dt.strftime('%Y-%m-%d')
    rows=anomalies.merge(raw,on=['instrument','observed_date'],validate='one_to_one')
    names=load('STK_MKT_DALYR',['Symbol','TradingDate','ShortName']);names['instrument']=names.Symbol.str.zfill(6);names['observed_date']=pd.to_datetime(names.TradingDate).dt.strftime('%Y-%m-%d')
    rows=rows.merge(names[['instrument','observed_date','ShortName']],on=['instrument','observed_date'],validate='one_to_one')
    jobs=sorted(set((r.instrument,int(r.observed_date[:4])) for _,r in rows.iterrows()))
    def fetch(job):
        code,year=job;p=cache/f'{code}_{year}.json'
        if p.exists():return job,json.loads(p.read_text(encoding='utf-8'))
        symbol=('sh' if code.startswith('6') else 'sz')+code
        url='https://web.ifzq.gtimg.cn/appstock/app/fqkline/get'
        params={'param':f'{symbol},day,{year-1}-12-01,{year}-12-31,640,'}
        try:
            response=requests.get(url,params=params,headers={'User-Agent':'Mozilla/5.0'},timeout=20);response.raise_for_status();body=response.json()
            if body.get('code')!=0:raise ValueError('upstream error envelope')
            days=body.get('data',{}).get(symbol,{}).get('day',[])
            if len({r[0] for r in days})!=len(days):raise ValueError('duplicate dates')
            result={'url':response.url,'adjustment':'none/day','retrieved_at':pd.Timestamp.now(tz='UTC').isoformat(),'response':body,'rows':len(days),'days':days,'error':None}
        except Exception as e:result={'error':type(e).__name__+': '+str(e),'days':[]}
        p.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');time.sleep(.1);return job,result
    fetched={}
    with ThreadPoolExecutor(max_workers=3) as ex:
        for i,(key,result) in enumerate(ex.map(fetch,jobs)):
            fetched[key]=result
            if i%20==0:print(json.dumps({'fetched':i+1,'jobs':len(jobs)}),flush=True)
    output=[]
    for _,r in rows.iterrows():
        code,date=r.instrument,r.observed_date;year=int(date[:4]);ext=fetched[(code,year)];days=ext['days'];match=[(i,d) for i,d in enumerate(days) if d[0]==date]
        fields=['Opnprc','Clsprc','Hiprc','Loprc'];actual={f:None if pd.isna(r[f]) else str(r[f]) for f in fields+['PreClosePrice','LimitUp','LimitDown','LimitStatus']}
        price_agrees=False;previous_agrees=False
        if len(match)==1:
            i,d=match[0];price_agrees=all(abs(Decimal(str(r[f]))-Decimal(d[j+1]))<=Decimal('.00001') for j,f in enumerate(fields))
            previous_agrees=i>0 and abs(Decimal(str(r.PreClosePrice))-Decimal(days[i-1][2]))<=Decimal('.00001')
        name=str(r.ShortName).upper().replace(' ','');special=name.startswith('S') or 'ST' in name or '退' in name
        rate=Decimal('.05') if special else Decimal('.10')
        pre=Decimal(str(r.PreClosePrice));up=money(pre*(1+rate));down=money(pre*(1-rate));close=money(r.Clsprc)
        derived_status=1 if close==up else -1 if close==down else 0
        bounded=all(down<=Decimal(str(r[f]))<=up for f in fields)
        old_bounds_match=money(r.LimitUp)==up and money(r.LimitDown)==down
        reason=('PRICE_SOURCE_DISAGREEMENT' if match and not price_agrees else 'SECOND_PRICE_SOURCE_MISSING' if not match else
                'REFERENCE_PRICE_OR_ACTION_REVIEW' if not previous_agrees else 'SPECIAL_TRADING_RULE_REVIEW' if not bounded else
                'LIMIT_STATUS_MISMATCH' if old_bounds_match else 'LIMIT_BAND_OR_ROUNDING_MISMATCH')
        output.append({'anomaly_id':r.anomaly_id,'code':code,'date':date,'historical_name':r.ShortName,'original':actual,
            'tencent_ohlc_match':price_agrees,'tencent_previous_close_match':previous_agrees,'tencent_file':str((cache/f'{code}_{year}.json').relative_to(ROOT)),
            'tencent_sha256':sha(cache/f'{code}_{year}.json'),'diagnostic_rate':str(rate),'candidate_upper':str(up),'candidate_lower':str(down),'candidate_status':derived_status,
            'all_ohlc_inside_candidate_bounds':bounded,'adjudication':reason,'release_status':'QUARANTINED_PENDING_RULE_AND_EVENT_BINDING',
            'boundary':'Alternative prices and name-based formula diagnose the conflict; they are not historical exchange limit prices or proof of no special listing/resumption regime.'})
    assert len(output)==369 and len({x['anomaly_id'] for x in output})==369
    report={'rows':output,'source_files_sha256':bindings,'counts':pd.Series([x['adjudication'] for x in output]).value_counts().to_dict(),'independent_price_matches':sum(x['tencent_ohlc_match'] for x in output),'released':0}
    (OUT/'limit_adjudication.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(output).to_csv(OUT/'limit_adjudication.csv',index=False,encoding='utf-8-sig')
    print(json.dumps({k:v for k,v in report.items() if k not in ('rows','source_files_sha256')},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
