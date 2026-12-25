"""Fetch full returned stock histories once, then match code/fiscal-year/events.

Raw HTTP bodies and AkShare frames are separate immutable artifacts. Failure is
not an empty dividend history. This is an isolated supplemental source workflow.
"""
import argparse,json,hashlib,threading,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path
import requests
import akshare as ak
from certalpha.akshare_dividend_evidence import normalize_detail,normalize_sina,propose_repairs
from certalpha.daily_sim_campaign import verified,save_new,sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--package',required=True)
    p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--max-symbols',type=int);p.add_argument('--source',choices=['eastmoney','sina'],default='eastmoney');a=p.parse_args()
    if not 1<=a.workers<=3:raise ValueError('workers must be 1..3')
    package=verified(a.package);targets=package['rejected'];codes=sorted({r['source_fields']['Stkcd'] for r in targets})
    if a.max_symbols:codes=codes[:a.max_symbols]
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    source_name='akshare/'+a.source
    save_new(out/'plan.json',{'source':source_name,'akshare_version':ak.__version__,
       'interface':'stock_fhps_detail_em' if a.source=='eastmoney' else 'stock_history_dividend_detail',
       'code_query':'full returned history once per stock; fiscal year or exact record/ex dates matched locally',
       'target_codes':codes,'target_package_sha256':sha(a.package),'target_event_count':len(targets),
       'docs':'https://akshare.akfamily.xyz/data/stock/stock_issue.html#id49',
       'source_page':'https://data.eastmoney.com/yjfp/' if a.source=='eastmoney' else 'https://money.finance.sina.com.cn/corp/go.php/vISSUE_ShareBonus/stockid/600036.phtml',
       'fetched_at_is_not_historical_publication_time':True,'primary_source_overwritten':False,
       'code_sha256':{'normalizer':sha('certalpha/akshare_dividend_evidence.py'),'collector':sha(__file__)}})
    local=threading.local();original=requests.get
    def capture(*args,**kwargs):
        kwargs.setdefault('timeout',(5,15))
        response=original(*args,**kwargs)
        folder=local.folder;local.seq+=1
        path=folder/f'http_{local.seq:03d}.body'
        body=response.content
        with path.open('xb') as f:f.write(body)
        save_new(folder/f'http_{local.seq:03d}.json',{'url':response.url,'status_code':response.status_code,
            'body_sha256':hashlib.sha256(body).hexdigest(),'observed_at_utc':datetime.now(timezone.utc).isoformat()})
        response.raise_for_status();return response
    requests.get=capture
    # AkShare's progress iterator is noise in batch evidence collection.
    import importlib
    mod=importlib.import_module('akshare.stock_feature.stock_fhps_em')
    mod.get_tqdm=lambda:lambda x,**kw:x
    def fetch(code):
        folder=out/'stocks'/code;folder.mkdir(parents=True)
        local.folder=folder;local.seq=0
        try:
            frame=(ak.stock_fhps_detail_em(symbol=code) if a.source=='eastmoney'
                   else ak.stock_history_dividend_detail(symbol=code,indicator='分红'))
            frame.to_parquet(folder/'akshare_frame.parquet',index=False)
            ref=str((folder/'akshare_frame.parquet').resolve());digest=sha(ref)
            normalize=normalize_detail if a.source=='eastmoney' else normalize_sina
            records=[normalize(r,code=code,source_ref=ref+'#row='+str(i),source_sha256=digest)
                     for i,r in enumerate(frame.to_dict('records'))]
            raw=save_new(folder/'normalized.json',{'source':source_name,'records':records,
                'returned_rows':len(frame),'returned_history_complete_claim':False,
                'fiscal_years':sorted({r['fiscal_year'] for r in records if r['fiscal_year']})})
            print(code,'OK',len(records),flush=True)
            return code,records,None
        except Exception as exc:
            save_new(folder/'failure.json',{'status':'FAILED','type':type(exc).__name__,'reason':str(exc)})
            print(code,'FAILED',type(exc).__name__,flush=True)
            return code,[],str(exc)
    allrecords=[];failures={}
    try:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for future in as_completed([pool.submit(fetch,c) for c in codes]):
                code,rows,error=future.result();allrecords.extend(rows)
                if error:failures[code]=error
    finally:requests.get=original
    proposals=[propose_repairs(r,allrecords) for r in targets if r['source_fields']['Stkcd'] in codes]
    result=save_new(out/'repair_proposals.json',{'source':source_name,'target_package_sha256':sha(a.package),
       'proposals':proposals,'status_counts':dict(Counter(r['status'] for r in proposals)),
       'proposed_field_counts':dict(Counter(f for r in proposals if r['status']=='SECONDARY_REPAIR_PROPOSAL' for f in r['proposed_fields'])),
       'progress_counts':dict(Counter(str(r['raw_progress']) for r in allrecords)),
       'requested_stocks':len(codes),'successful_stocks':len(codes)-len(failures),'failures':failures,
       'full_history_rows_returned':len(allrecords),'coverage_complete':not failures and not a.max_symbols,
       'cs_mar_files_modified':False,'formal_evaluation_authorized':False})
    print(json.dumps({k:result[k] for k in ['requested_stocks','successful_stocks','full_history_rows_returned','status_counts','proposed_field_counts']},indent=2))


if __name__=='__main__':main()
