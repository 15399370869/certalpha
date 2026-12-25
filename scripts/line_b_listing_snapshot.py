"""Capture supplier listing-date evidence without inferring current survival."""
from datetime import datetime,timezone
from pathlib import Path
import json
import pandas as pd
from certalpha.csmar_loader import CSMAR_DIR
from certalpha.daily_sim_campaign import save_new,verified,sha

def main():
    root=Path(__file__).resolve().parents[1];base=root/'certalpha_runs/parallel_abcd_20261030/B'
    out=base/'listing_runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True)
    pointer=json.loads((root/'certalpha_runs/akshare_market_bridge/latest.json').read_text(encoding='utf8'))
    codes=verified(Path(pointer['run'])/'membership/receipt.json')['codes']
    files=sorted((Path(CSMAR_DIR)/'AF_Co').glob('*.parquet'));frames=[];refs={}
    for i,p in enumerate(files):
        digest=sha(p);data=p.read_bytes();target=out/(digest+'.parquet');target.write_bytes(data)
        refs[str(target.resolve())]={'source_path':str(p.resolve()),'sha256':digest}
        f=pd.read_parquet(target,columns=['Stkcd','Listdt']);f['snapshot']=str(target.resolve());frames.append(f)
    allrows=pd.concat(frames,ignore_index=True);allrows['code']=allrows.Stkcd.astype(str).str.slice(0,6).str.zfill(6)
    result=[]
    for code in codes:
        hit=allrows[allrows.code==code];dates=sorted(pd.to_datetime(hit.Listdt,errors='coerce').dropna().dt.strftime('%Y-%m-%d').unique())
        result.append({'instrument':code,'listing_date':dates[0] if len(dates)==1 else None,
            'supplier_date_candidates':dates,'status':'EXPLICIT_SUPPLIER_DATE' if len(dates)==1 else 'UNKNOWN_OR_CONFLICT',
            'source_snapshots':sorted(hit.snapshot.unique()),'observed_at_utc':datetime.now(timezone.utc).isoformat(),
            'currently_listed':None,'currently_delisted':None,'M_trade':None,
            'historical_publication_available_at_not_proven':True})
    save_new(out/'observations.json',{'rows':result,'source_files':refs,'source':'CSMAR/AF_Co Listdt'})
    report=save_new(out/'report.json',{'requested':len(codes),'explicit_listing_dates':sum(x['listing_date'] is not None for x in result),
        'source_snapshot_count':len(files),'current_delisting_status_inferred':False,
        'known_boundary':'historical listing event date is supplier-observed now, not proof of complete current survival/state feed',
        'observations_sha256':sha(out/'observations.json')})
    (base/'listing_latest.json').write_text(json.dumps({'run':str(out.resolve()),'report_sha256':sha(out/'report.json')},indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
