"""Source-bound derived CSMAR fields with explicit AkShare/Sina supplements.

Never fill missing fields from a conflicting event; originals stay immutable.
"""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
import pandas as pd
from certalpha.daily_sim_campaign import verified,save_new,sha
from certalpha.csmar_settlement import normalize_dividends
from certalpha.evaluation_protocol import content_hash


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['base-package','refresh','supplement','output']:p.add_argument('--'+k,required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    base=verified(a.base_package);supp=verified(Path(a.supplement)/'repair_proposals.json')
    if supp['target_package_sha256']!=sha(a.base_package):raise ValueError('supplement targets another package')
    refresh=Path(a.refresh);table=refresh/'raw_table.parquet';frame=pd.read_parquet(table)
    def key(r):return (str(r['Stkcd']),str(int(float(r['Finyear']))),str(int(float(r['Disye']))),str(int(float(r['Rank']))))
    lookup={};counts=Counter()
    for idx,r in frame.iterrows():
        try:k=key(r)
        except (ValueError,TypeError):continue
        counts[k]+=1;lookup[k]=(idx,r.to_dict())
    proposals={tuple(r['event_key']):r for r in supp['proposals']}
    rows=[];upstream={str(table.resolve()):sha(table),str((refresh/'source.zip').resolve()):sha(refresh/'source.zip')}
    merged_count=0
    for target in base['rows']+base['rejected']:
        k=key(target['source_fields'])
        if counts[k]!=1:raise ValueError('new CSMAR source identity missing/duplicated')
        idx,r=lookup[k];r={f:(None if pd.isna(v) else v) for f,v in r.items()}
        provenance={'base_source_ref':str(table.resolve())+'#row='+str(idx),'base_sha256':sha(table),'fields':{}}
        proposal=proposals.get(k)
        if proposal and proposal['status']=='SECONDARY_REPAIR_PROPOSAL':
            path=Path(proposal['secondary_source_ref'].split('#row=')[0])
            if sha(path)!=proposal['secondary_source_sha256']:raise ValueError('secondary source changed')
            upstream[str(path.resolve())]=proposal['secondary_source_sha256']
            for field,value in proposal['proposed_fields'].items():
                if r.get(field) is not None:raise ValueError('supplement would overwrite a known CSMAR field')
                r[field]=value['value']
                provenance['fields'][field]={**value,'source_ref':proposal['secondary_source_ref'],
                    'source_sha256':proposal['secondary_source_sha256']}
            merged_count+=1
        r['field_provenance']=provenance;rows.append(r)
    merged=save_new(out/'merged_source_rows.json',{'rows':rows,'base_zip_sha256':sha(refresh/'source.zip'),
        'secondary_source':supp['source'],'secondary_package_sha256':sha(Path(a.supplement)/'repair_proposals.json'),
        'rule':'Only explicitly reported fields of uniquely matched, nonconflicting implemented events; no null-to-zero conversion'})
    path=out/'merged_source_rows.json';digest=sha(path);upstream[str(path.resolve())]=digest
    selected=[{**r,'source_ref':str(path.resolve())+'#row='+str(i),'source_sha256':digest} for i,r in enumerate(rows)]
    package=normalize_dividends(selected,dictionary_path=refresh/'CD_Dividend_dictionary.txt',
        cash_basis='supplier_reported_gross',source_files=upstream)
    package.update(source_kind='CSMAR_with_explicit_secondary_AkShare_Sina_supplements',
        original_csmar_files_modified=False,primary_announcement_verified=False,
        supplemented_event_count=merged_count)
    package['sha256']=content_hash({k:v for k,v in package.items() if k!='sha256'})
    (out/'strict_package.json').write_text(json.dumps(package,ensure_ascii=False,indent=2),encoding='utf8')
    report=save_new(out/'closeout.json',{'total_target_events':len(rows),'supplemented_events':merged_count,
        'accepted_events':package['accepted_rows'],'remaining_rejected_events':package['rejected_rows'],
        'remaining_reason_counts':package['reason_counts'],'secondary_source':'akshare/sina',
        'primary_announcement_verified':False,'original_files_modified':False,
        'formal_evaluation_authorized':False,'formal_delta_u':None})
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
