"""Bind 300015's implementation precision without assuming fractional settlement."""
import json
from pathlib import Path
import requests
from certalpha.csmar_settlement import normalize_dividends, require_settlement_rows
from certalpha.daily_sim_campaign import sha, verified
from certalpha.evaluation_protocol import content_hash

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'certalpha_runs/csmar_dividend_refresh_20261030/announcement_closeout_v2'
OUT=ROOT/'certalpha_runs/csmar_dividend_refresh_20261030/announcement_closeout_v3'
URL='https://disc.static.szse.cn/disc/disk03/finalpage/2023-05-31/8a68a37e-a2af-4038-98b9-51815de2dd0e.PDF'

def put(path,data):
    with path.open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    r=requests.get(URL,timeout=30);r.raise_for_status()
    if not r.content.startswith(b'%PDF-'):raise ValueError('unexpected evidence format')
    pdf=OUT/'300015_2022.pdf';pdf.write_bytes(r.content)
    old=verified(OLD/'strict_package_corrected.json')
    rows=json.loads((OLD/'merged_rows.json').read_text(encoding='utf8'))['rows']
    matches=[x for x in rows if str(x['Stkcd'])=='300015' and str(x['Finyear'])=='2022' and float(x['Disye'])==2 and float(x['Rank'])==1]
    if len(matches)!=1:raise ValueError('unexpected 300015 match')
    x=matches[0]
    if str(x['Regdt'])!='2023-06-07' or str(x['Exdistdt'])!='2023-06-08':raise ValueError('date mismatch')
    before={'Btperdiv':str(x['Btperdiv']),'Pertran':str(x['Pertran'])}
    x['Btperdiv']='0.1000149';x['Pertran']='0.3000447'
    x['field_provenance']['implementation_precision']={'url':URL,'path':str(pdf.resolve()),'sha256':sha(pdf),
        'cash_per_original_share':'0.1000149','transfer_per_original_share':'0.3000447','previous_supplier_values':before,
        'fractional_share_allocation':'not established by implementation announcement'}
    merged=OUT/'merged_rows.json';put(merged,{'rows':rows,'parent':str((OLD/'merged_rows.json').resolve()),
        'parent_sha256':sha(OLD/'merged_rows.json')})
    digest=sha(merged);source_files=dict(old['source_files_sha256']);source_files[str(pdf.resolve())]=sha(pdf);source_files[str(merged.resolve())]=digest
    selected=[{**r,'source_ref':str(merged.resolve())+'#row='+str(i),'source_sha256':digest} for i,r in enumerate(rows)]
    package=normalize_dividends(selected,dictionary_path=old['dictionary']['path'],
        cash_basis='supplier_reported_gross',source_files=source_files)
    package.update(scope=old['scope'],special_event_sha256=old['special_event_sha256'],
        cash_precision_rule='eight verified corrections use implementation announcement; other events retain supplier values pending announcement precision audit',
        all_event_announcement_precision_verified=False,
        fractional_share_allocation_verified=False,formal_evaluation_authorized=False,
        parent_package_sha256=sha(OLD/'strict_package_corrected.json'))
    package['sha256']=content_hash({k:v for k,v in package.items() if k!='sha256'})
    put(OUT/'strict_package.json',package)
    require_settlement_rows(package)
    put(OUT/'audit.json',{'event_key':['300015','2022','2','1'],'official_announcement_url':URL,
        'source_sha256':sha(pdf),'supplier_values':before,'correct_cash_per_share':'0.1000149',
        'correct_transfer_per_share':'0.3000447','fractional_share_allocation':'unverified',
        'replay_status':'blocked if held and entitlement is nonintegral',
        'formal_delta_u':None,'other_event_precision_audit_incomplete':True})
    print(json.dumps({'accepted':package['accepted_rows'],'rejected':package['rejected_rows'],
                      'fractional_settlement_verified':False}))

if __name__=='__main__':main()
