"""Build a source-bound, development-only dividend settlement package."""
import hashlib
import json
from pathlib import Path
from decimal import Decimal
import requests

from certalpha.csmar_settlement import normalize_dividends, require_settlement_rows
from certalpha.daily_sim_campaign import verified, sha
from certalpha.evaluation_protocol import content_hash

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'certalpha_runs/csmar_dividend_refresh_20261030'
OUT = BASE / 'announcement_closeout_v2'
SINA = ROOT / 'certalpha_runs/akshare_dividend_evidence_20261030/sina_v1/stocks'
URLS = {
 '000792': 'https://static.cninfo.com.cn/finalpage/2020-03-25/1207399016.PDF',
 '000333': 'https://static.cninfo.com.cn/finalpage/2022-05-27/1213516434.PDF',
 '300207_2021': 'https://pdf.dfcfw.com/pdf/H2_AN202206301575659586_1.pdf',
 '300207_2022': 'https://pdf.dfcfw.com/pdf/H2_AN202306061590459655_1.pdf',
 '600188_2021': 'https://www.hkexnews.hk/listedco/listconews/sehk/2022/0707/2022070701149_c.pdf',
 '600188_2022': 'https://vip.stock.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?id=9340052',
 '601808': 'https://www.hkexnews.hk/listedco/listconews/sehk/2022/0610/2022061000728_c.pdf',
 '600600': 'https://paper.cnstock.com/html/2023-07/07/content_1791590.htm',
}
VALUES = {'000333|2021':'1.7008943','300207|2021':'0.0700134',
          '300207|2022':'0.0800044','600188|2021':'2.00',
          '600188|2022':'4.30','601808|2021':'0.15','600600|2022':'1.80'}

def write(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding='utf8')) == value:
            return
        raise ValueError('existing artifact differs: ' + str(path))
    with path.open('x',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    sources={}
    for key,url in URLS.items():
        response=requests.get(url,timeout=30,headers={'User-Agent':'Mozilla/5.0'})
        response.raise_for_status()
        pdf=response.content.startswith(b'%PDF-')
        path=OUT/(key+('.pdf' if pdf else '.html'))
        path.write_bytes(response.content)
        sources[key]={'url':url,'path':str(path.resolve()),'sha256':sha(path),
                      'source_grade':('official' if key in ('000792','000333','600188_2021','601808')
                        else 'implementation_pdf_rehosted' if pdf else 'implementation_full_text_reproduction')}
    write(OUT/'source_inventory.json',sources)
    print('Downloaded evidence; inspect content before running build.',flush=True)

def build():
    sources=json.loads((OUT/'source_inventory.json').read_text(encoding='utf8'))
    for entry in sources.values():
        if sha(entry['path'])!=entry['sha256']:raise ValueError('announcement changed')
    parent=verified(BASE/'scoped_announcements_v1/scoped_settlement_package.json')
    old=json.loads((BASE/'supplemented_v1/merged_source_rows.json').read_text(encoding='utf8'))['rows']
    bykey={tuple(str(x) for x in r['event_key']):r for r in parent['rows']+parent['rejected']}
    old_by_ref={str(BASE/'supplemented_v1/merged_source_rows.json')+'#row='+str(i):r for i,r in enumerate(old)}
    rows=[]; corrections=[]; files=dict(parent['source_files_sha256'])
    for s in sources.values():files[s['path']]=s['sha256']
    special=None
    for key,target in bykey.items():
        raw=dict(old_by_ref[target['source_ref']]); code,year=key[:2]
        if code=='000792' and year=='2019':
            special={'event_key':list(key),'classification':'RESTRUCTURING_NON_SHAREHOLDER_ALLOCATION',
                'record_date':'2020-03-30','shares_listed':'2020-03-31',
                'holder_bonus':'not_applicable','holder_transfer':'not_applicable','cash_dividend':'not_applicable',
                'holder_quantity_change':0,'regular_ex_rights_adjustment':False,
                'scope':'Specific restructuring only; does not certify other actions or price adjustment series',
                'evidence':sources['000792'],'account_inception':'2022-02-01','opening_inventory':'empty',
                'effect_on_this_replay':'outside cash-only account scope'}
            continue
        tag=code+'|'+year
        if tag in VALUES:
            path=SINA/code/'normalized.json'; obj=json.loads(path.read_text(encoding='utf8'))
            matches=[x for x in obj['records'] if x['record_date']==target['source_fields']['Regdt'] and
                     x['ex_date']==target['source_fields']['Exdistdt'] and x['Schedu']==3]
            if len(matches)!=1:raise ValueError('secondary event ambiguous '+tag)
            match=matches[0]; ref=match['source_ref'].split('#row=')[0]
            if sha(ref)!=match['source_sha256']:raise ValueError('secondary source changed '+tag)
            files[ref]=match['source_sha256']; files[str(path.resolve())]=sha(path)
            for field in ('Perspt','Pertran'):
                proposed=Decimal(match[field])
                if raw.get(field) is not None and Decimal(str(raw[field]))!=proposed:
                    raise ValueError('share leg mismatch '+tag+' '+field)
                raw[field]=str(proposed)
            old_cash=str(raw['Btperdiv']); raw['Btperdiv']=VALUES[tag]
            doc=sources.get(code+'_'+year,sources.get(code))
            raw['field_provenance']['announcement_cash']={'source':doc,'unit':'CNY per original share, gross',
                'value':VALUES[tag],'supplier_reference':old_cash}
            raw['field_provenance']['share_legs']={'source_ref':match['source_ref'],
                'source_sha256':match['source_sha256'],'method':'matched implementation record by record and ex dates; explicit reported zero retained',
                'cash_field_from_this_source_ignored':True}
            corrections.append({'event_key':list(key),'cash_per_share':VALUES[tag],
                'bonus_per_share':raw['Perspt'],'transfer_per_share':raw['Pertran'],
                'record_date':match['record_date'],'ex_date':match['ex_date'],'announcement':doc,
                'secondary_ref':match['source_ref'],'secondary_cash_not_used':True})
        rows.append(raw)
    if special is None or len(corrections)!=7:raise ValueError('unexpected event inventory')
    write(OUT/'classified_special_event.json',special)
    merged=OUT/'merged_rows.json';write(merged,{'rows':rows,'parent_sha256':sha(BASE/'scoped_announcements_v1/scoped_settlement_package.json'),
        'cash_rule':'Implementation announcement gross decimal per original share; no binary rounding before ledger',
        'special_event':str((OUT/'classified_special_event.json').resolve())})
    digest=sha(merged);files[str(merged.resolve())]=digest;files[str((OUT/'classified_special_event.json').resolve())]=sha(OUT/'classified_special_event.json')
    selected=[{**r,'source_ref':str(merged.resolve())+'#row='+str(i),'source_sha256':digest} for i,r in enumerate(rows)]
    package=normalize_dividends(selected,dictionary_path=parent['dictionary']['path'],
        cash_basis='supplier_reported_gross',source_files=files)
    package.update(scope='development replay 2022-02-01 to 2023-08-31; empty initial holdings',
        special_event_sha256=sha(OUT/'classified_special_event.json'),
        cash_precision_rule='seven corrected events use implementation announcement gross decimal per original share; other events retain supplier values pending announcement precision audit',
        all_event_announcement_precision_verified=False,
        parent_package_sha256=sha(BASE/'scoped_announcements_v1/scoped_settlement_package.json'),
        formal_evaluation_authorized=False)
    package['sha256']=content_hash({k:v for k,v in package.items() if k!='sha256'})
    write(OUT/'strict_package.json',package)
    write(OUT/'corrections.json',corrections)
    print(json.dumps({'accepted':package['accepted_rows'],'rejected':package['rejected_rows'],
         'reasons':package['reason_counts'],'formal':False},ensure_ascii=False))
    require_settlement_rows(package)

if __name__=='__main__':
    import sys
    main() if sys.argv[1]=='download' else build()
