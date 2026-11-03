"""Bounded, cached CNINFO source collection for the registered 2012-2016 exceptions."""
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'certalpha_runs/historical_source_adjudication_20261103_v1'
OLD = ROOT / 'certalpha_runs/historical_pit_hardening_20261103_v1'

def sha(data): return hashlib.sha256(data).hexdigest()
def save(path, obj): path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def main():
    import pymupdf as fitz
    session = requests.Session()
    session.headers.update({'User-Agent': 'Mozilla/5.0', 'Referer': 'https://www.cninfo.com.cn/'})
    queries = OUT/'queries'; queries.mkdir(exist_ok=True)
    sources = OUT/'sources'; sources.mkdir(exist_ok=True)
    def post(name, endpoint, payload):
        path = queries/(name+'.json')
        if path.exists(): return json.loads(path.read_text(encoding='utf-8'))
        response = session.post('https://www.cninfo.com.cn/'+endpoint, data=payload, timeout=20)
        response.raise_for_status(); obj = response.json(); save(path,obj); time.sleep(.15)
        return obj
    def fetch(item, role, code):
        url = 'https://static.cninfo.com.cn/'+item['adjunctUrl']
        name = code+'_'+item['announcementId']; path=sources/(name+'.pdf')
        if not path.exists():
            response=session.get(url, timeout=30); response.raise_for_status()
            if not response.content.startswith(b'%PDF'): raise ValueError('not PDF')
            path.write_bytes(response.content)
        pages_path=sources/(name+'_pages.json')
        if not pages_path.exists():
            with fitz.open(path) as doc: save(pages_path,[{'page':i+1,'text':p.get_text()} for i,p in enumerate(doc)])
        return {'code':code,'title':re.sub('<[^>]*>','',item['announcementTitle']),
                'announcement_id':item['announcementId'],'publication_date':datetime.fromtimestamp(item['announcementTime']/1000,ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d'),
                'url':url,'path':str(path.relative_to(ROOT)),'sha256':sha(path.read_bytes()),'pages_path':str(pages_path.relative_to(ROOT)),
                'role':role,'verified_field_values':False,'retrieved_at':datetime.now(timezone.utc).isoformat()}
    old=json.loads((OLD/'financial_consumption_audit.json').read_text(encoding='utf-8'))
    by_code={}
    for row in old['prior_temporal_metadata_recheck']: by_code.setdefault(row['code'],set()).add(row['report_period'])
    receipts=[]; failures=[]; queries_index=[]
    actions={'000155':('2016-12-01','2016-12-31'),'002608':('2016-12-01','2016-12-31'),
             '000935':('2013-06-01','2013-06-30'),'600817':('2012-06-01','2012-08-31'),
             '000035':('2012-11-01','2012-12-31'),'000751':('2013-12-01','2014-01-15'),
             '000972':('2013-02-01','2013-03-15'),'002131':('2013-06-01','2013-06-30')}
    jobs=[(c,ps,'FINANCIAL_REPORT_CANDIDATE') for c,ps in sorted(by_code.items())]
    jobs += [(c,None,'SPECIAL_ACTION_CANDIDATE') for c in actions]
    for j,(code,periods,role) in enumerate(jobs):
        try:
            lookup=post('lookup_'+code,'new/information/topSearch/query',{'keyWord':code,'maxNum':10})
            entities=[x for x in lookup if x.get('code')==code and x.get('category')=='A股']
            if len(entities)!=1: raise ValueError('ambiguous or unavailable issuer identity')
            org=entities[0]['orgId']
            if periods:
                years=[int(p[:4]) for p in periods]; start=f'{min(years)}-01-01';end=f'{max(years)+1}-12-31'
                category='category_ndbg_szsh;category_bndbg_szsh;category_yjdbg_szsh;category_sjdbg_szsh'
            else: start,end=actions[code];category=''
            items=[];total=None
            for page in range(1,11):
                params={'stock':code+','+org,'tabName':'fulltext','pageSize':100,'pageNum':page,'column':'szse' if code[0] in '03' else 'sse',
                        'category':category,'seDate':start+'~'+end,'searchkey':'','isHLtitle':'false','sortName':'time','sortType':'asc'}
                response=post(f'{code}_{role}_{page}','new/hisAnnouncement/query',params)
                batch=response.get('announcements') or [];items.extend(batch);total=response.get('totalAnnouncement',0)
                if len(items)>=total or not batch:break
            if len(items)<total:raise ValueError('pagination incomplete')
            selected=[]
            for item in items:
                title=re.sub('<[^>]*>','',item['announcementTitle'])
                if periods:
                    if any(x in title for x in ['摘要','取消','英文','审计','决议','提示']):continue
                    matched=False
                    for p in periods:
                        keys={'03-31':['第一季度','一季度'],'06-30':['半年度','半年','中期'],'09-30':['第三季度','三季度'],'12-31':['年度','年报']}[p[5:]]
                        if p[:4] in title and any(k in title for k in keys) and not (p[5:]=='12-31' and '半年度' in title):matched=True
                    if not matched:continue
                elif not any(x in title for x in ['转增','送股','赠送','补偿','权益','重整','股本']):continue
                selected.append(item)
                try:receipts.append(fetch(item,role,code))
                except Exception as exc: failures.append({'code':code,'id':item['announcementId'],'error':type(exc).__name__+': '+str(exc)})
            queries_index.append({'code':code,'role':role,'org_id':org,'start':start,'end':end,'returned':len(items),'total':total,'selected':len(selected),'periods':sorted(periods or [])})
        except Exception as exc:failures.append({'code':code,'role':role,'error':type(exc).__name__+': '+str(exc)})
        save(OUT/'collection.json',{'receipts':receipts,'queries':queries_index,'failures':failures,'not_pit_certified':True})
        print(json.dumps({'progress':j+1,'jobs':len(jobs),'code':code,'pdfs':len(receipts),'failures':len(failures)}),flush=True)
    # Category metadata can omit reports. A bounded issuer/year title search
    # recovered these missing originals; cancelled originals remain historical.
    for code in ('000717','000835'):
        org=post('lookup_'+code,'new/information/topSearch/query',{'keyWord':code,'maxNum':10})[0]['orgId']
        params={'stock':code+','+org,'tabName':'fulltext','pageSize':100,'pageNum':1,'column':'szse',
                'category':'','seDate':'2016-01-01~2016-12-31','searchkey':'2015年年度报告','isHLtitle':'false'}
        response=post(code+'_2015_supplement','new/hisAnnouncement/query',params)
        for item in response.get('announcements') or []:
            if any(s in item['announcementTitle'] for s in ('摘要','补充')):continue
            receipts.append(fetch(item,'FINANCIAL_REPORT_CANDIDATE',code))
    # Repeated upstream items do not count as additional evidence.
    receipts=list({(d['code'],d['announcement_id'],d['role']):d for d in receipts}.values())
    save(OUT/'collection.json',{'receipts':receipts,'queries':queries_index,'failures':failures,'not_pit_certified':True})

if __name__=='__main__':main()
