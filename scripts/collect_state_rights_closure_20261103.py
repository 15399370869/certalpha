"""Collect issuer originals for the registered state/rights cases."""
import os,json,datetime,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'certalpha_runs/state_rights_finance_closure_20261103_v1'
OUT.mkdir(parents=True,exist_ok=True)
os.environ['CNINFO_CACHE_DIR']=str(OUT/'cninfo_cache')
from cninfo.api import query_all,clean_title,adjunct_to_url,fetch_pdf_bytes
from cninfo.orgid import stock_param
import pymupdf,requests

def work(row):
    code=row['Stkcd'];day=datetime.date.fromisoformat(row['Trddt'])
    result={'code':code,'date':str(day),'receipts':[]}
    try:
        dates=(day-datetime.timedelta(days=45)).isoformat()+'~'+(day+datetime.timedelta(days=3)).isoformat()
        announcements=list(query_all(stock=stock_param(code),plate='sh' if code.startswith('6') else 'sz',se_date=dates,max_pages=5))
        (OUT/(code+'_query.json')).write_text(json.dumps(announcements,ensure_ascii=False,indent=2),encoding='utf-8')
        chosen=[]
        for a in announcements:
            title=clean_title(a['announcementTitle'])
            words=['配股发行结果','配股股份变动','配股说明书摘要','配股股份上市'] if code=='002884' else ['退市整理','终止上市','摘牌']
            if any(w in title for w in words):chosen.append(a)
        for a in chosen[:4]:
            url=adjunct_to_url(a['adjunctUrl']).replace('http:','https:',1)
            content=fetch_pdf_bytes(url);p=OUT/(code+'_'+str(a['announcementId'])+'.pdf');p.write_bytes(content)
            doc=pymupdf.open(stream=content,filetype='pdf')
            p.with_suffix('.txt').write_text('\n'.join('PAGE '+str(i+1)+'\n'+page.get_text() for i,page in enumerate(doc)),encoding='utf-8')
            result['receipts'].append({'title':clean_title(a['announcementTitle']),'url':url,'path':str(p),'sha256':hashlib.sha256(content).hexdigest()})
    except Exception as e:result['error']=str(e)
    return result

def main():
    rows=json.loads((ROOT/'certalpha_runs/full_data_certification_20261103_v1/st_followup_classification.json').read_text(encoding='utf-8'))
    rows=[r for r in rows if r['Stkcd']!='601975']+[{'Stkcd':'002884','Trddt':'2020-03-31'}]
    results=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(work,r) for r in rows]):
            r=future.result();results.append(r)
            (OUT/'source_receipts.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
            print(r['code'],len(r['receipts']),r.get('error',''),flush=True)
    url='https://www.sse.com.cn/disclosure/announcement/general/c/c_20190108_4706227.shtml'
    response=requests.get(url,timeout=30);response.raise_for_status()
    if '601975' not in response.text:raise ValueError('Unexpected exchange response')
    p=OUT/'601975_exchange_20190108.html';p.write_bytes(response.content)
    (OUT/'601975_receipt.json').write_text(json.dumps({'url':url,'path':str(p),'sha256':hashlib.sha256(response.content).hexdigest()},ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
