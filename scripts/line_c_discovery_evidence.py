"""Bounded issuer-document follow-up for two newly observed implementation rows."""
import json,re
from pathlib import Path
from datetime import datetime,timezone
import requests,pymupdf
from certalpha.daily_sim_campaign import save_new,sha

ROOT=Path(__file__).resolve().parents[1]
def main():
    now=datetime.now(timezone.utc);out=ROOT/'certalpha_runs/parallel_abcd_20261030/C/discoveries'/now.strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True)
    records=[]
    for code in ('300760','002555'):
        folder=out/code;folder.mkdir()
        try:
            response=requests.get('https://np-anotice-stock.eastmoney.com/api/security/ann',params={'sr':-1,'page_size':100,'page_index':1,'ann_type':'A','client_source':'web','stock_list':code,'begin_time':'2026-10-29','end_time':'2026-11-01'},timeout=20)
            response.raise_for_status();(folder/'query.json').write_bytes(response.content)
            found=[x for x in response.json()['data']['list'] if '实施' in x['title'] and any(k in x['title'] for k in ('权益分派','分红派息','利润分配'))]
            if len(found)!=1:raise ValueError('implementation document count '+str(len(found)))
            doc=found[0];url='https://pdf.dfcfw.com/pdf/H2_'+doc['art_code']+'_1.pdf';r=requests.get(url,timeout=20);r.raise_for_status()
            if not r.content.startswith(b'%PDF-'):raise ValueError('non-PDF')
            p=folder/'implementation.pdf';p.write_bytes(r.content)
            text=''.join(page.get_text() for page in pymupdf.open(p));(folder/'extracted.txt').write_text(text,encoding='utf8')
            compact=re.sub(r'\s+','',text)
            snippets=[m.group() for m in re.finditer(r'.{0,25}(?:每10股|每股|股权登记日|除权除息日|2026年11月).{0,90}',compact)]
            records.append({'instrument':code,'status':'IMPLEMENTATION_PDF_ARCHIVED_REQUIRES_FIELD_REVIEW','title':doc['title'],'url':url,
                'source_grade':'issuer_implementation_PDF_rehosted','document_sha256':sha(p),
                'actual_observed_at_utc':datetime.now(timezone.utc).isoformat(),'index_notice_date':doc.get('notice_date'),
                'source_announcement_date_is_not_first_arrival':True,'snippets':snippets})
        except Exception as exc:records.append({'instrument':code,'status':'EVIDENCE_PENDING','error':str(exc)})
    report=save_new(out/'report.json',{'observed_at_utc':now.isoformat(),'records':records,'old_ready_package_modified':False})
    print(str(out));print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
