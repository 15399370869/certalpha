"""Archive period rules and original index notices, preserving publication/implementation distinctions."""
import hashlib,json,re
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'certalpha_runs/historical_source_adjudication_20261103_v1'
SOURCES={
 'sse_2006_rules':'https://www.sse.com.cn/lawandrules/sselawsrules2025/repeal/rules/c/c_20120917_10785168.shtml',
 'szse_2011_rules':'https://www.szse.cn/lawrules/rule/repeal/rules/P020231230545287939887.pdf',
 'szse_2012_rules':'https://docs.static.szse.cn/www/disclosure/notice/general/W020180328432730577292.pdf',
 'szse_s_share_rule':'https://www.szse.cn/lawrules/rule/allrules/bussiness/t20101103_565178.html',
 'csi300_201201_notice':'https://www.sse.com.cn/aboutus/mediacenter/hotandd/c/c_20150912_3987615.shtml',
 'csi300_201207_notice':'https://www.sse.com.cn/aboutus/mediacenter/hotandd/c/c_20150912_3987628.shtml',
 'csi300_201301_notice':'https://www.sse.com.cn/aboutus/mediacenter/hotandd/c/c_20150912_3988631.shtml',
 'csi300_201406_notice':'https://www.sse.com.cn/market/sseindex/diclosure/c/c_20150911_3985111.shtml',
 'csi300_201406_list':'https://www.sse.com.cn/market/sseindex/diclosure/c/10078083/files/ffca1f90a9534d28b678e351d95642de.xls',
 'csi300_201412_notice':'https://www.sse.com.cn/market/sseindex/diclosure/c/c_20150911_3985128.shtml',
 'csi300_201412_list':'https://www.sse.com.cn/market/sseindex/diclosure/c/10078067/files/c9d1b5de3daa4810ade829a6eef8e9d9.xls',
 'csi300_201506_notice':'https://www.sse.com.cn/market/sseindex/diclosure/c/c_20150911_3985155.shtml',
 'csi300_201506_list':'https://www.sse.com.cn/market/sseindex/diclosure/c/10078042/files/5703c963015341b8a1525a7f9cb2daa5.xls',
 'csi1000_launch_news':'https://paper.cnstock.com/html/2014-09/18/content_445761.htm',
}
def main():
    records=[];(OUT/'rules_index').mkdir(exist_ok=True)
    for name,url in SOURCES.items():
        p=OUT/'rules_index'/(name+Path(url).suffix)
        try:
            if not p.exists():
                response=requests.get(url,headers={'User-Agent':'Mozilla/5.0'},timeout=25);response.raise_for_status();p.write_bytes(response.content)
            b=p.read_bytes()
            if p.suffix=='.pdf' and not b.startswith(b'%PDF'):raise ValueError('invalid PDF')
            records.append({'id':name,'url':url,'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(b).hexdigest(),'status':'ARCHIVED',
                'boundary':'News/notice alone does not prove complete constituent roster; period rules do not prove every security exemption.'})
        except Exception as e:records.append({'id':name,'url':url,'status':'FETCH_FAILED','error':type(e).__name__+': '+str(e)})
    (OUT/'rule_index_sources.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({r['id']:r['status'] for r in records}))
if __name__=='__main__':main()
