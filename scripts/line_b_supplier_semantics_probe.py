from pathlib import Path
import json,re,requests
from datetime import datetime,timezone
from certalpha.daily_sim_campaign import save_new,sha

ROOT=Path(__file__).resolve().parents[1]
def main():
    base=ROOT/'certalpha_runs/parallel_abcd_20261030/B';out=Path(json.loads((base/'authority_probe_latest.json').read_text())['run'])
    urls={'tencent_data_js':'https://wzq.gtimg.com/resources/web-quota-page/SuperData_v20260825.js',
          'tencent_bundle_js':'https://st.gtimg.com/quotes/hs-fund/bundle.13362df9.js',
          'sse_table_config':'https://www.sse.com.cn/xhtml/js/common/table_config.js?v=V3.8.1_20260819',
          'sse_risk_plate':'https://www.sse.com.cn/disclosure/listedinfo/riskplate/',
          'szse_st_rule':'https://www.szse.cn/www/investor/knowledge/t20220414_592386.html'}
    scripts=json.loads((out/'tencent_page_scripts.json').read_text(encoding='utf8'))['scripts']
    bundles=[u for u in scripts if re.search(r'/bundle\.[^/]+\.js',u)]
    data=[u for u in scripts if 'SuperData_' in u]
    if len(bundles)!=1:raise ValueError('supplier current bundle not uniquely identified')
    urls['tencent_bundle_js']=bundles[0]
    if len(data)==1:urls['tencent_data_js']=data[0]
    for key,url in urls.items():
        try:
            r=requests.get(url,headers={'User-Agent':'Mozilla/5.0','Referer':'https://gu.qq.com/' if 'gtimg' in url else 'https://www.sse.com.cn/'},timeout=20)
            p=out/(key+'.body');p.write_bytes(r.content);r.raise_for_status()
            save_new(out/(key+'.json'),{'url':url,'observed_at_utc':datetime.now(timezone.utc).isoformat(),'sha256_body':sha(p),'status_code':r.status_code})
            r.encoding='utf8';text=r.text
            hits=[]
            for word in ['涨停','跌停','zdf','preClose','preclose','upstop','upPrice','limitUp','limit_up','suspension','COMMON_SSE_CP_GPJCTPZ_JYTS','sqlId']:
                for m in list(re.finditer(re.escape(word),text))[:4]:hits.append(text[max(0,m.start()-100):m.end()+150])
            print(key,len(r.content),hits[:14],flush=True)
        except Exception as exc:save_new(out/(key+'_failure.json'),{'error':str(exc)})

if __name__=='__main__':main()
