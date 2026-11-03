from pathlib import Path
from datetime import datetime,timezone
import json,re,requests
from certalpha.daily_sim_campaign import save_new,sha
ROOT=Path(__file__).resolve().parents[1]
base=ROOT/'certalpha_runs/parallel_abcd_20261030/B';out=Path(json.loads((base/'authority_probe_latest.json').read_text())['run'])
urls={'sse_full_loader':'https://www.sse.com.cn/xhtml/js/sse_full.js',
 'sse_common_table':'https://www.sse.com.cn/xhtml/js/common/common_table.js'}
for key,url in urls.items():
    try:
        r=requests.get(url,headers={'Referer':'https://www.sse.com.cn/','User-Agent':'Mozilla/5.0'},timeout=20);r.raise_for_status()
        p=out/(key+'.body');p.write_bytes(r.content);save_new(out/(key+'.json'),{'url':url,'received_at_utc':datetime.now(timezone.utc).isoformat(),'sha256_body':sha(p)})
        r.encoding='utf8'
        hits=[r.text[max(0,m.start()-90):m.end()+190] for term in ['suspension','riskplate','sqlId','require','commonQuery'] for m in list(re.finditer(re.escape(term),r.text))[:5]]
        print(json.dumps({key:hits},ensure_ascii=True))
    except Exception as exc:print(key,str(exc))
t=(out/'tencent_bundle_js.body').read_text(encoding='utf8')
for term in ['\\u6628\\u6536','zsj:',':t[4]','price_ceiling:t[47]']:
    print(json.dumps({'TencentTerm':term,'hits':[t[max(0,m.start()-90):m.end()+170] for m in list(re.finditer(re.escape(term),t))[:5]]},ensure_ascii=True))
