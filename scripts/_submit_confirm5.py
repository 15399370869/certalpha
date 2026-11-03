# -*- coding: utf-8 -*-
import json, urllib.request
HOST = 'http://127.0.0.1:8600'
sel = json.load(open('certalpha_runs/selected_diverse5.json', encoding='utf-8'))
HYP = {
 'F003': '量价相关3日EMA平滑: 短期量价背离的持续性信号, 中小盘定价效率低故衰减慢',
 'F021': '量价相关10日EMA平滑: 背离持续性的中期版本',
 'F025': '乖离期限结构(5-60)×成交额相关复合: 短长均线差叠加资金流确认',
 'F034': '量价相关10日原始: 价涨量增=一致/价涨量缩=背离',
 'F043': '成交额相关7日: 资金流维度的量价背离',
}
rids = {}
for s in sel:
    payload = json.dumps({'kind': 'confirm', 'factor': {
        'expression': s['expr'], 'name': f"{s['id']}_双验证ZZ1000",
        'hypothesis': HYP[s['id']], 'family': 'vol_price_corr',
        'data_source': 'akshare', 'universe': 'zz1000'}}, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(f'{HOST}/api/workspace/runs', data=payload,
                                 headers={'Content-Type': 'application/json', 'Origin': HOST})
    d = json.loads(urllib.request.urlopen(req, timeout=15).read())
    rids[s['id']] = d.get('runId')
    print(s['id'], '->', d.get('runId'), flush=True)
json.dump(rids, open('certalpha_runs/confirm5_rids.json', 'w'), indent=1)
