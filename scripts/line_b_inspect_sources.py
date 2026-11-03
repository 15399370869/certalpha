from pathlib import Path
import json,re,pandas as pd
b=Path(__file__).resolve().parents[1]/'certalpha_runs/parallel_abcd_20261030/B'
p=Path(json.loads((b/'authority_probe_latest.json').read_text())['run'])
a=pd.read_parquet(p/'sse_1.parquet')
print(a[a.A_STOCK_CODE=='600018'].to_json(orient='records'))
print(a[['STATE_CODE','STATE_CODE_STOCK','PRODUCT_STATUS']].drop_duplicates().to_json(orient='records'))
patterns={'sse_suspend_page':['sqlId','data-table','suspension','commonQuery'],
'sse_risk_plate':['sqlId','data-table','risk'],
'sse_table_config':['bond_14526_js_suspension_stock','"suspension"'],
'tencent_data_js':['[47]','[48]','[4]','ztPrice','upLimit','quote'],
'tencent_bundle_js':['[47]','[48]','"47"','"48"']}
for k,terms in patterns.items():
    v=(p/(k+'.body')).read_text(encoding='utf8')
    print(json.dumps({k:[{'term':term,'hits':[v[max(0,m.start()-90):m.end()+220] for m in list(re.finditer(re.escape(term),v))[:5]]} for term in terms]},ensure_ascii=True))
