"""Archive current-query security master and adjustment factors for frozen D2 names."""
import argparse,json,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.public_factor_catalog import file_sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--deps',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.deps));import baostock as bs
    plan=json.loads((a.run/'capture/plan.json').read_text(encoding='utf-8'))
    out=a.run/'lifecycle_adjustment';out.mkdir(exist_ok=False)
    def save(name,value): (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    def query(fn,params):
        r=fn(**params);rows=[]
        while r.error_code=='0' and r.next():rows.append(r.get_row_data())
        return dict(parameters=params,columns=r.fields,rows=rows,error_code=r.error_code,error_msg=r.error_msg,
                    retrieved_at=datetime.now(timezone.utc).isoformat(),vintage='current_query_not_historical_publication')
    login=bs.login()
    if login.error_code!='0':raise RuntimeError(login.error_msg)
    try:
        save('stock_basic.json',query(bs.query_stock_basic,{}))
        for i,c in enumerate(plan['context_stocks'],1):
            code=('sh.' if c.startswith('6') else 'bj.' if c.startswith(('4','8','9')) else 'sz.')+c
            save(c+'.json',query(bs.query_adjust_factor,dict(code=code,start_date='1990-01-01',end_date=plan['end'])))
            if i%20==0:print('adjustment',i,'/',len(plan['context_stocks']),flush=True)
    finally:bs.logout()
    save('manifest.json',dict(schema='d2-source-lifecycle-adjustment/v1',stocks=plan['context_stocks'],end=plan['end'],
        capture_plan_sha256=file_sha(a.run/'capture/plan.json'),files={p.name:file_sha(p) for p in out.glob('*.json')},
        historical_publication_authenticated=False))
if __name__=='__main__':main()
