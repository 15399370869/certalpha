"""Retrospective daily raw bars and trading status for dated SH/SZ replay universes."""
import csv,json,socket,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

OUT=Path(__file__).resolve().parents[1]/'outputs/account_continuation_20261210'
FIELDS='date,code,open,high,low,close,preclose,volume,amount,tradestatus,isST'

def fetch(args):
    codes,deps=args
    sys.path.insert(0,deps)
    import baostock as bs
    socket.setdefaulttimeout(18)
    for login_attempt in range(4):
        if bs.login().error_code=='0':break
        time.sleep(2+login_attempt)
    else:raise RuntimeError('historical daily login unavailable')
    try:
        for code in codes:
            p=OUT/'bars'/(code+'.csv')
            if p.exists():continue
            for attempt in range(2):
                try:
                    q=bs.query_history_k_data_plus(code,FIELDS,start_date='2026-11-04',end_date='2026-12-09',frequency='d',adjustflag='3')
                    rows=[]
                    while q.error_code=='0' and q.next():rows.append(q.get_row_data())
                    if q.error_code!='0' or not rows or any(r[1]!=code for r in rows):raise ValueError('invalid response')
                    tmp=p.with_suffix('.pending')
                    with tmp.open('w',newline='',encoding='utf8') as f:
                        w=csv.writer(f);w.writerow(q.fields);w.writerows(rows)
                    tmp.replace(p);break
                except Exception:
                    if not attempt:
                        bs.logout();time.sleep(1);bs.login()
    finally:bs.logout()

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    active=json.loads((root/'certalpha_runs/factor_forward_accounts_20261103_v1/active.json').read_text(encoding='utf8'))
    codes=set()
    for p in OUT.glob('baostock_roster_*.csv'):
        with p.open(encoding='utf8') as f:
            codes.update(r['code'] for r in csv.DictReader(f) if r['code'].startswith(('sz.00','sz.30','sh.60','sh.68')))
    assert len(codes)>5000
    dest=OUT/'bars';dest.mkdir(exist_ok=True);codes=sorted(c for c in codes if not (dest/(c+'.csv')).exists())
    with ProcessPoolExecutor(2) as pool:list(pool.map(fetch,[(codes[i::2],active['baostock_dependencies']) for i in range(2)]))
    print('archived',len(list(dest.glob('*.csv'))),flush=True)
