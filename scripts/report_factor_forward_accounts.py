"""Human-readable account inventory; never writes signals or execution ledgers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--runtime',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    manifest=json.loads((a.runtime/'runtime_manifest.json').read_text(encoding='utf-8'))
    for rel,expected in manifest.items():
        if hashlib.sha256((a.runtime/rel).read_bytes()).hexdigest()!=expected:raise ValueError('frozen runtime changed: '+rel)
    sys.path.insert(0,str(a.runtime.resolve()))
    from certalpha.factor_forward_accounts import status,verified,connection
    s=status(a.root);c=verified(a.root)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'status.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8')
    with (a.out/'accounts.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['因子编号','冻结表达式','方向','初始模拟资金','信号记录数（含失败）','有效信号日数','失败信号日数','最新账户净收益','状态'])
        for factor,account in zip(c['factors'],s['accounts']):
            summary=account['latest_settlement']
            with connection(a.root) as db:
                records=[json.loads(r[0]) for r in db.execute('SELECT body FROM signals WHERE account=?',(factor['id'],))]
            valid=sum(r['status']=='SIGNAL_SEALED' for r in records)
            failures=len(records)-valid
            writer.writerow([factor['id'],factor['expression'],'原公式高分买入',c['execution']['capital_cny'],
                account['signal_days'],valid,failures,summary['net_return'] if summary else '',
                ('已生成模拟账本；含失败信号' if failures else '已生成模拟账本') if summary else '等待未来行情与合格输入'])
    print(json.dumps({'account_count':s['account_count'],'first_signal_date':s['first_signal_date'],
        'accounts_with_signals':sum(x['signal_days']>0 for x in s['accounts']),
        'accounts_with_settlement':sum(x['latest_settlement'] is not None for x in s['accounts']),
        'out':str(a.out.resolve())},ensure_ascii=False))


if __name__=='__main__':main()
