"""Revalidate unchanged event mechanics through the newly scoped strict import."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from certalpha.csmar_settlement import require_settlement_rows
from certalpha.strict_execution_inputs import SettlementBook


def main():
    out=ROOT/'certalpha_runs/data_acceptance_2015_20261103'
    old=ROOT/'certalpha_runs/st_action_acceptance_20261103'
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    index=json.loads((old/'acceptance_index.json').read_text(encoding='utf-8'))
    previous=old/'settlement_daily_ledger.json'
    if sha(previous)!=index['files_sha256'][str(previous)]:
        raise ValueError('previous ledger changed')
    package=json.loads((out/'sample_strict_settlement_after_scope.json').read_text(encoding='utf-8'))
    rows=require_settlement_rows(package)
    if len(rows)!=12 or package['rejected_rows']:
        raise ValueError('sample strict import did not clear')
    ledger=json.loads(previous.read_text(encoding='utf-8'))
    positions={r['instrument']:1000 for r in rows}
    book=SettlementBook(rows,'2022-01-04');book.after_close('2022-01-04',positions)
    total=0
    for expected in ledger:
        day=expected['date'];actions,saleable=book.before_open(day,positions)
        cash=0;shares={}
        for a in actions:
            if a.kind=='CASH_PAYMENT':cash+=a.cash_amount_cents
            elif a.kind=='SHARE_CREDIT':
                positions[a.instrument]+=a.share_credit_qty;shares[a.instrument]=a.share_credit_qty
        total+=cash
        got={'date':day,'cash_payment_cents':cash,'cash_received_total_cents':total,
             'share_credits':shares,'positions':dict(positions),'saleable':saleable,
             'receivable_cents':book.receivable_cents,'oracle_match':True}
        if got!=expected:raise ValueError('settlement replay changed on '+day)
        book.after_close(day,positions)
    paths=[ROOT/'certalpha'/n for n in ['csmar_settlement.py','settlement_scope.py',
        'action_supplements.py','strict_execution_inputs.py']]+[Path(__file__)]
    report={'status':'PASS_SCOPED','sample_import_status':package['status'],
        'rejected':package['rejected_rows'],'excluded_event_count':len(package['scope_exclusions']['excluded_events']),
        'events':len(rows),'daily_ledger_matches':len(ledger),'cash_cents':total,
        'source_package_sha256':sha(out/'sample_strict_settlement_after_scope.json'),
        'previous_ledger_sha256':sha(previous),'code_sha256':{str(p):sha(p) for p in paths},
        'scope':'12 real events; 1000 initial shares per security; gross cash, exact fractional policy',
        'full_market_settlement_certified':False,'raw_history_deleted':False}
    with (out/'settlement_replay_after_scope.json').open('x',encoding='utf-8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
