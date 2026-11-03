"""Separate acceptance of evidence amendments and dated settlement mechanics.

Real 2022 events/calendar, declared 1000-share opening fixtures, no strategy P&L.
The oracle uses source allocation fields rather than the normalized split ratio.
"""
import csv
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha import csmar_loader
from certalpha.action_supplements import REGISTRY_REL
from certalpha.csmar_settlement import load_csmar_settlement_package, require_settlement_rows
from certalpha.strict_execution_inputs import SettlementBook
from certalpha.pit_data import get_panel, get_corporate_actions
from certalpha.evaluation_protocol import content_hash

OUT = ROOT/'certalpha_runs/st_action_acceptance_20261103'


def save(name, obj):
    with (OUT/name).open('x', encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    OUT.mkdir(exist_ok=True)
    paths = [ROOT/'certalpha'/n for n in ['pit_data.py','st_evidence.py',
        'action_supplements.py','csmar_settlement.py','strict_execution_inputs.py']]
    paths += [Path(__file__), ROOT/REGISTRY_REL]
    sha = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    code = {str(p):sha(p) for p in paths}
    pit = get_panel(fields=['is_st','is_star_st','universe_member'],universe='hs300',
        start='2022-01-04',end='2022-04-29',asof_rule='after_close',adjustment='raw')
    if int((pit.field('is_st').isna() & pit.field('universe_member').fillna(False)).to_numpy().sum()):
        raise ValueError('ST acceptance regressed')
    package = load_csmar_settlement_package(root=ROOT,data_dir=ROOT/'data_csmar',
        codes=pit.bundle.codes,start='2022-01-04',end='2022-04-29',cash_basis='supplier_reported_gross')
    # The 12-event scope was selected in the prior source audit, before this
    # replay. Preserve undated history as BLOCKED in the unrestricted import.
    unrestricted = package
    snapshot = (ROOT/REGISTRY_REL).parent/'hs300_sample_corporate_action_source.csv'
    source = list(csv.DictReader(snapshot.open(encoding='utf-8-sig')))
    approved_keys = [(r['Stkcd'], *(str(int(Decimal(r[f]))) for f in ['Finyear','Disye','Rank']))
                     for r in source]
    if sorted(tuple(r['event_key']) for r in package['rows']) != sorted(approved_keys):
        raise ValueError('accepted event identities differ from previously audited scope')
    save('event_replay_contract.json',{'schema':'certalpha.event-mechanics-replay/v1',
        'event_keys':approved_keys,'source_snapshot_sha256':sha(snapshot),
        'initial_shares_per_security':1000,'cash_basis':'supplier_reported_gross',
        'fractional_policy':'require_exact','event_selection':'prior source audit, no outcome selection',
        'not_a_strategy_backtest':True,'unrestricted_import_status':unrestricted['status'],
        'unrestricted_rejections':unrestricted['rejected']})
    package = {**unrestricted,'rows':unrestricted['rows'],'rejected':[],
        'rejected_rows':0,'source_rows':len(approved_keys),'reason_counts':{},
        'status':'MAPPED_FOR_SCENARIO','scope':'closed 12-event mechanics fixture only',
        'unrestricted_import_status':unrestricted['status'],
        'excluded_unresolved_events':unrestricted['rejected'],
        'parent_unrestricted_package_sha256':unrestricted['sha256'],
        'event_scope_contract_sha256':sha(OUT/'event_replay_contract.json')}
    package['source_files_sha256']={**unrestricted['source_files_sha256'],
        str(OUT/'event_replay_contract.json'):sha(OUT/'event_replay_contract.json')}
    package['sha256']=content_hash({k:v for k,v in package.items() if k!='sha256'})
    rows = require_settlement_rows(package)
    if len(rows)!=12 or package['event_supplements']['applied_fields']!=20:
        raise ValueError('event supplement acceptance scope mismatch')
    diagnostic = get_corporate_actions(codes=pit.bundle.codes,start='2022-01-04',end='2022-04-29')
    if diagnostic['metadata']['event_quality']['missing_share_legs_assumed_zero_for_diagnostic_only']!=0:
        raise ValueError('diagnostic still using unexplained zero assumptions')
    save('strict_settlement_package.json',package)
    save('stage2_event_acceptance.json',{'status':'PASS_SCOPED','events':len(rows),
        'amended_events':11,'amended_fields':20,'rejected_events':package['rejected_rows'],
        'unrestricted_import_status':unrestricted['status'],
        'unrestricted_rejected_events':unrestricted['rejected_rows'],
        'diagnostic_quality':diagnostic['metadata']['event_quality'],
        'strict_package_sha256':package['sha256'],'source_code_sha256':code,
        'scope':'12 implemented 2022 sample events, gross cash scenario',
        'full_market_pit_certified':False,'investor_tax_model_certified':False})

    registry = json.loads((ROOT/REGISTRY_REL).read_text(encoding='utf-8'))
    amendments = {tuple(e['event_key']):e['changes'] for e in registry['events']}
    oracle = {}
    for r in source:
        key = (r['Stkcd'], *(str(int(Decimal(r[f]))) for f in ['Finyear','Disye','Rank']))
        amended = {**r, **amendments.get(key,{})}
        # Deliberately derive from original per-share fields, not normalized n/d.
        cash = int((Decimal(1000)*Decimal(amended['Btperdiv'])*100).quantize(Decimal(1),rounding=ROUND_HALF_UP))
        extra = Decimal(1000)*(Decimal(amended['Perspt'])+Decimal(amended['Pertran']))
        if extra!=int(extra):raise ValueError('fixture must have exact share rights')
        oracle[r['Stkcd']] = {'cash_cents':cash,'extra':int(extra),
            'ex':r['Exdistdt'],'pay':r['Divdt'],'release':r['Paydt'] or None}
    market = csmar_loader._load_table('TRD_Dalyr',year_lo=2022,year_hi=2022)
    calendar = sorted(set(str(x)[:10] for x in market['Trddt']
        if '2022-01-04'<=str(x)[:10]<='2022-05-06'))
    calendar_files = {str(p):sha(p) for p in (ROOT/'data_csmar/TRD_Dalyr').glob('2022*.parquet')}
    book = SettlementBook(rows,calendar[0])
    positions = {r['instrument']:1000 for r in rows}
    book.after_close(calendar[0],positions)
    ledger=[];cash_total=0;shares_total=0
    for day in calendar[1:]:
        actions,saleable = book.before_open(day,positions)
        cash_today=0;shares_today={}
        for a in actions:
            if a.kind=='CASH_PAYMENT':cash_today+=a.cash_amount_cents
            elif a.kind=='SHARE_CREDIT':
                positions[a.instrument]+=a.share_credit_qty
                shares_today[a.instrument]=a.share_credit_qty
        cash_total+=cash_today;shares_total+=sum(shares_today.values())
        expected_cash=sum(v['cash_cents'] for v in oracle.values() if v['pay']<day)
        expected_receivable=sum(v['cash_cents'] for v in oracle.values() if v['ex']<=day<=v['pay'])
        if cash_total!=expected_cash or book.receivable_cents!=expected_receivable:
            raise ValueError('cash or receivable mismatch on '+day)
        for c,v in oracle.items():
            expected_position=1000+(v['extra'] if v['ex']<=day else 0)
            expected_saleable=1000+(v['extra'] if v['extra'] and v['release']<=day else 0)
            if positions[c]!=expected_position or saleable[c]!=expected_saleable:
                raise ValueError('position/release mismatch '+c+' '+day)
        ledger.append({'date':day,'cash_payment_cents':cash_today,'cash_received_total_cents':cash_total,
            'share_credits':shares_today,'positions':dict(positions),'saleable':saleable,
            'receivable_cents':book.receivable_cents,'oracle_match':True})
        book.after_close(day,positions)
    if len(book.issued)!=12 or book.receivable_cents or book.locked:
        raise ValueError('unsettled sample event')
    if {str(p):sha(p) for p in paths}!=code:
        raise ValueError('code changed during replay')
    require_settlement_rows(package)
    if any(sha(Path(p))!=h for p,h in calendar_files.items()):
        raise ValueError('calendar source changed')
    save('settlement_daily_ledger.json',ledger)
    save('settlement_event_ledger.json',book.audit)
    save('stage3_settlement_acceptance.json',{'status':'PASS_SCOPED',
        'scope':'12 real events, real 2022 calendar; synthetic constant opening inventory of 1000 shares per security',
        'sessions_checked':len(ledger),'events_settled':len(book.issued),
        'cash_received_cents':cash_total,'shares_credited':shares_total,
        'receivable_remaining_cents':book.receivable_cents,'locked_remaining':len(book.locked),
        'daily_oracle_matches':len(ledger),'source_code_sha256':code,'calendar_files_sha256':calendar_files,
        'tax_basis':'supplier_reported_gross; no investor-specific withholding',
        'cash_timing':'date-only payment available at next observed trading session',
        'fractional_policy':'require_exact; fixture avoids fractional allocations',
        'strategy_backtest':False,'full_settlement_certified':False,'independent_evaluation':False})
    print(json.dumps({'stage2':'PASS_SCOPED','stage3':'PASS_SCOPED','events':12,
        'cash_received_cents':cash_total,'shares_credited':shares_total,'sessions':len(ledger)}))


if __name__=='__main__':main()
