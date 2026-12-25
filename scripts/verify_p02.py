"""Bound 002884 historical simulation using the production settlement and matcher."""
from pathlib import Path
import sys, json, hashlib, csv
from datetime import date
from decimal import Decimal
import pandas as pd
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from certalpha.strict_execution_inputs import SettlementBook
from certalpha.execution_core import run_day
from certalpha.execution_schema import PortfolioState,MarketBar,InstrumentState,ExecutionPolicy,DEFAULT_POLICY_VALUES
from certalpha.execution_rates import default_stamp_calendar
from certalpha.rights_settlement import reconcile_rights
from certalpha.execution_schema import _encode

def main():
    src=R/'certalpha_runs/state_rights_finance_closure_20261103_v1'
    out=R/'certalpha_runs/p02_unified_settlement_20261103';out.mkdir(exist_ok=True)
    old=json.loads((src/'002884_rights_replay.json').read_text(encoding='utf8'))
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    for receipt in old['sources']:
        assert sha(receipt['path'])==receipt['sha256']
    source=old['sources'][1]
    event=dict(kind='RIGHTS_ISSUE', event_id='002884-2020-rights',instrument='002884',
        source_ref=source['path'],source_sha256=source['sha256'],record_date='2020-03-20',
        payment_date='2020-03-23',ex_date='2020-03-31',share_available_date='2020-04-09',
        known_at='2020-03-19T00:00:00+08:00',decision_at='2020-03-20T16:00:00+08:00',
        subscription_decision='subscribe_all',rights_ratio='.3',subscription_price='7.71')
    book=SettlementBook([event],'2020-03-19');book.after_close('2020-03-20',{'002884':1000})
    prior=PortfolioState(asof_date=date(2020,3,20),cash_cents=1000000,positions={'002884':1000},cost_basis_cents={'002884':1589000})
    raw=pd.read_csv(src/'002884_raw_event_window.csv',dtype=str).set_index('Trddt')
    expected=pd.read_csv(src/'002884_subscription_ledger.csv',dtype=str).set_index('date')
    last=Decimal('15.89');rows=[];pending={};prev='2020-03-20'
    for ts in pd.bdate_range('2020-03-23','2020-04-09'):
        d=str(ts.date())
        if d=='2020-04-06':continue
        observed=d in raw.index
        if observed:last=Decimal(raw.loc[d,'Clsprc'])
        actions,saleable=book.before_open(d,prior.positions)
        bar=MarketBar.from_record(dict(date=d,instrument='002884',open=float(last),high=float(last),low=float(last),close=float(last),volume=0,amount=0))
        state=InstrumentState.from_record(dict(date=d,instrument='002884',listed=True,st=False,suspended=not observed,board='MAIN',lot_size=100,currency='CNY',listing_date='2017-03-17'))
        res=run_day(signal_date=date.fromisoformat(prev),exec_date=ts.date(),signals=(),prior=prior,bars_signal={},bars_exec={'002884':bar},states_exec={'002884':state},liquidity={},prior_orders=(),actions=actions,policy=ExecutionPolicy.from_record(DEFAULT_POLICY_VALUES),calendar=default_stamp_calendar(),sellable_positions=saleable)
        snapshot=book.after_close(d,res.positions_end,prices={'002884':str(last)})
        value=reconcile_rights(pending,snapshot['rights'],_encode(res),d)
        cash=res.cash_row.end_cents;qty=res.positions_end['002884'];nav=cash+qty*int(last*100)+value
        exp=expected.loc[d]
        assert cash==int(Decimal(exp['cash'])*100) and nav==int(Decimal(exp['nav'])*100)
        assert saleable['002884']==int(Decimal(exp['tradable_shares']))
        assert res.cost_basis_end['002884']==1589000+(231300 if d>='2020-04-09' else 0)
        rows.append(dict(date=d,cash_cents=cash,shares=qty,sellable=saleable['002884'],pending_shares=sum(r['quantity'] for r in pending.values()),pending_value_cents=value,equity_cents=nav,settlement=snapshot,execution=_encode(res)))
        prior=PortfolioState(asof_date=ts.date(),cash_cents=cash,positions=dict(res.positions_end),cost_basis_cents=dict(res.cost_basis_end));prev=d
    (out/'002884_production_ledger.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    report=dict(status='PASS_BOUND_PRODUCTION_SETTLEMENT',production_rights_executor_integrated=True,days=len(rows),
        event=event,sources=old['sources'],source_ledger_sha256=sha(src/'002884_subscription_ledger.csv'),
        ledger_sha256=sha(out/'002884_production_ledger.json'),
        boundary='Historical simulation; payment day and decision timestamp are scenario assumptions, not historic account receipts. No orders in bound event replay; order and paper-prefix integration covered by tests. Not full-market corporate-action coverage or formal forward certification.')
    (out/'delivery.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:report[k] for k in ('status','production_rights_executor_integrated','days')}))
if __name__=='__main__':main()
