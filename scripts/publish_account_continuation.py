"""Check every journal before atomically selecting the continuous historical account set."""
import os,json,sys,csv,hashlib,shutil
from pathlib import Path
import pandas as pd
from datetime import datetime,timezone
from replay_account_opening_week import R,O,ROOT,C,read,save,digest
from certalpha.trade_journal import validate_journal
RESULT=O/'continuous'
OUT=O/'dashboard_v1'
def ref(path):return dict(path=str(path.resolve()),sha256=digest(path))
def main():
    OUT.mkdir(exist_ok=True);ledger=OUT/'historical_ledger';ledger.mkdir(exist_ok=True)
    days=[d for d in C['sessions'] if '2026-11-04'<=d<='2026-12-09']
    eq={d:{} for d in days};metrics=[];accept=[];orders=[];trades=[];actions=[];daily=[];early_changes=0
    orig_rows={r['account']:r for r in read(ROOT/'certalpha_runs/simulation_dashboard/nov5_replay/nov5_holdings_accounts.json')}
    for factor in C['factors']:
        a=factor['id'];p=RESULT/'journals'/(a+'.json')
        body=read(p);j=body['journal'];validate_journal(j)
        if body['account']!=a or j['dates']!=days or not j['complete'] or body['formal_forward_evidence'] is not False:raise ValueError(a)
        early=read(O/'opening_week'/(a+'.json'))['daily']
        if j['daily'][:len(early)]!=early:raise ValueError('independent CSMAR opening-week reconciliation failed: '+a)
        early_changes+=int(j['daily'][1]['equity_cents']!=round(orig_rows[a]['nov5_equity_cny']*100))
        rows=j['daily']
        for r in rows:
            eq[r['date']][a]=r['equity_cents']
            daily.append(dict(account=a,date=r['date'],equity_cny=r['equity_cents']/100,cash_cny=r['cash_cents']/100,
                market_value_cny=r['market_value_cents']/100,net_return_day=r['net_return'],
                cumulative_net_return=r['equity_cents']/j['initial_cash_cents']-1,fills=r['fill_count'],
                commission_cny=r['commission_cents']/100,stamp_tax_cny=r['stamp_tax_cents']/100,
                corporate_action_cash_cny=r['corporate_action_cash_cents']/100))
        published=ledger/p.name
        if not published.exists() or digest(published)!=digest(p):
            temp=published.with_suffix('.copy.tmp')
            shutil.copyfile(p,temp)
            if digest(temp)!=digest(p):raise ValueError('journal copy mismatch '+a)
            os.replace(temp,published)
        accept.append(dict(account=a,sha256=j['sha256'],**{'path':str(ledger/p.name),'file_sha256':digest(p)}))
        s=body['summary'];m=dict(account=a,net_return=s['net_return'],gross_return=s['gross_return'],cash_weight=s['cash_weight'],fills=len(j['trades']),orders=len(j['orders']),transaction_cost_cny=body['cost_detail']['total_cny'])
        if abs((1+m['net_return'])*j['initial_cash_cents']-rows[-1]['equity_cents'])>.51:raise ValueError('return mismatch '+a)
        metrics.append(m)
        for src,dest in [(j['orders'],orders),(j['trades'],trades),(j['actions'],actions)]:
            for item in src:dest.append(dict(account=a,**item))
    assert len(metrics)==455 and all(len(x)==455 for x in eq.values())
    pd.DataFrame(metrics).to_csv(OUT/'account_metrics.csv',index=False)
    pd.DataFrame(daily).to_csv(OUT/'daily_account_settlements.csv',index=False)
    for records,name in [(orders,'orders'),(trades,'trades'),(actions,'actions')]:
        pd.DataFrame(records).to_csv(OUT/('all_simulated_'+name+'.csv'),index=False)
    save(OUT/'daily_equity_cents.json',eq);save(OUT/'ledger_acceptance.json',dict(accounts=accept))
    m=pd.DataFrame(metrics);last_roster=pd.read_csv(O/'baostock_roster_2026-12-08.csv',dtype=str)
    count=int((last_roster.code.str.startswith(('sh.60','sh.68','sz.00','sz.30'))&~last_roster.code_name.str.contains('退',na=False)).sum())
    summary=dict(status='REPLAY_COMPLETED',scope='RETROSPECTIVE_FULL_MARKET_PAPER_SIMULATION',formal_forward_evidence=False,
        signal_day='2026-11-03',execution_day=days[0],valuation_day=days[-1],stocks=5223,last_signal_roster=count,factor_count=455,
        execution=C['execution'],frozen_contract_sha256=C['sha256'],settled_accounts=455,valuation_days=len(days),account_days=455*len(days),
        corrected_nov5_accounts=early_changes,net_return_median=m.net_return.median(),net_return_mean=m.net_return.mean(),
        positive=int((m.net_return>0).sum()),negative=int((m.net_return<0).sum()),trade_count=len(trades),orders=len(orders),
        cost_cny=float(m.transaction_cost_cny.sum()),signals=sorted(['2026-11-03',*read(RESULT/'eligible.json')]),
        recalculated_at=datetime.now(timezone.utc).isoformat())
    save(OUT/'replay_summary.json',summary)
    for day in days:
        src=O/f'baostock_roster_{day}.csv'
        if not src.exists():continue
        with src.open(encoding='utf8') as fh:
            roster=[dict(code=r['code'][3:],name=r['code_name'],roster_asof=day) for r in csv.DictReader(fh)
                    if r['code'].startswith(('sh.60','sh.68','sz.00','sz.30'))]
        d=OUT/day;d.mkdir(exist_ok=True);save(d/'roster.json',roster);save(d/'bundle.json',dict(roster=ref(d/'roster.json')))
    inputs=[*sorted((O/'bars').glob('*.csv')),*sorted((O/'baostock_dividends').glob('*.json')),
            *sorted(O.glob('baostock_roster_*.csv')),O/'dividend_query.json',O/'rights_latest.json',O/'reference_audit.json',
            ROOT/'data_csmar/TRD_Dalyr/2026_p_uploaded_20261109.parquet',R/'historical_contract/contract.json',R/'historical_contract/registry.json',
            R/'2026-11-03/panel.parquet',R/'2026-11-04/panel.parquet',R/'2026-11-04/actions.json',RESULT/'actions.json',O/'close_crosscheck.json',O/'prefix_check.json',
            *sorted((RESULT/'signals').glob('*.json')),*(Path(__file__).parent/f for f in ['replay_account_opening_week.py','replay_account_continuation.py','backfill_account_replay_bars.py'])]
    if read(O/'prefix_check.json')['mismatched']:raise ValueError('truncated input changed rankings')
    save(OUT/'source_manifest.json',[ref(p) for p in inputs])
    names=['daily_equity_cents.json','daily_account_settlements.csv','replay_summary.json','ledger_acceptance.json','account_metrics.csv','all_simulated_orders.csv','all_simulated_trades.csv','all_simulated_actions.csv','source_manifest.json']
    save(OUT/'delivery.json',dict(status='REPLAY_COMPLETED',formal_forward_evidence=False,historical_contract=ref(R/'historical_contract/contract.json'),
                                  universe=dict(daily_stocks=5223),records={n:ref(OUT/n) for n in names}))
    cat=ROOT/'certalpha_runs/simulation_dashboard/catalog.json';catalog=read(cat)
    entry=next(r for r in catalog['datasets'] if r['id']=='full-market-20261103')
    entry.update(root=str(OUT),original_root=str(R),continuous_journals=True,label='455 个账户 · 连续历史回放 · 11-04 至 12-09')
    sys.path.insert(0,str(ROOT/'scripts/simulation_dashboard'))
    from data import load_snapshot,load_account,load_orders
    snapshot=load_snapshot(entry)
    assert snapshot['overview_day']==days[-1] and len(snapshot['equity_history'])==len(days) and len(load_orders(entry))==len(orders)
    for a in ['qlib_alpha158_beta5','qlib_alpha158_kmid']:load_account(entry,a,snapshot['journal_hashes'][a])
    before=OUT/'catalog_before.json'
    if not before.exists():before.write_bytes(cat.read_bytes())
    tmp=cat.with_suffix('.continuation.tmp');save(tmp,catalog);os.replace(tmp,cat)
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__': main()
