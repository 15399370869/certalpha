"""Publish the price-only account set with the unified interval metric definitions."""
import json, os, shutil
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
from replay_account_opening_week import C, R, ROOT, digest, read, save
from certalpha.trade_journal import validate_journal
from replay_account_price_v2 import O2, RESULT

OUT = O2 / 'dashboard'


def main(end='2026-12-15'):
    OUT.mkdir(exist_ok=True)
    days = [d for d in C['sessions'] if '2026-11-04' <= d <= end]
    eq = {d: {} for d in days}
    metrics, accept, orders, trades, daily = [], [], [], [], []
    for factor in C['factors']:
        a = factor['id']
        body = read(RESULT / 'journals' / (a + '.json'))
        j = body['journal']
        validate_journal(j)
        if body['account'] != a or j['dates'] != days or not j['complete'] or body['formal_forward_evidence'] is not False:
            raise ValueError(a)
        for r in j['daily']:
            eq[r['date']][a] = r['equity_cents']
            daily.append(dict(account=a, date=r['date'], equity_cny=r['equity_cents'] / 100, cash_cny=r['cash_cents'] / 100,
                              market_value_cny=r['market_value_cents'] / 100, net_return_day=r['net_return'],
                              cumulative_net_return=r['equity_cents'] / j['initial_cash_cents'] - 1, fills=r['fill_count'],
                              commission_cny=r['commission_cents'] / 100, stamp_tax_cny=r['stamp_tax_cents'] / 100,
                              corporate_action_cash_cny=r['corporate_action_cash_cents'] / 100))
        accept.append(dict(account=a, sha256=j['sha256'], file=digest(RESULT / 'journals' / (a + '.json'))))
        s = body['summary']
        metrics.append(dict(account=a, net_return=s['net_return'], gross_return=s['gross_return'], cash_weight=s['cash_weight'],
                            fills=len(j['trades']), orders=len(j['orders']), transaction_cost_cny=body['cost_detail']['total_cny']))
        for src, dest in [(j['orders'], orders), (j['trades'], trades)]:
            for item in src:
                dest.append(dict(account=a, **item))
    assert len(metrics) == len(C['factors']) and all(len(x) == len(C['factors']) for x in eq.values())
    m = pd.DataFrame(metrics)
    base = pd.DataFrame(eq['2026-11-04'], index=['2026-11-04']).T[ '2026-11-04']
    m['window_return'] = [eq[days[-1]][a] / base[a] - 1 for a in m.account]
    m['window_return_1209'] = [eq['2026-12-09'][a] / base[a] - 1 for a in m.account]
    pd.DataFrame(daily).to_csv(OUT / 'daily_account_settlements.csv', index=False)
    m.to_csv(OUT / 'account_metrics.csv', index=False)
    pd.DataFrame(orders).to_csv(OUT / 'all_simulated_orders.csv', index=False)
    pd.DataFrame(trades).to_csv(OUT / 'all_simulated_trades.csv', index=False)
    save(OUT / 'daily_equity_cents.json', eq)
    save(OUT / 'ledger_acceptance.json', dict(accounts=accept))
    w = m.window_return
    stocks = int(sum(1 for p in (O2 / 'bars').glob('*.csv') if p.stat().st_size > 200))
    ledger = OUT / 'historical_ledger'
    ledger.mkdir(exist_ok=True)
    for factor in C['factors']:
        src = RESULT / 'journals' / (factor['id'] + '.json')
        dest = ledger / src.name
        if not dest.exists() or digest(dest) != digest(src):
            shutil.copyfile(src, dest)
            if digest(dest) != digest(src):
                raise ValueError('ledger copy mismatch ' + factor['id'])
    summary = dict(status='REPLAY_COMPLETED', scope='RETROSPECTIVE_FULL_MARKET_PAPER_SIMULATION',
                   formal_forward_evidence=False, price_basis='raw traded price; no dividend or split events',
                   signal_day='2026-11-03', execution_day=days[0], valuation_day=days[-1], factor_count=len(C['factors']),
                   stocks=stocks, execution=C['execution'], frozen_contract_sha256=C['sha256'], settled_accounts=len(m), valuation_days=len(days),
                   account_days=len(m) * len(days),
                   window=dict(start=days[0], end=days[-1], definition='期末结算权益/期初结算权益-1; 期初=2026-11-04 收盘权益'),
                   net_return_median=float(w.median()), net_return_mean=float(w.mean()),
                   positive=int((w > 0).sum()), negative=int((w < 0).sum()), flat=int((w == 0).sum()),
                   comparison_1209=dict(net_return_median=float(m.window_return_1209.median()), net_return_mean=float(m.window_return_1209.mean()),
                                        positive=int((m.window_return_1209 > 0).sum()), negative=int((m.window_return_1209 < 0).sum())),
                   from_initial_median=float(m.net_return.median()), trade_count=len(trades), orders=len(orders),
                   cost_cny=float(m.transaction_cost_cny.sum()), recalculated_at=datetime.now(timezone.utc).isoformat())
    save(OUT / 'replay_summary.json', summary)
    inputs = [*sorted((O2 / 'bars').glob('*.csv')), *sorted(O2.glob('baostock_roster_*.csv')),
              R / 'historical_contract/contract.json', R / '2026-11-03/panel.parquet',
              *sorted((RESULT / 'signals').glob('*.json')),
              *(Path(__file__).parent / f for f in ['replay_account_price_v2.py']) ]
    save(OUT / 'source_manifest.json', [dict(path=str(p), sha256=digest(p)) for p in inputs])
    save(OUT / 'delivery.json', dict(status='REPLAY_COMPLETED', formal_forward_evidence=False,
                                     universe=dict(daily_stocks=stocks),
                                     historical_contract=dict(path=str(R / 'historical_contract/contract.json'), sha256=digest(R / 'historical_contract/contract.json')),
                                     records={n: dict(path=str((OUT / n).resolve()), sha256=digest(OUT / n)) for n in
                                              ['daily_equity_cents.json', 'account_metrics.csv', 'replay_summary.json', 'ledger_acceptance.json', 'all_simulated_orders.csv']}))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
