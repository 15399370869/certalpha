"""Descriptive forward metrics from immutable ledgers; no profitability claim."""
import json
from pathlib import Path
import csv
import math
import numpy as np
from .factor_forward_accounts import verified,connection
from .trade_journal import validate_journal,export_csv
from .evaluation_protocol import content_hash


def performance(journal):
    returns=np.asarray(validate_journal(journal),dtype=float)
    initial=journal['initial_cash_cents'];rows=journal['daily']
    equity=np.asarray([initial]+[r['equity_cents'] for r in rows],dtype=float)
    dd=equity/np.maximum.accumulate(equity)-1
    n=len(returns);std=float(returns.std(ddof=1)) if n>=2 else None
    return dict(observed_sessions=n,equity_cny=float(equity[-1]/100),net_return=float(equity[-1]/initial-1),
        max_drawdown=float(-dd.min()),latest_daily_return=float(returns[-1]) if n else None,
        cash_cny=rows[-1]['cash_cents']/100 if n else initial/100,
        filled_trades=sum(r['fill_count'] for r in rows),
        annualized_volatility=std*math.sqrt(252) if n>=20 else None,
        sharpe_zero_risk_free=float(returns.mean()/std*math.sqrt(252)) if n>=60 and std and std>0 else None,
        sharpe_min_sessions=60,volatility_min_sessions=20,formal_delta_u=None)


def export(root,out):
    c=verified(root);out=Path(out);out.mkdir(parents=True,exist_ok=False);rows=[]
    with connection(root) as db:
        for factor in c['factors']:
            ident=factor['id'];entry=db.execute('SELECT body FROM settlements WHERE account=? ORDER BY day DESC LIMIT 1',(ident,)).fetchone()
            signals=[json.loads(r[0]) for r in db.execute('SELECT body FROM signals WHERE account=? ORDER BY day',(ident,))]
            record=dict(factor=ident,capital_cny=c['execution']['capital_cny'],signal_days=len(signals),
                valid_signal_days=sum(s['status']=='SIGNAL_SEALED' for s in signals),failed_signal_days=sum(s['status']!='SIGNAL_SEALED' for s in signals))
            if entry:
                body=json.loads(entry[0])
                if body['sha256']!=content_hash({k:v for k,v in body.items() if k!='sha256'}):raise ValueError('settlement changed')
                journal=body['journal'];record.update(performance(journal))
                record.update(body['summary']);record.update(day=body['day'],status=body['status'])
                ic=body.get('factor_ic',{})
                record.update(mean_rankic=ic.get('mean_rankic'),matured_ic_dates=ic.get('n_signal_dates',0),
                    ic_positive_share=ic.get('positive_share'),total_cost_cny=body.get('cost_detail',{}).get('total_cny'))
                folder=out/ident;folder.mkdir()
                for table in ['daily','orders','trades','positions','actions']:(folder/(table+'.csv')).write_bytes(export_csv(journal,table))
            else:record.update(status='WAITING_FORWARD_SETTLEMENT',equity_cny=c['execution']['capital_cny'],observed_sessions=0,net_return=None,formal_delta_u=None)
            rows.append(record)
    report=dict(contract_sha256=c['sha256'],first_signal_date=c['first_signal_date'],accounts=rows,
        statistical_family_size=c['statistical_family_size'],claim='Descriptive forward paper-account observations only; no significance or independent profitability established.')
    (out/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    return dict(path=str(out.resolve()),accounts=len(rows),settled_accounts=sum(r['observed_sessions']>0 for r in rows))
