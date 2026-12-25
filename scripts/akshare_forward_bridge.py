"""Explicit provider addendum and current-day signals for downloaded AKShare data."""
from datetime import datetime,timezone,timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import pandas as pd
from certalpha.daily_sim_campaign import verified,save_new,sha,capture_now

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'certalpha_runs/akshare_market_bridge'
OLD=ROOT/'certalpha_runs/csmar_dividend_refresh_20261030/fractional_simulation_v1'

def make_signal_panel(market):
    panel=market.copy()
    for field in ('open','high','low','close'):
        for code in market[field].columns:
            panel[field,code]=market[field,code]*market['adjustment_factor',code]
    # Only the observed snapshot date is asserted as membership. Warm-up rows
    # are per-security histories, never a reconstructed historical index pool.
    for code in market['close'].columns:
        panel['universe_member',code]=pd.Series(pd.NA,index=panel.index,dtype='boolean')
        panel.loc[panel.index[-1],('universe_member',code)]=True
    return panel

def main():
    pointer=json.loads((BASE/'latest.json').read_text(encoding='utf8'));run=Path(pointer['run'])
    if sha(run/'report.json')!=pointer['report_sha256']:raise ValueError('download report changed')
    report=verified(run/'report.json');old=verified(OLD/'forward/contract.json')
    forward=BASE/'forward';now=datetime.now(timezone.utc);local=now.astimezone(ZoneInfo('Asia/Shanghai'))
    if not (forward/'contract.json').exists():
        body={k:v for k,v in old.items() if k!='sha256'}
        body.update(registered_at_utc=now.isoformat(),first_signal_date=max(old['first_signal_date'],str(local.date()+timedelta(days=1))),
            parent_contract_sha256=sha(OLD/'forward/contract.json'),source='AKShare/Sina',
            source_addendum={'authorized_by':'user explicit request to automatically backfill with AKShare',
                'source_units':'raw OHLC CNY, volume shares, amount CNY; adjusted signal prices raw multiplied by observed hfq factor',
                'market_snapshot':'per-run CSI official 300 constituent file; historical warm-up membership not asserted',
                'historical_backfill_counts_as_forward':False,'first_download_report_sha256':sha(run/'report.json'),
                'collection_code_sha256':sha(__file__),'download_code_sha256':sha(ROOT/'scripts/akshare_market_backfill.py')},
            status='REGISTERED_WAITING_FOR_CURRENT_DAY_AKSHARE_INPUTS',formal_delta_u=None,
            full_execution_data_ready=False,old_campaigns_replaced=False)
        save_new(forward/'contract.json',body)
    contract=verified(forward/'contract.json')
    if contract['source_addendum']['collection_code_sha256']!=sha(__file__) or contract['source_addendum']['download_code_sha256']!=sha(ROOT/'scripts/akshare_market_backfill.py'):
        raise ValueError('source collection code changed; new addendum required')
    current={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'certalpha').rglob('*.py'))}
    if current!=contract['code_files_sha256']:raise ValueError('frozen research code changed')
    cal=verified(OLD/'forward/collection/calendar_2026.json');today=str(local.date())
    status='ARCHIVED_BACKFILL_ONLY';signal=None
    good=(report['successful_stocks']==300 and not report['failed_stocks'] and report['end']==today
        and today in cal['sessions'] and today>=contract['first_signal_date'] and local.strftime('%H:%M')>='15:30')
    if good:
        market=pd.read_parquet(run/'market_panel.parquet')
        member=verified(run/'membership/receipt.json')
        if any(d>today for d in member['source_effective_dates']):raise ValueError('future membership snapshot')
        # 60 returns require 61 prices, plus a buffer for suspended observations.
        valid=market['close'].notna().rolling(61,min_periods=61).sum().iloc[-1].eq(61)
        if valid.mean()<.8:raise ValueError('insufficient 61-session warm-up coverage')
        panel=make_signal_panel(market);dest=run/'signal_panel.parquet';panel.to_parquet(dest)
        if not (forward/'signals'/(today+'.json')).exists():
            signal=capture_now(forward,dest,contract_path=forward/'contract.json');status=signal['signal_status']
        else:status='FIRST_SIGNAL_RETAINED_REVISION_ARCHIVED'
    out={'schema':'certalpha.akshare-forward-observation/v1','observed_at_utc':now.isoformat(),
        'contract_sha256':contract['sha256'],'download_report_sha256':sha(run/'report.json'),'status':status,
        'source_market_date':report['end'],'captured_forward_signals':len(list((forward/'signals').glob('*.json'))),
        'capture_result':signal,'formal_delta_u':None,'missing_execution_fields':report['missing_execution_fields'],
        'backfill_not_counted_as_contemporaneous_signal':True}
    save_new(run/'forward_observation.json',out)
    print(json.dumps(out,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
