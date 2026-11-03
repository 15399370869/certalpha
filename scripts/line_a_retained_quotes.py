"""Retain quotes for exited securities with old signals, inventory or orders.

Reads identifiers and quantities only from account journals, never performance.
The persistent watchlist is monotone; no code is removed merely on pool exit.
"""
import argparse,importlib.util,json,re,threading,inspect
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
import requests
from certalpha.daily_sim_campaign import save_new,verified,sha

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'certalpha_runs/akshare_market_bridge'
FORWARD=BASE/'forward'
OUT=BASE/'retained_quotes'

def watchlist(signals,journals,previous):
    reasons={}
    def add(code,why):
        code=str(code).split('.')[0].zfill(6)
        if not re.fullmatch(r'\d{6}',code):raise ValueError('invalid retained security identity')
        reasons.setdefault(code,set()).add(why)
    for code in previous:add(code,'previous_retained_watchlist')
    for signal in signals:
        for observations in signal['scores'].values():
            for code in observations:add(code,'frozen_signal')
    for journal in journals:
        positions=journal.get('positions',[])
        if isinstance(positions,dict):
            for code,qty in positions.items():
                if qty>0:add(code,'inventory')
            positions=[]
        for position in positions:
            if position.get('quantity',position.get('qty',0))>0:add(position['instrument'],'inventory')
        for day in journal.get('days',[]):
            for code,qty in day.get('positions_end',{}).items():
                if qty>0:add(code,'inventory')
        # Conservative superset: all unclosed order histories are retained.
        # There is no cost to keeping an old code after a later cancellation.
        for order in journal.get('orders',[]):
            if order.get('status') not in ('FILLED','CANCELLED','REJECTED','EXPIRED'):
                add(order['instrument'],'pending_or_unresolved_order')
        for order in journal.get('pending_orders',[]):add(order['instrument'],'pending_order')
    return {code:sorted(why) for code,why in sorted(reasons.items())}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=2);a=parser.parse_args()
    if not 1<=a.workers<=2:raise ValueError('workers must be 1 or 2')
    pointer=json.loads((BASE/'latest.json').read_text(encoding='utf8'));market=Path(pointer['run'])
    if sha(market/'report.json')!=pointer['report_sha256']:raise ValueError('membership report pointer changed')
    report=verified(market/'report.json');member=verified(market/'membership/receipt.json')
    if sha(market/'membership/snapshot.parquet')!=member['snapshot_sha256']:raise ValueError('membership snapshot changed')
    contract=verified(FORWARD/'contract.json');signals=[];bindings={}
    for path in sorted((FORWARD/'signals').glob('*.json')):
        item=verified(path)
        if item['contract_sha256']!=contract['sha256']:raise ValueError('mixed signal contracts')
        signals.append(item);bindings[str(path.resolve())]=sha(path)
    journal_paths=sorted({*FORWARD.rglob('*journal*.json'),*FORWARD.rglob('pending_orders.json')})
    journals=[]
    for path in journal_paths:
        item=verified(path);journals.append(item);bindings[str(path.resolve())]=sha(path)
    previous=[]
    if (OUT/'latest.json').exists():
        p=json.loads((OUT/'latest.json').read_text(encoding='utf8'));last=Path(p['run'])
        if sha(last/'report.json')!=p['report_sha256']:raise ValueError('retained pointer changed')
        previous=verified(last/'report.json')['watchlist_codes']
    required=watchlist(signals,journals,previous);current=set(member['codes']);exited=sorted(set(required)-current)
    now=datetime.now(timezone.utc);out=OUT/'runs'/now.strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True)
    save_new(out/'plan.json',{'schema':'certalpha.retained-quotes-plan/v1','registered_at_utc':now.isoformat(),
        'research_contract_sha256':contract['sha256'],'membership_report_sha256':sha(market/'report.json'),
        'watchlist_reasons':required,'current_codes':sorted(current),'retained_request_codes':exited,
        'signal_files_observed':len(signals),'real_forward_journal_files_observed':len(journal_paths),
        'no_real_forward_ledger_available':not journal_paths,'source_files_sha256':bindings,
        'code_sha256':sha(__file__),'parent_decoder_code_sha256':sha(ROOT/'scripts/akshare_market_backfill.py'),
        'new_signal_universe_expanded':False,'performance_fields_used':False})
    spec=importlib.util.spec_from_file_location('retained_akshare_helpers',ROOT/'scripts/akshare_market_backfill.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    frames=[];failures={};stale=[]
    if exited:
        decoder=helper.MOD.py_mini_racer.MiniRacer();decoder.eval(helper.MOD.hk_js_decode);lock=threading.Lock()
        def fetch(code):
            folder=out/'stocks'/code;folder.mkdir(parents=True);symbol=('sh' if code.startswith('6') else 'sz')+code
            counter=0
            def get(url):
                nonlocal counter
                response=requests.get(url,timeout=(5,20));counter+=1
                body=folder/f'http_{counter:03d}.body';body.write_bytes(response.content)
                save_new(folder/f'http_{counter:03d}.json',{'url':response.url,'status_code':response.status_code,
                    'received_at_utc':datetime.now(timezone.utc).isoformat(),'response_sha256':sha(body)})
                response.raise_for_status();return response
            try:
                response=get(helper.MOD.zh_sina_a_stock_hist_url.format(symbol))
                with lock:raw=decoder.call('d',response.text.split('=')[1].split(';')[0].replace('"',''))
                (folder/'decoded.json').write_text(json.dumps(raw,ensure_ascii=False),encoding='utf8')
                frame=helper.normalize(raw,report['start'],report['end'])
                response=get(helper.MOD.zh_sina_a_stock_hfq_url.format(symbol))
                factors=json.loads(response.text[response.text.index('{'):response.text.rindex('}')+1])['data']
                frame=helper.attach_factor(frame,factors);frame['instrument']=code
                frame.to_parquet(folder/'bars.parquet',index=False)
                status='CURRENT' if str(frame.date.max().date())==report['end'] else 'STALE_OR_TERMINAL_DEPENDENCY_UNVERIFIED'
                save_new(folder/'receipt.json',{'instrument':code,'observed_at_utc':datetime.now(timezone.utc).isoformat(),
                    'bars_sha256':sha(folder/'bars.parquet'),'status':status,'price_filled':False,
                    'latest_date':str(frame.date.max().date()),'units':{'price':'CNY/share raw','volume':'shares','amount':'CNY'}})
                return code,frame,None,status
            except Exception as exc:
                save_new(folder/'failure.json',{'instrument':code,'observed_at_utc':datetime.now(timezone.utc).isoformat(),
                    'error':str(exc),'status':'PENDING_EXTERNAL_QUOTE_OR_TERMINAL_SETTLEMENT','zero_recovery_assumed':False})
                return code,None,str(exc),'PENDING'
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for future in as_completed([pool.submit(fetch,code) for code in exited]):
                code,frame,error,status=future.result()
                if frame is not None:frames.append(frame)
                if error:failures[code]=error
                if status!='CURRENT':stale.append(code)
    fields=['date','open','high','low','close','volume','amount','adjustment_factor','instrument']
    bars=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=fields)
    bars.to_parquet(out/'bars.parquet',index=False)
    final=save_new(out/'report.json',{'schema':'certalpha.retained-quotes/v1','observed_at_utc':datetime.now(timezone.utc).isoformat(),
        'membership_report_sha256':sha(market/'report.json'),'research_contract_sha256':contract['sha256'],
        'watchlist_codes':sorted(required),'retained_request_codes':exited,'retained_reasons':required,
        'retained_requested':len(exited),'retained_successful':len(frames),'retained_rows':len(bars),
        'bars_sha256':sha(out/'bars.parquet'),'failed_codes':failures,'pending_or_stale_codes':stale,
        'real_forward_journal_files_observed':len(journal_paths),'no_real_forward_ledger_available':not journal_paths,
        'quote_absence_not_zero_price':True,'delisting_or_missing_quotes_require_verified_terminal_settlement':True,
        'old_samples_or_watchlist_deleted':False,'new_signal_universe_expanded':False,'performance_fields_used':False})
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'latest.json').write_text(json.dumps({'run':str(out.resolve()),'report_sha256':sha(out/'report.json')},indent=2),encoding='utf8')
    print(json.dumps({k:final[k] for k in ('retained_requested','retained_successful','retained_rows','no_real_forward_ledger_available','pending_or_stale_codes')},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
