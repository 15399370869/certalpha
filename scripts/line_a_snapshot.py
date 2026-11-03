"""Line A: verify archived acquisition evidence without reading forward outcomes."""
from pathlib import Path
from datetime import datetime,timezone
import json
import pandas as pd
from certalpha.daily_sim_campaign import verified,save_new,sha

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'certalpha_runs/parallel_abcd_20261030/A'

def main():
    now=datetime.now(timezone.utc);tag=now.strftime('%Y%m%dT%H%M%S%fZ')
    base=ROOT/'certalpha_runs/akshare_market_bridge'
    pointer=json.loads((base/'latest.json').read_text(encoding='utf8'));run=Path(pointer['run'])
    if sha(run/'report.json')!=pointer['report_sha256']:raise ValueError('latest pointer mismatch')
    report=verified(run/'report.json');plan=verified(run/'plan.json');overlap=verified(run/'overlap_audit.json')
    contract=verified(base/'forward/contract.json')
    if {str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'certalpha').rglob('*.py'))}!=contract['code_files_sha256']:
        raise ValueError('frozen research code drift')
    if sha(run/'bars.parquet')!=report['bars_sha256'] or sha(run/'market_panel.parquet')!=report['market_panel_sha256']:
        raise ValueError('aggregate source changed')
    verified_stocks=0;verified_http=0;issues=[]
    for code in plan['codes']:
        folder=run/'stocks'/code
        if not (folder/'receipt.json').exists():issues.append({'instrument':code,'reason':'missing receipt'});continue
        receipt=verified(folder/'receipt.json')
        if sha(folder/'bars.parquet')!=receipt['sha256_bars']:raise ValueError('stock frame changed '+code)
        verified_stocks+=1
        for meta in folder.glob('http_*.json'):
            r=verified(meta)
            if sha(meta.with_suffix('.body'))!=r['response_sha256']:raise ValueError('HTTP body changed '+str(meta))
            verified_http+=1
    bars=pd.read_parquet(run/'bars.parquet')
    if bars.duplicated(['instrument','date']).any():raise ValueError('duplicate security/date')
    market=pd.read_parquet(run/'market_panel.parquet')
    valid61=int(market['close'].notna().rolling(61,min_periods=61).sum().iloc[-1].eq(61).sum())
    forward=base/'forward'
    result={'schema':'certalpha.line-A-input-evidence/v1','checked_at_utc':now.isoformat(),
        'source_run':str(run.resolve()),'source_report_sha256':sha(run/'report.json'),
        'contract_sha256':sha(forward/'contract.json'),'frozen_research_code_unchanged':True,
        'stock_frame_receipts_verified':verified_stocks,'raw_http_bodies_verified':verified_http,
        'source_latest_market_date':report['end'],'source_rows':len(bars),'complete_61_session_price_histories':valid61,
        'overlap_matched_rows':overlap['matched_rows'],'overlap_checks':overlap['checks'],
        'issues':issues,'signal_count':len(list((forward/'signals').glob('*.json'))),
        'label_receipt_count':len(list((forward/'label_receipts').glob('*.json'))),
        'historical_arrival_inferred':False,'interim_forward_returns_accessed':False,'formal_delta_u':None,
        'status':'INPUT_EVIDENCE_VERIFIED' if not issues else 'INPUT_EVIDENCE_INSUFFICIENT'}
    save_new(OUT/'runs'/(tag+'.json'),result)
    if not (OUT/'report.json').exists():save_new(OUT/'report.json',result)
    print(json.dumps({k:result[k] for k in ('status','stock_frame_receipts_verified','raw_http_bodies_verified','source_latest_market_date','signal_count')},indent=2))

if __name__=='__main__':main()
