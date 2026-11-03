"""Freeze a narrow source/model version and register it only after actual comparisons."""
import hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd
from certalpha.external_market import decode_capture,parse_wire
from certalpha.online_shadow import ShadowService,fit_stock,frame_hash,digest,now
from certalpha.three_source_gate import evaluate,validate_job
from certalpha import online_shadow_web as web
BASE=ROOT/'certalpha_runs/three_source_inference_v1'
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main(base=None, market_path=None, frozen_model=None, publish=True):
    global BASE
    if base is not None:BASE=Path(base).resolve()
    plan=json.loads((BASE/'plan.json').read_text());stocks=[s[:6] for s in plan['securities']];sessions=plan['dates']
    pointer=json.loads((ROOT/'certalpha_runs/akshare_market_bridge/latest.json').read_text());market=Path(market_path or pointer['run'])
    if market_path:
        from certalpha.daily_sim_campaign import verified
        verified(market/'report.json')
    elif sha(market/'report.json')!=pointer['report_sha256']:raise ValueError('market report binding failed')
    spec=json.loads((BASE/'capture/capture_spec.json').read_text(encoding='utf-8'))
    files=[BASE/'plan.json',BASE/'capture/capture_spec.json',market/'report.json',market/'bars.parquet']
    rows=[]
    bars=pd.read_parquet(market/'bars.parquet');bars=bars[bars.instrument.isin(stocks)]
    for row in bars.to_dict('records'):
        rows.append({'source':'SINA','instrument':row['instrument'],'date':str(row['date'].date()),
                     **{f:float(row[f]) for f in ('open','high','low','close','volume','amount')}})
    for cap in spec['captures']:
        files.append(Path(cap['path']))
        decoded,_=decode_capture(Path(cap['path']),cap)
        for path in cap.get('wire_paths',[]):
            files.append(Path(path));wire=parse_wire(Path(path),cap['source'])
            expected={(r['date'],r['security_id']):r for r in decoded}
            for row in wire:
                match=expected[(row['date'],row['security_id'])]
                for field in ('open','high','low','close','volume','amount'):
                    if row[field]!=match[field]:raise ValueError('wire/SDK parser mismatch')
        for row in decoded:rows.append({'source':'TENCENT' if cap['source']=='EASY_TENCENT' else 'BAOSTOCK',
            'instrument':row['security_id'][:6],**{k:v for k,v in row.items() if k!='security_id'}})
    report=evaluate(rows,stocks,sessions);write(BASE/'cross_source_report.json',report)
    print(json.dumps({'status':report['status'],'compared':report['compared_price_cells'],'failures':report['failures'][:12]}),flush=True)
    if report['status']!='PASS':return 2
    write(BASE/'observations.json',{'rows':rows})
    panel=bars.pivot(index='date',columns='instrument',values='close').reindex(index=pd.to_datetime(sessions),columns=stocks)
    panel.to_parquet(BASE/'close.parquet')
    model=json.loads(Path(frozen_model).read_text(encoding='utf-8')) if frozen_model else fit_stock(panel,sessions[-2])
    if frozen_model:
        from certalpha.online_shadow import stock_predict
        stock_predict(model,panel)  # Reject revisions to the frozen training history.
    write(BASE/'model.json',model)
    service=ShadowService(BASE/'account.sqlite3')
    service.freeze('raw_close_v1',{'scope':'SHADOW_ONLY','daily_market_assumption':'AKSHARE_DAILY_AVAILABLE',
        'outcome_horizon_sessions':20,'calendar_status':'DEMO_UNVERIFIED','minimum_training_candidates':100,
        'outcome_thresholds':{'rankic_min':.01,'worst_block_ic_min':0.,'turnover_max':1.}})
    service.register_model('raw_ridge_v1',model)
    calendar=ROOT/'certalpha_runs/csmar_dividend_refresh_20261030/fractional_simulation_v1/forward/collection/calendar_2026.json'
    job={'runtime_controller':'three_source_inference_v1','source_admission_id':'three_source_v1','db':str(BASE/'account.sqlite3'),
        'contract_id':'raw_close_v1','model_id':'raw_ridge_v1','close_parquet':str(BASE/'close.parquet'),
        'observations':str(BASE/'observations.json'),'available_at':now(),'expected_session':sessions[-1],
        'evidence_directory':str(BASE/'receipts')}
    files += [BASE/'observations.json',BASE/'close.parquet',calendar]
    # Pin source HTTP bodies, SDK returns, and provider receipt files as well as normalized rows.
    for code in stocks:files.extend(p for p in (market/'stocks'/code).iterdir() if p.is_file())
    contract={'stocks':stocks,'sessions':sessions,'collected_at':spec['plan']['query_asof'],'max_age_seconds':72*3600,
        'calendar_path':str(calendar),'job_sha256':digest(job),'file_sha256':{str(p):sha(p) for p in files},
        'gate_code_sha256':sha(ROOT/'certalpha/three_source_gate.py'),'inference_fields':['raw_close'],
        'historical_vintage_authenticated':False,'trading_authorized':False,'independent_effectiveness_established':False,
        'source_tools':['AKShare','easyquotation','Baostock native (same Baostock upstream as data-source-api)']}
    with service.db() as db:service._put(db,'source_admission','three_source_v1',contract)
    write(BASE/'source_admission.json',contract);write(BASE/'job.json',job)
    validate_job(job,service)
    config=json.loads(web.CONFIG.read_text(encoding='utf-8'));write(BASE/'previous_web_config.json',config)
    ident='three_source_raw_inference'
    row={'id':ident,'name':'三源核验 · 原始收盘价推理','mode':'VALIDATED_RAW_CLOSE_INFERENCE',
         'db':str((BASE/'account.sqlite3').relative_to(ROOT)),'job':str((BASE/'job.json').relative_to(ROOT)),
         'receipt_dir':str((BASE/'receipts').relative_to(ROOT))}
    config['accounts']=[r for r in config['accounts'] if r['id']!=ident]+[row]
    if not publish:
        import subprocess
        worker=subprocess.run([sys.executable,str(ROOT/'scripts/online_shadow_daily.py'),'--job',str(BASE/'job.json')],
                              cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=120)
        write(BASE/'prepublication_worker.json',{'returncode':worker.returncode,'stdout':worker.stdout,'stderr':worker.stderr})
        if worker.returncode:raise ValueError('prepublication worker failed')
        outcome=json.loads(worker.stdout.strip().splitlines()[-1])
        if outcome.get('status')!='PREDICTED':raise ValueError('prepublication prediction missing')
        write(BASE/'deployment_receipt.json',{'status':'VALIDATED_PENDING_PUBLICATION','account':row,'worker':outcome,
                                            'trading_authorized':False,'model_retrained':frozen_model is None})
        return 0
    web._write(web.CONFIG,config)
    try:
        task=web.enqueue(ident);deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            state=web.detail(ident)
            if not state['running']:break
            time.sleep(.2)
        run=next(r for r in state['runs'] if r['run_id']==task['run_id'])
        if run['status']!='PREDICTED':raise ValueError(str(run))
        write(BASE/'deployment_receipt.json',{'status':'REGISTERED_INFERENCE_PATH_VERIFIED','run':run,'account':row,
            'stocks':stocks,'latest_market_session':sessions[-1],'source_comparison':'PASS',
            'inference_scope':'raw-close Ridge scores only; data collected at actual retrieval time',
            'trading_authorized':False,'full_D2_model_admitted':False,'independent_evaluation':False})
        print('REGISTERED_INFERENCE_PATH_VERIFIED',flush=True)
    except BaseException:
        web._write(web.CONFIG,json.loads((BASE/'previous_web_config.json').read_text(encoding='utf-8')));raise
    return 0
if __name__=='__main__':raise SystemExit(main())
