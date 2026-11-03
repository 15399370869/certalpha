"""Local workspace adapter. Server allowlist only; browser cannot supply file paths."""
from __future__ import annotations
import json, re, subprocess, sys, threading, uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .online_shadow import ShadowService, now, code_hash

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'profiles/pku_certalpha/online_shadow_web_v1.json'
POOL=ThreadPoolExecutor(max_workers=1,thread_name_prefix='shadow-ui')
LOCK=threading.Lock()
ACTIVE={}

def settings(path=CONFIG):
    doc=json.loads(Path(path).read_text(encoding='utf-8'))
    return doc['accounts']

def local_path(value):
    p=(ROOT/value).resolve()
    if not p.is_relative_to((ROOT/'certalpha_runs').resolve()):raise ValueError('shadow paths must be in certalpha_runs')
    return p

def account(ident,config=CONFIG):
    if not re.fullmatch(r'[a-z0-9_-]{1,64}',ident):raise ValueError('invalid account ID')
    rows=[r for r in settings(config) if r['id']==ident]
    if len(rows)!=1:raise ValueError('unknown shadow account')
    return rows[0]

def service(row):
    path=local_path(row['db'])
    if not path.is_file():raise ValueError('registered database missing; initialize with CLI')
    return ShadowService(path)

def overview(config=CONFIG):
    items=[]
    for row in settings(config):
        try:
            s=service(row);status=s.status()
            models=s.all('model')
            items.append({'id':row['id'],'name':row['name'],'mode':row['mode'],'job_configured':bool(row.get('job')),
                'status':status,'runtime':candidate_health(row['id'],config),'models':[{'id':key,'kind':m['kind'],'created_at':m['created_at'],'training_rows':m.get('training_rows',len(m.get('training_ids',[]))),
                    'training_cutoff':m.get('training_cutoff'),'effectiveness':m['effectiveness'],'code_matches':m['code_sha256']==code_hash()} for key,m in models]})
        except Exception as exc:items.append({'id':row['id'],'name':row['name'],'mode':row['mode'],'error':str(exc)})
    learning=None
    binding=json.loads(Path(config).read_text(encoding='utf-8')).get('factor_learning')
    if binding:
        try:
            from .public_factor_catalog import file_sha
            p=local_path(binding['report'])
            if file_sha(p)!=binding['sha256']:raise ValueError('factor learning report binding changed')
            report=json.loads(p.read_text(encoding='utf-8'))
            learning={k:report[k] for k in ('status','public_features','mined_features','summary','failed_jobs','independent_evaluation','production_use_allowed','tradable_sharpe_proven')}
        except Exception as exc:learning={'error':str(exc)}
    from .d2_research_web import overview as numerical_overview
    return {'accounts':items,'production_use_allowed':False,'factor_learning':learning,
            'numerical_learning':numerical_overview(ROOT)}

def detail(ident,config=CONFIG):
    row=account(ident,config);s=service(row);s.verify()
    predictions=sorted((b for _,b in s.all('prediction')),key=lambda x:x['day'],reverse=True)
    outcomes=dict(s.all('outcome'))
    candidates=[{'id':p['candidate_id'],'expression':p['expression'],'recorded_at':p['recorded_at'],
        'status':outcomes[k]['status'] if k in outcomes else 'WAITING_MATURE_LABELS','label':outcomes.get(k,{}).get('label')} for k,p in s.all('proposal')]
    receipts=local_path(row['receipt_dir']);runs=[]
    if receipts.exists():
        for path in sorted(receipts.glob('web_*.json'),key=lambda p:p.stat().st_mtime,reverse=True)[:20]:
            runs.append(json.loads(path.read_text(encoding='utf-8')))
    with LOCK:running=ACTIVE.get(ident)
    for receipt in runs:
        if receipt.get('status')=='RUNNING' and receipt.get('run_id')!=running:
            receipt.update(status='INTERRUPTED',message='服务中断，未确认任务结束；请核对账本后重试')
    return {'id':ident,'mode':row['mode'],'health':s.status(),'runtime':candidate_health(ident,config),'candidates':candidates[-100:],
        'predictions':[{'day':p['day'],'mode':p['mode'],'model_id':p['model_id'],'count':len(p['scores']),
          'top_scores':sorted(p['scores'].items(),key=lambda x:x[1],reverse=True)[:10]} for p in predictions[:30]],
        'runs':runs,'running':running,'job_configured':bool(row.get('job')),'production_use_allowed':False}


def candidate_health(ident, config=CONFIG):
    row=account(ident,config)
    if not row.get('runtime_controller'): return None
    from .production_candidate import CandidateRuntime
    return CandidateRuntime(local_path(row['db'])).health()

def _write(path,body):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(body,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)

def enqueue(ident,config=CONFIG):
    row=account(ident,config);s=service(row);s.verify()
    if not row.get('job'):raise ValueError('每日输入尚未配置；请登记 server-side job')
    job_path=local_path(row['job']);job=json.loads(job_path.read_text(encoding='utf-8'))
    if Path(job['db']).resolve()!=local_path(row['db']):raise ValueError('job/database mismatch')
    local_path(job['close_parquet']);local_path(job['evidence_directory'])
    out=local_path(row['receipt_dir']);out.mkdir(parents=True,exist_ok=True)
    with LOCK:
        if ident in ACTIVE:return {'run_id':ACTIVE[ident],'status':'RUNNING','already_running':True}
        if ACTIVE:raise ValueError('另一个影子任务正在运行，请稍后重试')
        run='web_'+uuid.uuid4().hex
        frozen_job=out/(run+'_job.json');_write(frozen_job,job)
        # Job snapshot is not a run receipt and has a separate prefix.
        snapshot=out/('input_'+run+'.json');frozen_job.replace(snapshot)
        receipt=out/(run+'.json');body={'run_id':run,'account_id':ident,'status':'RUNNING','started_at':now(),'mode':row['mode']};_write(receipt,body)
        ACTIVE[ident]=run
    def execute():
        try:
            r=subprocess.run([sys.executable,str(ROOT/'scripts/online_shadow_daily.py'),'--job',str(snapshot)],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=180)
            _write(out/('log_'+run+'.json'),{'stdout':r.stdout,'stderr':r.stderr,'returncode':r.returncode})
            summary=json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
            expected_status={0:'PREDICTED',2:'WAITING_DATA'}.get(r.returncode,'FAILED')
            if summary.get('status')=='BUSY': expected_status='BUSY'
            body.update(status=expected_status if summary.get('status')==expected_status else 'FAILED',returncode=r.returncode,
                        message='已完成检查' if r.returncode==0 else ('等待新增数据' if r.returncode==2 else '任务失败，请查看运行记录'),worker_receipt=summary.get('receipt'))
            if summary.get('receipt'):
                worker=json.loads(local_path(summary['receipt']).read_text(encoding='utf-8'))
                if worker.get('error'):body['message']=worker['error']
        except Exception as exc:body.update(status='FAILED',message=str(exc))
        finally:
            try:
                body['ended_at']=now();_write(receipt,body)
            finally:
                with LOCK:ACTIVE.pop(ident,None)
    try:POOL.submit(execute)
    except Exception:
        with LOCK:ACTIVE.pop(ident,None)
        body.update(status='FAILED',message='worker could not start',ended_at=now());_write(receipt,body)
        raise
    return {'run_id':run,'status':'RUNNING','already_running':False}
