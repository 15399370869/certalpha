"""Scheduled collection -> source gate -> frozen-model inference -> atomic publication."""
import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

import argparse,json,msvcrt,os,subprocess,sys,uuid
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.online_shadow import digest
BASE=ROOT/'certalpha_runs/three_source_daily'
SEED=ROOT/'certalpha_runs/three_source_inference_v1'
CAL=ROOT/'certalpha_runs/csmar_dividend_refresh_20261030/fractional_simulation_v1/forward/collection/calendar_2026.json'
DEPS=Path(_ca_path('CERTALPHA_USER_ROOT', '/Documents/Codex/2026-10-09/d3-freeze/upstream_probe_20261030/deps'))
def save(path,body):
    temp=path.with_suffix('.'+uuid.uuid4().hex+'.tmp');temp.write_text(json.dumps(body,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(temp,path)
def tick(refresh=False):
    BASE.mkdir(exist_ok=True,parents=True)
    with (BASE/'update.lock').open('a+b') as lock:
        if os.fstat(lock.fileno()).st_size==0:lock.write(b'1');lock.flush()
        lock.seek(0)
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:return {'status':'BUSY'}
        from certalpha.local_publication import recover,publish,read
        recover(BASE/'publication.json')
        now=datetime.now(timezone.utc);local=now.astimezone(__import__('zoneinfo').ZoneInfo('Asia/Shanghai'))
        seed=json.loads((SEED/'source_admission.json').read_text(encoding='utf-8'))
        import hashlib
        if hashlib.sha256(CAL.read_bytes()).hexdigest()!=seed['file_sha256'][str(CAL)]:raise ValueError('CALENDAR_CHANGED')
        dates=json.loads(CAL.read_text())['sessions']
        if str(local.date())>dates[-1]:raise ValueError('CALENDAR_EXPIRED')
        completed=[d for d in dates if d<str(local.date()) or (d==str(local.date()) and local.strftime('%H:%M')>='18:00')]
        day=max(completed)
        pointer=BASE/'latest.json'
        if pointer.exists() and not refresh:
            prior=json.loads(pointer.read_text(encoding='utf-8'))
            if prior['session']==day:
                from certalpha.online_shadow import ShadowService
                from certalpha.three_source_gate import validate_job
                job=json.loads((Path(prior['run'])/'job.json').read_text(encoding='utf-8'))
                service=ShadowService(job['db']);service.verify();validate_job(job,service)
                return {'status':'ALREADY_COMPLETED','session':day,'run':prior['run']}
        out=BASE/'runs'/now.strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True)
        receipt={'started_at':now.isoformat(),'session':day,'run':str(out),'status':'RUNNING','trading_authorized':False}
        save(out/'update_receipt.json',receipt)
        def run(name,args):
            p=subprocess.run([sys.executable,*args],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=900,
                             env={**os.environ,'PYTHONIOENCODING':'utf-8','PYTHONPATH':str(ROOT)})
            save(out/(name+'.json'),{'args':args,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr})
            if p.returncode:raise RuntimeError(name+' failed; see receipt')
        try:
            run('akshare',['scripts/collect_frozen_akshare.py','--start',seed['sessions'][0],'--end',day,'--workers','3'])
            market=json.loads((ROOT/'certalpha_runs/frozen_pool_market/latest.json').read_text())['run']
            plan=json.loads((SEED/'plan.json').read_text());plan['query_asof']=datetime.now(timezone.utc).isoformat()
            plan['dates']=[d for d in dates if seed['sessions'][0]<=d<=day]
            for source,spec in plan['sources'].items():spec['expected_dates']=[day] if spec['frequency']=='snapshot' else plan['dates']
            save(out/'plan.json',plan)
            run('other_sources',['scripts/collect_external_market.py','--plan',str(out/'plan.json'),'--out',str(out/'capture'),'--deps',str(DEPS)])
            from scripts.admit_three_source_inference import main
            if main(out,market,SEED/'model.json',publish=False)!=0:raise ValueError('SOURCE_GATE_BLOCKED')
            receipt.update(status='COMPLETED',ended_at=datetime.now(timezone.utc).isoformat(),model_retrained=False,
                           model_sha256=hashlib.sha256((SEED/'model.json').read_bytes()).hexdigest(),new_market_session=day>seed['sessions'][-1])
            from certalpha import online_shadow_web as web
            deployment=read(out/'deployment_receipt.json');row=deployment['account'];before=read(web.CONFIG)
            config={**before,'accounts':[r for r in before['accounts'] if r['id']!=row['id']]+[row]}
            transaction=publish(BASE/'publication.json',[(web.CONFIG,config),(pointer,receipt)],expected_before={web.CONFIG:before})
            save(out/'publication.json',transaction)
            deployment['status']='REGISTERED_INFERENCE_PATH_VERIFIED';save(out/'deployment_receipt.json',deployment)
            save(out/'update_receipt.json',receipt)
            return receipt
        except Exception as exc:
            committed=read(pointer)
            status='COMMITTED_WITH_RECEIPT_ERROR' if committed and committed.get('run')==str(out) else 'FAILED'
            receipt.update(status=status, ended_at=datetime.now(timezone.utc).isoformat(),
                           error=type(exc).__name__+': '+str(exc));save(out/'update_receipt.json',receipt)
            with (BASE/'alerts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(receipt,ensure_ascii=False)+'\n')
            raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--refresh-current',action='store_true');a=p.parse_args()
    try:
        result=tick(a.refresh_current)
        save(BASE/'last_attempt.json',{'at':datetime.now(timezone.utc).isoformat(),**result})
        print(json.dumps(result,ensure_ascii=True))
    except Exception as exc:
        BASE.mkdir(parents=True,exist_ok=True)
        save(BASE/'last_failure.json',{'at':datetime.now(timezone.utc).isoformat(),'error':str(exc),'status':'FAILED'})
        raise
