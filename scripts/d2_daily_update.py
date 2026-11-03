"""Daily real-source capture, full D2 input rebuild and fail-closed admission.

No training, holdout reads, model replacement or unadmitted prediction publish.
Runs on Windows via a console-free scheduled pythonw process.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, msvcrt, os, subprocess, sys, uuid
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from certalpha.public_factor_catalog import file_sha
from certalpha.d2_daily_gate import assess
from certalpha.production_anomalies import policy_hash
BASE=ROOT/'certalpha_runs/d2_daily'
CONFIG=ROOT/'profiles/pku_certalpha/d2_daily_v1.json'

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temp,path)

def tick(evaluate_run=None):
    config=read(CONFIG)
    for path, expected in config['frozen_files'].items():
        if file_sha(ROOT/path)!=expected: raise ValueError('D2 frozen input/model changed: '+path)
    calendar=read(ROOT/config['calendar'])['sessions']
    current=datetime.now(timezone.utc).astimezone(__import__('zoneinfo').ZoneInfo('Asia/Shanghai'))
    dates=[d for d in calendar if d<str(current.date()) or (d==str(current.date()) and current.hour>=18)]
    if not dates or str(current.date())>calendar[-1]: raise ValueError('calendar expired')
    day=dates[-1]
    BASE.mkdir(parents=True,exist_ok=True)
    with (BASE/'update.lock').open('a+b') as lock:
        if os.fstat(lock.fileno()).st_size==0:lock.write(b'1');lock.flush()
        lock.seek(0)
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:return {'status':'BUSY'}
        if not evaluate_run and (BASE/'latest.json').exists():
            prior=read(BASE/'latest.json')
            if prior['session']==day:
                receipt=Path(prior['run'])/'daily_receipt.json'
                if file_sha(receipt)!=prior['receipt_sha256']:raise ValueError('daily receipt changed')
                frozen=read(receipt)
                for rel, sha in frozen['files_sha256'].items():
                    if file_sha(receipt.parent/rel)!=sha:raise ValueError('daily source changed: '+rel)
                if (frozen.get('production_anomalies',{}).get('policy_sha256')==policy_hash()
                        and frozen.get('gate_sha256')==file_sha(ROOT/'certalpha/d2_daily_gate.py')):
                    return {'status':'ALREADY_COMPLETED','session':day,'admission':prior['admission']}
                # Re-evaluate already captured bytes under the new policy, never
                # reuse an old PASS or repeat the network collection silently.
                evaluate_run=receipt.parent
        run=Path(evaluate_run).resolve() if evaluate_run else BASE/'runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        if not run.is_relative_to(ROOT/'certalpha_runs'):raise ValueError('run outside project evidence directory')
        if not evaluate_run:
            run.mkdir(parents=True,exist_ok=False)
            # pythonw has no console, and child output always goes to durable logs.
            python=str(ROOT/'.venv/Scripts/python.exe')
            def step(name,args):
                result=subprocess.run([python,'-u',*args],cwd=ROOT,capture_output=True,text=True,
                    encoding='utf-8',errors='replace',timeout=1800,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
                    env={**os.environ,'PYTHONIOENCODING':'utf-8'})
                save(run/(name+'.json'),dict(args=args,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
                if result.returncode:raise RuntimeError(name+' failed; see '+str(run))
            step('capture_step',['scripts/collect_d2_model_history.py','--inputs',config['inputs'],'--models',config['models'],
                '--out',str(run/'capture'),'--start',config['history_start'],'--end',day])
            capture=read(run/'capture/plan.json');sessions=read(run/'capture/sessions.json')
            plan=read(ROOT/'certalpha_runs/three_source_inference_v1/plan.json')
            plan['query_asof']=datetime.now(timezone.utc).isoformat()
            plan['securities']=[c+('.SH' if c.startswith('6') else '.BJ' if c.startswith(('4','8','9')) else '.SZ') for c in capture['context_stocks']]
            plan['dates']=sessions
            for source in plan['sources'].values():source['expected_dates']=[day] if source['frequency']=='snapshot' else sessions
            save(run/'cross_source_plan.json',plan)
            step('other_sources_step',['scripts/collect_external_market.py','--plan',str(run/'cross_source_plan.json'),
                '--out',str(run/'other_sources'),'--deps',config['deps']])
            step('assemble_step',['scripts/assemble_d2_captured_inputs.py','--capture',str(run/'capture'),
                '--inputs',config['inputs'],'--out',str(run/'assembled')])
            step('lifecycle_adjustment_step',['scripts/collect_d2_lifecycle_adjustment.py',
                '--run',str(run),'--deps',config['deps']])
            step('csmar_contract_step',['scripts/reconcile_d2_csmar_inputs.py',
                '--run',str(run),'--inputs',config['inputs']])
        if read(run/'capture/plan.json')['end']!=day:raise ValueError('not latest completed session')
        plan=read(run/'capture/plan.json')
        if plan['input_manifest_sha256']!=config['frozen_files'][config['inputs']+'/manifest.json']:
            raise ValueError('input manifest binding mismatch')
        if plan['models']!={str((ROOT/p).resolve()):sha for p,sha in config['frozen_files'].items() if p.endswith('/model.json')}:
            raise ValueError('captured model roster mismatch')
        report=assess(run)
        report.update(created_at=datetime.now(timezone.utc).isoformat(),config_sha256=file_sha(CONFIG),
            runner_sha256=file_sha(Path(__file__)),gate_sha256=file_sha(ROOT/'certalpha/d2_daily_gate.py'))
        if (run/'daily_receipt.json').exists():
            old=run/'daily_receipt.json'
            archive=run/'receipt_history'/('receipt_'+file_sha(old)+'.json')
            if not archive.exists():save(archive,read(old))
        save(run/'daily_receipt.json',report)
        pointer=dict(session=day,run=str(run),admission=report['status'],receipt_sha256=file_sha(run/'daily_receipt.json'))
        save(BASE/'latest.json',pointer)
        save(BASE/'status.json',dict(**pointer,blockers=report['blockers'],prediction_published=False))
        return {'status':'DAILY_INPUTS_UPDATED','session':day,'admission':report['status'],
                'complete_stocks':report['complete_stocks'],'context_stocks':report['context_stocks']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evaluate-run',type=Path);args=p.parse_args()
    try:
        result=tick(args.evaluate_run);save(BASE/'last_attempt.json',result)
        if sys.stdout:print(json.dumps(result,ensure_ascii=True))
    except Exception as exc:
        failure=dict(status='FAILED',at=datetime.now(timezone.utc).isoformat(),error=type(exc).__name__+': '+str(exc))
        if hasattr(exc,'report'):failure['production_anomalies']=exc.report
        save(BASE/'last_failure.json',failure)
        raise
