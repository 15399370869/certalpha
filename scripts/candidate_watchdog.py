"""One scheduler-safe monitoring tick; durable local alerts and atomic heartbeat."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.production_candidate import CandidateRuntime

def update_health(base, accounts, at=None):
    from certalpha.local_publication import read
    at=at or datetime.now(timezone.utc)
    base=Path(base);issues=[]
    journal=read(base/'publication.json')
    if journal and journal.get('state')=='PREPARED':issues.append({'reason':'PUBLICATION_RECOVERY_REQUIRED'})
    latest=read(base/'latest.json');attempt=read(base/'last_attempt.json');failure=read(base/'last_failure.json')
    if not latest:return [{'reason':'UPDATE_NOT_INITIALIZED'}]
    registered=next((r for r in accounts if r.get('id')=='three_source_raw_inference'),None)
    if registered and (ROOT/registered['job']).resolve()!=(Path(latest['run'])/'job.json').resolve():
        issues.append({'reason':'PUBLICATION_POINTER_MISMATCH'})
    def stamp(value):return datetime.fromisoformat(value.replace('Z','+00:00'))
    good=latest.get('ended_at',latest.get('started_at'))
    if attempt and attempt.get('status') in {'COMPLETED','ALREADY_COMPLETED'}:good=max(good,attempt['at'],key=stamp)
    if failure and stamp(failure['at'])>stamp(good):issues.append({'reason':'DAILY_UPDATE_FAILED','detail':failure.get('error')})
    if (at-stamp(good)).total_seconds()>26*3600:issues.append({'reason':'DAILY_UPDATE_HEARTBEAT_STALE'})
    return issues

def check(config_path, out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    issues=[];accounts=[]
    try:
        config=json.loads(Path(config_path).read_text(encoding='utf-8'))
        if any(r.get('id')=='three_source_raw_inference' for r in config['accounts']):
            issues.extend(update_health(ROOT/'certalpha_runs/three_source_daily',config['accounts']))
        for row in config['accounts']:
            if row.get('mode')=='VALIDATED_RAW_CLOSE_INFERENCE':
                try:
                    from certalpha.online_shadow import ShadowService
                    from certalpha.three_source_gate import validate_job
                    db=ROOT/row['db']
                    if not db.is_file():raise ValueError('registered database missing')
                    service=ShadowService(db);integrity=service.verify()
                    job=json.loads((ROOT/row['job']).read_text(encoding='utf-8'))
                    _,report=validate_job(job,service)
                    accounts.append({'id':row['id'],'mode':row['mode'],'source_gate':report['status'],'ledger_integrity':integrity})
                except Exception as exc:issues.append({'account':row['id'],'reason':type(exc).__name__+': '+str(exc)})
                continue
            if row.get('runtime_controller')!='production_candidate_v1':continue
            try:
                db=(ROOT/row['db']).resolve()
                if not db.is_file():raise ValueError('registered database missing')
                rt=CandidateRuntime(db);health=rt.monitor()
                job=json.loads((ROOT/row['job']).read_text(encoding='utf-8'))
                release=rt.service.get('runtime_release',health['active_release'])
                from certalpha.online_shadow import digest
                if release['runtime_code_sha256']!=digest((ROOT/'certalpha/production_candidate.py').read_text(encoding='utf-8')):
                    issues.append({'account':row['id'],'reason':'RUNTIME_CODE_DRIFT'})
                raw=Path(job['close_parquet']).read_bytes()
                if hashlib.sha256(raw).hexdigest()!=job['input_sha256']:
                    issues.append({'account':row['id'],'reason':'INPUT_HASH_CHANGED'})
                for task in health['jobs']:
                    if task['state']=='FAILED':issues.append({'account':row['id'],'reason':'TASK_FAILED','key':task['key']})
                    if task['state']=='RUNNING':
                        import time
                        if task['lease']<time.time():issues.append({'account':row['id'],'reason':'WORKER_LEASE_EXPIRED','key':task['key']})
                accounts.append({'id':row['id'],'active_release':health['active_release'],
                                 'mode':release['mode'],'expected_session':job['expected_session'],
                                 'ledger_integrity':health['integrity'],'job_count':len(health['jobs'])})
            except Exception as exc:issues.append({'account':row['id'],'reason':type(exc).__name__+': '+str(exc)})
        if not accounts:issues.append({'reason':'NO_HEALTHY_CANDIDATE_ACCOUNT'})
    except Exception as exc:issues.append({'reason':type(exc).__name__+': '+str(exc)})
    body={'at':datetime.now(timezone.utc).isoformat(),'status':'ALERT' if issues else 'HEALTHY_LOCAL_REPLAY',
          'accounts':accounts,'issues':issues,'production_use_allowed':False,
          'notification_channel':'LOCAL_DURABLE_FILE_ONLY'}
    temporary=out/('heartbeat.'+str(os.getpid())+'.tmp')
    temporary.write_text(json.dumps(body,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temporary,out/'heartbeat.json')
    signature=hashlib.sha256(json.dumps(issues,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    previous=out/'issue_signature.txt'
    changed=not previous.exists() or previous.read_text()!=signature
    if changed and (issues or previous.exists()):
        with (out/'alerts.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(body,ensure_ascii=False)+'\n')
    previous.write_text(signature)
    return body

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'profiles/pku_certalpha/online_shadow_web_v1.json')
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=check(a.config,a.out);print(json.dumps(result,ensure_ascii=True))
    raise SystemExit(1 if result['issues'] else 0)
