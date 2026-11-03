"""Install the rehearsed local replay account into the existing web/worker allowlist."""
from pathlib import Path
import argparse,json,shutil,sys,time,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.production_candidate import CandidateRuntime
from certalpha.online_shadow import digest,now
from certalpha import online_shadow_web as web

def write(path,body):path.write_text(json.dumps(body,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    p=argparse.ArgumentParser();p.add_argument('--acceptance',type=Path,required=True);p.add_argument('--version',default='local_shadow');a=p.parse_args();source=a.acceptance.resolve()
    report=json.loads((source/'report.json').read_text(encoding='utf-8'))
    if any(r['status']!='PASS' for r in report['checks']):raise ValueError('acceptance has failures')
    for rel,sha in report['code_sha256'].items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=sha:raise ValueError('acceptance code drift')
    import re
    if not re.fullmatch(r'local_shadow(?:_v[0-9]+)?',a.version):raise ValueError('unknown deployment version')
    out=ROOT/'certalpha_runs/production_candidate_20261031'/a.version;out.mkdir(parents=True,exist_ok=False)
    runtime=CandidateRuntime(out/'account.sqlite3');model=json.loads((source/'model.json').read_text(encoding='utf-8'))
    old=CandidateRuntime(source/'account.sqlite3').service.get('contract','candidate_v1')
    runtime.service.freeze('candidate_v1',old);runtime.service.register_model('ridge_v1',model)
    config=json.loads((source/'release.json').read_text(encoding='utf-8'));config['timeout_seconds']=60
    runtime.release('local_shadow_v1',config,role='release_operator')
    shutil.copy2(source/'close.parquet',out/'close.parquet')
    job=json.loads((source/'job.json').read_text(encoding='utf-8'))
    job.update(db=str(out/'account.sqlite3'),close_parquet=str(out/'close.parquet'),evidence_directory=str(out/'receipts'))
    write(out/'job.json',job)
    config_path=web.CONFIG;backup=out/'previous_web_config.json';shutil.copy2(config_path,backup)
    document=json.loads(config_path.read_text(encoding='utf-8'))
    ident='production_candidate_local'
    row={'id':ident,'name':'本机生产候选 · 历史回放验收','mode':'HISTORICAL_REPLAY',
         'runtime_controller':'production_candidate_v1','db':(out/'account.sqlite3').relative_to(ROOT).as_posix(),
         'job':(out/'job.json').relative_to(ROOT).as_posix(),'receipt_dir':(out/'receipts').relative_to(ROOT).as_posix()}
    document['accounts']=[r for r in document['accounts'] if r['id']!=ident]+[row]
    temporary=config_path.with_suffix('.candidate.tmp');write(temporary,document);temporary.replace(config_path)
    try:
        submitted=web.enqueue(ident)
        deadline=time.monotonic()+40
        while time.monotonic()<deadline:
            state=web.detail(ident)
            if not state['running']:break
            time.sleep(.1)
        else:raise TimeoutError('web controller did not finish')
        receipt=next(r for r in state['runs'] if r['run_id']==submitted['run_id'])
        assert receipt['status']=='PREDICTED',receipt
        assert runtime.health()['jobs'][0]['state']=='COMPLETED'
        runtime.backup(out/'deployment_backup.sqlite3',role='release_operator')
        result={'status':'REGISTERED_LOCAL_REPLAY_ACCOUNT','registered_at':now(),'account_id':ident,'account':row,
                'web_controller_run':receipt,'worker_decisions':len(runtime.service.all('runtime_decision')),
                'actual_http_request_tested':False,'live_feed_connected':False,'production_use_allowed':False,
                'runtime_health':runtime.health(),'config_backup':str(backup),'acceptance_report_sha256':hashlib.sha256((source/'report.json').read_bytes()).hexdigest()}
        write(out/'deployment_receipt.json',result)
        print(json.dumps({'status':result['status'],'account_id':ident,'web_run_status':receipt['status']},ensure_ascii=True))
    except BaseException:
        shutil.copy2(backup,config_path)
        raise
if __name__=='__main__':main()
