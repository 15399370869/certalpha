"""Rehearse the actual daily-worker candidate path; record partial seven-gate readiness."""
from pathlib import Path
import argparse, copy, hashlib, json, os, sqlite3, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from certalpha import pku_data
from certalpha.online_shadow import ShadowService,fit_stock,digest,frame_hash,now
from certalpha.production_candidate import CandidateRuntime


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);results=[]
    def check(name,fn):
        try:
            value=fn();results.append({'check':name,'status':'PASS','detail':value})
        except Exception as exc:
            results.append({'check':name,'status':'FAIL','error':type(exc).__name__+': '+str(exc)})
    def assert_true(value):
        assert value
        return True
    source=pku_data.load_panel('train','close')
    # Universe is frozen using training-prefix completeness, never future returns.
    train=source.iloc[:200];stocks=train.columns[train.notna().all() & train.gt(0).all()].tolist()[:10]
    assert len(stocks)==10
    panel=source.iloc[:201].loc[:,stocks].copy();day=str(panel.index[-1].date());cutoff=str(panel.index[-2].date())
    panel.to_parquet(out/'close.parquet')
    model=fit_stock(panel,cutoff);write(out/'model.json',model)
    runtime=CandidateRuntime(out/'account.sqlite3');s=runtime.service
    cfg={'scope':'SHADOW_ONLY','daily_market_assumption':'AKSHARE_DAILY_AVAILABLE','outcome_horizon_sessions':20,'calendar_status':'DEMO_UNVERIFIED',
         'minimum_training_candidates':100,'outcome_thresholds':{'rankic_min':.01,'worst_block_ic_min':0.,'turnover_max':1.}}
    s.freeze('candidate_v1',cfg);s.register_model('ridge_v1',model)
    config={'mode':'HISTORICAL_REPLAY','execution_protocol':'shadow_top5_equal_intents_v1','model_id':'ridge_v1',
            'model_sha256':digest(model),'contract_id':'candidate_v1','stocks':stocks,'timeout_seconds':2,'max_age_seconds':3600,'max_input_bytes':10_000_000}
    runtime.release('r1',config,role='release_operator')
    runtime.backup(out/'before_tick.sqlite3',role='release_operator')
    job={'runtime_controller':'production_candidate_v1','db':str(out/'account.sqlite3'),'contract_id':'candidate_v1','model_id':'ridge_v1',
         'close_parquet':str(out/'close.parquet'),'input_sha256':hashlib.sha256((out/'close.parquet').read_bytes()).hexdigest(),
         'prefix_sha256':frame_hash(panel),'expected_session':day,'available_at':now(),'source':'CSMAR_DEVELOPMENT_REPLAY',
         'data_quality':'REGISTERED_REPLAY_CLOSE_ONLY','evidence_directory':str(out/'worker_receipts')}
    write(out/'job.json',job)
    def worker():
        r=subprocess.run([sys.executable,'scripts/online_shadow_daily.py','--job',str(out/'job.json')],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=30)
        write(out/'worker_process.json',{'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
        assert r.returncode==0,r.stderr+r.stdout
        return json.loads(r.stdout.strip().splitlines()[-1])
    check('actual_daily_worker_entry',worker)
    result=runtime.tick(job)
    check('restart_and_duplicate',lambda:assert_true(CandidateRuntime(out/'account.sqlite3').tick(job)==result and len(s.all('runtime_decision'))==1))
    def concurrency():
        with ThreadPoolExecutor(max_workers=4) as pool: values=list(pool.map(lambda _:CandidateRuntime(out/'account.sqlite3').tick(job),range(4)))
        assert all(v==result for v in values) and len(s.all('runtime_decision'))==1
        return {'requests':4,'decisions':1,'fills':0,'confirmation_opportunities_consumed':0}
    check('concurrent_duplicate_requests',concurrency)
    def future():
        extended=pd.concat([panel,pd.DataFrame(9999.,index=[panel.index[-1]+pd.Timedelta(days=1)],columns=stocks)])
        altered=extended.copy();altered.iloc[-1]=1234567.
        fitted=fit_stock(altered,cutoff);fitted.pop('created_at');original=dict(model);original.pop('created_at');assert fitted==original
        other=CandidateRuntime(out/'before_tick.sqlite3')
        extended.to_parquet(out/'future.parquet');j={**job,'close_parquet':str(out/'future.parquet'),'input_sha256':hashlib.sha256((out/'future.parquet').read_bytes()).hexdigest()}
        assert other.tick(j)==result
        return {'fit_state':True,'predictions':True,'target_weights':True,'order_intents':True,'scope':'frozen close feed to shadow intents; no executed positions/fills'}
    check('future_truncation_and_perturbation',future)
    def rejects(name,mutate,forward=False,timeout=None):
        db=out/(name+'.sqlite3');runtime.backup(db,role='release_operator');rt=CandidateRuntime(db)
        conf={**config,'mode':'FORWARD_SHADOW' if forward else 'HISTORICAL_REPLAY'};rt.release(name,conf,role='release_operator')
        if timeout is not None:
            conf['timeout_seconds']=timeout;rt.release(name+'_timeout',conf,role='release_operator');name=name+'_timeout'
        j=copy.deepcopy(job);mutate(j)
        try:rt.tick(j)
        except Exception as exc:
            assert rt.health()['alerts'];return {'rejected':str(exc),'alert_recorded':True,'no_decision':not any(k.startswith(name+'/') for k,_ in rt.service.all('runtime_decision'))}
        raise AssertionError('bad input admitted')
    check('stale_daily_feed_blocked',lambda:rejects('stale',lambda j:j.update(expected_session='2099-01-01')))
    check('input_revision_blocked',lambda:rejects('revision',lambda j:j.update(prefix_sha256='bad')))
    check('unaccepted_cross_source_status_blocked',lambda:rejects('conflict',lambda j:j.update(data_quality='STAGED_BLOCKED')))
    check('expired_forward_feed_blocked',lambda:rejects('freshness',lambda j:j.update(available_at='2018-01-01T00:00:00+00:00'),True))
    def empty_prediction():
        from unittest.mock import patch
        with patch('certalpha.online_shadow.stock_predict',return_value={}):
            return rejects('empty_prediction',lambda j:None)
    check('empty_prediction_alert_and_stop',empty_prediction)
    check('timeout_alert_and_stop',lambda:rejects('timeout',lambda j:None,timeout=.000001))
    def fencing():
        from unittest.mock import patch
        runtime.backup(out/'fence.sqlite3',role='release_operator');rt=CandidateRuntime(out/'fence.sqlite3')
        rt.release('fence',config,role='release_operator');original=rt.service.daily
        def supersede(*args,**kwargs):
            value=original(*args,**kwargs)
            with rt.service.db() as conn:conn.execute("UPDATE runtime_jobs SET attempts=attempts+1 WHERE key=?",('fence/'+day,))
            return value
        with patch.object(rt.service,'daily',side_effect=supersede):
            try:rt.tick(job)
            except RuntimeError:pass
            else:raise AssertionError('superseded worker committed')
        task=next(r for r in rt.health()['jobs'] if r['key']=='fence/'+day)
        assert task['state']=='RUNNING' and task['attempts']==2
        assert not any(k=='fence/'+day for k,_ in rt.service.all('runtime_decision'))
        return {'stale_worker_cannot_commit':True,'new_owner_state_preserved':True,'injected_lease_reassignment':True}
    check('superseded_worker_fenced',fencing)
    def denied():
        for role in ['chat_model','inference_worker']:
            try:runtime.release('forbidden',config,role=role)
            except PermissionError:continue
            raise AssertionError('unauthorized publish')
        return {'application_roles_denied':True,'os_account_isolation':'NOT_VERIFIED'}
    check('publish_role_denied_and_audited',denied)
    def crash():
        rt=CandidateRuntime(out/'crash.sqlite3');runtime.backup(out/'crash_seed.sqlite3',role='release_operator')
        # Work on a separate writable restore, with an already completed seed under a new release.
        rt=CandidateRuntime(out/'crash_seed.sqlite3');rt.release('crash',config,role='release_operator')
        crash_job={**job,'db':str(out/'crash_seed.sqlite3')};write(out/'crash_job.json',crash_job)
        code='import json,sys;from certalpha.production_candidate import CandidateRuntime;j=json.load(open(sys.argv[1],encoding="utf-8"));CandidateRuntime(j["db"]).tick(j,crash_after_claim=True)'
        proc=subprocess.run([sys.executable,'-c',code,str(out/'crash_job.json')],cwd=ROOT,timeout=20)
        assert proc.returncode==73
        time.sleep(2.1);rt.monitor()
        assert any(x['code']=='WORKER_LEASE_EXPIRED' for x in rt.health()['alerts'])
        recovered=rt.tick(crash_job);assert recovered['status']=='PREDICTED'
        assert next(x for x in rt.health()['jobs'] if x['key'].startswith('crash/'))['attempts']==2
        return {'crash_exit':73,'lease_alert':True,'recovered_attempt':2}
    check('process_kill_lease_alert_and_resume',crash)
    def rollback():
        runtime.release('r2',config,role='release_operator');runtime.activate('r1',role='release_operator')
        try:runtime.release('broken',{**config,'model_sha256':'invalid'},role='release_operator')
        except ValueError:pass
        assert runtime.health()['active_release']=='r1'
        with s.db() as conn:
            conn.execute('BEGIN IMMEDIATE');conn.execute('CREATE TABLE failed_migration(x)');conn.rollback()
            assert not conn.execute("SELECT name FROM sqlite_master WHERE name='failed_migration'").fetchone()
        return {'active':'r1','invalid_upgrade_rejected':True,'ddl_transaction_rollback':True,'scope':'same installed Python environment; not clean-host deployment'}
    check('release_rollback_and_failed_schema_migration',rollback)
    def backup():
        runtime.backup(out/'restored.sqlite3',role='release_operator');restored=CandidateRuntime(out/'restored.sqlite3')
        assert restored.service.verify()==s.verify() and restored.tick(job)==result
        return restored.service.verify()
    check('backup_restore_ledger_and_result_identity',backup)
    check('no_execution_or_economic_promotion',lambda:assert_true(result['execution_status'].startswith('BLOCKED') and not result['production_use_allowed']))
    gates=[{'condition':1,'status':'PARTIAL','remaining':'New-date feed, corporate actions/state completeness and cross-source remediation not accepted.'},
           {'condition':2,'status':'PARTIAL','remaining':'Close-to-shadow-intent prefix tested; raw ingestion, learned D2 selection, real positions and fills not covered.'},
           {'condition':3,'status':'PASS_LOCAL_SHADOW','remaining':'No real fills or confirmation authorization in this chain.'},
           {'condition':4,'status':'PARTIAL','remaining':'Clean-host deployment and OS/service installation not performed.'},
           {'condition':5,'status':'PARTIAL','remaining':'Local durable alerts/monitor command tested; unattended alert delivery and model drift policy not accepted.'},
           {'condition':6,'status':'PARTIAL','remaining':'App roles tested; independent OS principals and ACLs not configured.'},
           {'condition':7,'status':'BLOCKED','remaining':'No independent screening-gain or same-cost executable portfolio evidence.'}]
    report={'schema':'production-candidate-acceptance/v1','at':now(),'status':'LOCAL_SHADOW_REHEARSAL_ONLY',
            'scope':{'stocks':stocks,'training_cutoff':cutoff,'decision_day':day,'model':'Ridge fixed alpha=1, mom5/mom20/vol20','execution':'shadow_top5_equal_intents_v1'},
            'checks':results,'gates':gates,'production_use_allowed':False,'overall_seven_conditions_closed':False,
            'data_manifest_sha256':pku_data.batch_data_manifest_hash(),
            'code_sha256':{rel:hashlib.sha256((ROOT/rel).read_bytes()).hexdigest() for rel in ['certalpha/production_candidate.py','scripts/online_shadow_daily.py','certalpha/online_shadow_web.py','scripts/accept_production_candidate.py']}}
    write(out/'report.json',report);write(out/'health.json',runtime.health());write(out/'release.json',config)
    print(json.dumps({'checks':len(results),'failed':[r for r in results if r['status']=='FAIL'],'out':str(out)},ensure_ascii=True))
    return 1 if any(r['status']=='FAIL' for r in results) else 0

if __name__=='__main__':raise SystemExit(main())
