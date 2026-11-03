"""Local production-candidate controller. Immutable releases; shadow intents only.

App roles are defense in depth, not OS account isolation. No broker credentials,
confirmation authorization, or accepted-alpha status are granted by this module.
"""
from __future__ import annotations
import json
import io
import os
import sqlite3
import time
from pathlib import Path
import numpy as np
import pandas as pd
from .online_shadow import ShadowService, digest, now, frame_hash, stamp
from .production_anomalies import market_scope_report, require_report, policy_hash


class CandidateRuntime:
    def __init__(self, db):
        self.service = ShadowService(db)
        with self.service.db() as conn:
            conn.executescript('''CREATE TABLE IF NOT EXISTS runtime_schema(version INTEGER PRIMARY KEY);
            INSERT OR IGNORE INTO runtime_schema VALUES(1);
            CREATE TABLE IF NOT EXISTS runtime_active(slot INTEGER PRIMARY KEY CHECK(slot=1), release_id TEXT);
            CREATE TABLE IF NOT EXISTS runtime_jobs(key TEXT PRIMARY KEY, input_hash TEXT, state TEXT, lease REAL, attempts INTEGER, result TEXT);
            CREATE TABLE IF NOT EXISTS runtime_alerts(id INTEGER PRIMARY KEY, body TEXT);
            ''')

    def authorize(self, role, allowed, action):
        if role not in allowed:
            self.alert('PERMISSION_DENIED', {'role':role, 'action':action})
            raise PermissionError(action)

    def alert(self, code, detail):
        body={'at':now(),'code':code,'detail':detail,'action':'STOP_AFFECTED_TASK'}
        with self.service.db() as conn:
            conn.execute('INSERT INTO runtime_alerts(body) VALUES(?)',(json.dumps(body),))
            conn.execute('BEGIN IMMEDIATE') if not conn.in_transaction else None
            self.service._put(conn,'runtime_alert',digest(body),body)

    def release(self, ident, config, *, role):
        self.authorize(role, {'release_operator'}, 'publish')
        if config['mode'] not in {'HISTORICAL_REPLAY','FORWARD_SHADOW'} or config['execution_protocol']!='shadow_top5_equal_intents_v1':
            raise ValueError('unsupported release scope')
        if not 0<config['timeout_seconds']<=180 or len(config['stocks'])<5 or len(set(config['stocks']))!=len(config['stocks']):
            raise ValueError('invalid resource/universe contract')
        model=self.service.get('model',config['model_id'])
        if config['model_sha256']!=digest(model) or config['stocks']!=model['universe']:
            raise ValueError('model binding mismatch')
        config={**config,'runtime_code_sha256':digest(Path(__file__).read_text(encoding='utf-8')),
                'data_anomaly_policy_sha256':policy_hash()}
        with self.service.db() as conn:
            conn.execute('BEGIN IMMEDIATE')
            self.service._put(conn,'runtime_release',ident,config)
            conn.execute('INSERT INTO runtime_active VALUES(1,?) ON CONFLICT(slot) DO UPDATE SET release_id=excluded.release_id',(ident,))
            self.service._put(conn,'runtime_activation',ident+'/'+str(time.time_ns()),{'release_id':ident,'at':now(),'role':role})
        return config

    def activate(self, ident, *, role):
        config=self.service.get('runtime_release',ident)
        self.authorize(role,{'release_operator'},'rollback')
        with self.service.db() as conn:
            conn.execute('BEGIN IMMEDIATE')
            conn.execute('UPDATE runtime_active SET release_id=? WHERE slot=1',(ident,))
            self.service._put(conn,'runtime_activation',ident+'/'+str(time.time_ns()),{'release_id':ident,'at':now(),'role':role})
        return config

    def health(self):
        integrity=self.service.verify()
        with self.service.db() as conn:
            active=conn.execute('SELECT release_id FROM runtime_active WHERE slot=1').fetchone()
            jobs=[dict(row) for row in conn.execute('SELECT key,state,attempts,lease FROM runtime_jobs')]
            alerts=[json.loads(row['body']) for row in conn.execute('SELECT body FROM runtime_alerts ORDER BY id DESC LIMIT 50')]
        return {'integrity':integrity,'active_release':active[0] if active else None,'jobs':jobs,'alerts':alerts,
                'production_use_allowed':False,'broker_connected':False}

    def monitor(self):
        with self.service.db() as conn:
            expired=[row['key'] for row in conn.execute("SELECT key FROM runtime_jobs WHERE state='RUNNING' AND lease<?",(time.time(),))]
        for key in expired: self.alert('WORKER_LEASE_EXPIRED',{'key':key})
        return self.health()

    def tick(self, job, *, role='inference_worker', crash_after_claim=False):
        self.authorize(role,{'inference_worker'},'infer')
        self.service.verify()
        started=time.monotonic()
        with self.service.db() as conn:
            row=conn.execute('SELECT release_id FROM runtime_active WHERE slot=1').fetchone()
        if not row: raise ValueError('no active release')
        release_id=row[0]; config=self.service.get('runtime_release',release_id)
        if config['runtime_code_sha256']!=digest(Path(__file__).read_text(encoding='utf-8')):
            raise ValueError('runtime version changed; deploy a new release')
        if config.get('data_anomaly_policy_sha256')!=policy_hash():raise ValueError('data anomaly policy changed; deploy a new release')
        key=release_id+'/'+job['expected_session']; binding=digest(job)
        with self.service.db() as conn:
            conn.execute('BEGIN IMMEDIATE')
            prior=conn.execute('SELECT * FROM runtime_jobs WHERE key=?',(key,)).fetchone()
            if prior and prior['input_hash']!=binding: raise ValueError('conflicting repeated job')
            if prior and prior['state']=='COMPLETED':
                saved=json.loads(prior['result'])
                if saved != self.service.get('runtime_decision',key):
                    raise ValueError('cached result differs from audited decision')
                return saved
            if prior and prior['state']=='RUNNING' and prior['lease']>time.time(): return {'status':'BUSY','key':key}
            attempt=prior['attempts']+1 if prior else 1
            conn.execute('INSERT INTO runtime_jobs VALUES(?,?,?,?,?,NULL) ON CONFLICT(key) DO UPDATE SET state=excluded.state,lease=excluded.lease,attempts=runtime_jobs.attempts+1',
                         (key,binding,'RUNNING',time.time()+config['timeout_seconds'],1))
        if crash_after_claim: os._exit(73)  # acceptance injection; never enabled from job JSON
        try:
            if Path(job['close_parquet']).stat().st_size>config.get('max_input_bytes',100_000_000): raise ValueError('INPUT_RESOURCE_LIMIT')
            raw=Path(job['close_parquet']).read_bytes()
            import hashlib
            if hashlib.sha256(raw).hexdigest()!=job['input_sha256']: raise ValueError('INPUT_HASH_CHANGED')
            frame=pd.read_parquet(io.BytesIO(raw))
            if not isinstance(frame.index,pd.DatetimeIndex) or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
                raise ValueError('DATA_AXES_INVALID')
            frame=frame.loc[:job['expected_session'],config['stocks']].copy()
            if frame.empty or str(frame.index[-1].date())!=job['expected_session']: raise ValueError('DATA_STALE')
            if frame.isna().any().any() or not np.isfinite(frame.to_numpy()).all() or (frame<=0).any().any(): raise ValueError('DATA_COVERAGE_INVALID')
            if frame_hash(frame)!=job['prefix_sha256']: raise ValueError('DATA_REVISION_CONFLICT')
            if job['data_quality']!='REGISTERED_REPLAY_CLOSE_ONLY': raise ValueError('UNREVIEWED_DATA_STATUS')
            anomaly_report=market_scope_report([],[(job['expected_session'],c) for c in config['stocks']],
                source=job['close_parquet'],source_sha256=hashlib.sha256(raw).hexdigest())
            if config['mode']=='FORWARD_SHADOW':
                age=(stamp(now())-stamp(job['available_at'])).total_seconds()
                today=str(stamp(now()).tz_convert('Asia/Shanghai').date())
                if age<0 or age>config['max_age_seconds'] or job['expected_session']!=today: raise ValueError('DATA_FRESHNESS_BLOCKED')
                # Close-only source cannot establish state/action completeness.
                require_report(anomaly_report)
                raise ValueError('STATE_AND_CORPORATE_ACTION_COVERAGE_UNACCEPTED')
            result=self.service.daily(config['contract_id'],config['model_id'],frame,available_at=job['available_at'],source='REGISTERED_CSMAR_DEVELOPMENT_REPLAY')
            scores=result['scores']
            if len(scores)!=len(config['stocks']) or not np.isfinite(list(scores.values())).all(): raise ValueError('PREDICTION_COVERAGE_INVALID')
            picked=sorted(scores,key=lambda code:(-scores[code],code))[:5]
            targets={code:(.2 if code in picked else 0.) for code in config['stocks']}
            # Full target state with an immutable shadow intent, never a fill.
            intents=[{'instrument':code,'target_weight':weight,'earliest_execution':'NEXT_REGISTERED_SESSION','status':'BLOCKED_PENDING_EXECUTION_INPUTS'} for code,weight in targets.items()]
            if time.monotonic()-started>config['timeout_seconds']: raise TimeoutError('TASK_TIMEOUT')
            body={'status':'PREDICTED','key':key,'release_id':release_id,'day':job['expected_session'],
                  'scores':scores,'targets':targets,'order_intents':intents,'input_prefix_sha256':frame_hash(frame),
                  'execution_protocol':config['execution_protocol'],'execution_status':'BLOCKED_STATE_ACTIONS_NOT_ACCEPTED',
                  'production_anomalies':anomaly_report,
                  'production_use_allowed':False,'independent_evaluation':False,'mode':config['mode']}
            with self.service.db() as conn:
                conn.execute('BEGIN IMMEDIATE')
                owner=conn.execute('SELECT attempts,state,lease FROM runtime_jobs WHERE key=?',(key,)).fetchone()
                if owner['attempts']!=attempt or owner['state']!='RUNNING':raise RuntimeError('worker lease superseded')
                if owner['lease']<=time.time():raise RuntimeError('worker lease expired')
                active=conn.execute('SELECT release_id FROM runtime_active WHERE slot=1').fetchone()
                if not active or active[0]!=release_id:raise RuntimeError('active release changed during inference')
                self.service._put(conn,'runtime_decision',key,body)
                conn.execute('UPDATE runtime_jobs SET state=?,result=? WHERE key=?',('COMPLETED',json.dumps(body),key))
            return body
        except Exception as exc:
            detail={'key':key,'reason':str(exc)}
            if hasattr(exc,'report'):detail['production_anomalies']=exc.report
            self.alert(type(exc).__name__,detail)
            with self.service.db() as conn: conn.execute('UPDATE runtime_jobs SET state=? WHERE key=? AND attempts=? AND state=?',('FAILED',key,attempt,'RUNNING'))
            raise

    def backup(self, destination, *, role):
        self.authorize(role,{'release_operator'},'backup')
        return self.service.backup(destination)
