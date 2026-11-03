"""One scheduled-worker tick. Input is an already materialized AKShare close panel.

Job JSON fields: db, contract_id, model_id, close_parquet, available_at,
expected_session, evidence_directory. Produces a unique receipt every invocation.
Configure expected_session from the trading calendar, never a guessed weekday.
"""
import argparse,json,sys,uuid,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from certalpha.online_shadow import ShadowService,now

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',required=True,type=Path);a=p.parse_args()
    job=json.loads(a.job.read_text(encoding='utf-8'))
    out=Path(job['evidence_directory']);out.mkdir(parents=True,exist_ok=True)
    receipt={'started_at':now(),'job_sha256':hashlib.sha256(a.job.read_bytes()).hexdigest(),'production_use_allowed':False}
    rc=0
    try:
        if job.get('runtime_controller') == 'three_source_inference_v1':
            from certalpha.three_source_gate import validate_job
            s=ShadowService(job['db']);s.verify()
            frame,admission=validate_job(job,s)
            result=s.daily(job['contract_id'],job['model_id'],frame,available_at=job['available_at'],source='THREE_SOURCE_VALIDATED_RAW_CLOSE')
            receipt.update(status='PREDICTED',result=result,source_admission=admission,
                           inference_scope='REGISTERED_RAW_CLOSE_SCORING_ONLY',trading_authorized=False)
        elif job.get('runtime_controller') == 'production_candidate_v1':
            from certalpha.production_candidate import CandidateRuntime
            runtime=CandidateRuntime(job['db'])
            result=runtime.tick(job)
            receipt.update(status=result['status'],result=result,health=runtime.health())
            receipt['ended_at']=now()
            path=out/('tick_'+uuid.uuid4().hex+'.json')
            path.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
            print(json.dumps({'status':receipt['status'],'receipt':str(path),'exit_code':0},ensure_ascii=True))
            return
        else:
            legacy_tick(job,receipt)
        if receipt['status']=='WAITING_DATA':rc=2
    except Exception as exc:
        rc=1;receipt.update(status='FAILED',error=type(exc).__name__+': '+str(exc))
        if hasattr(exc,'report'):receipt['production_anomalies']=exc.report
    receipt['ended_at']=now()
    path=out/('tick_'+uuid.uuid4().hex+'.json')
    path.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':receipt['status'],'receipt':str(path),'exit_code':rc},ensure_ascii=True))
    raise SystemExit(rc)


def legacy_tick(job,receipt):
        out=Path(job['evidence_directory'])
        s=ShadowService(job['db']);s.verify()
        frame=pd.read_parquet(job['close_parquet'])
        latest=str(frame.index[-1].date())
        if latest<job['expected_session']:
            receipt.update(status='WAITING_DATA',latest_available=latest,expected_session=job['expected_session']);rc=2
        elif latest>job['expected_session']:
            raise ValueError('input extends beyond declared decision session')
        else:
            raw=Path(job['close_parquet']).read_bytes();sha=hashlib.sha256(raw).hexdigest()
            from certalpha.production_anomalies import market_scope_report, require_report
            report=market_scope_report([],[(latest,str(c)) for c in frame.columns],
                source=job['close_parquet'],source_sha256=sha)
            receipt['production_anomalies']=report
            require_report(report)
            snapshot=out/(sha+'.parquet')
            if not snapshot.exists():
                with snapshot.open('xb') as f:f.write(raw)
            elif hashlib.sha256(snapshot.read_bytes()).hexdigest()!=sha:raise ValueError('saved input corrupted')
            result=s.daily(job['contract_id'],job['model_id'],frame,available_at=job['available_at'],source=job.get('source','AKSHARE_ASSUMED'))
            receipt.update(status='PREDICTED',result=result,input_snapshot=str(snapshot),input_sha256=sha,health=s.status())

if __name__=='__main__':main()
