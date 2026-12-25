"""Central one-shot paired portfolio replay, initially development-only.

This worker closes the shared-ledger/recovery plumbing. Forward authorization
still requires the raw-to-orders certificate and matured availability receipts;
there is intentionally no flag to bypass those missing prerequisites here.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pandas as pd
from .evaluation_access import EvaluationAccessLedger, EvaluationAccessError
from .evaluation_protocol import content_hash
from .portfolio_execution import run_portfolio_execution
from .strict_execution_inputs import compare_execution_journals
from .csmar_settlement import require_settlement_rows


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, body):
    with Path(path).open('x',encoding='utf8') as f:
        json.dump(body,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.flush();os.fsync(f.fileno())


def register_pair(directory, *, input_paths, execution, ledger_path):
    if set(input_paths)!=set(('candidate','baseline','panel','actions','registry')):
        raise ValueError('exact paired input roster required')
    # Only inspect indices before registration; do not open prediction values.
    for role in ('candidate','baseline','panel'):
        ix=pd.DatetimeIndex(pd.read_parquet(input_paths[role],columns=[]).index)
        if ix.empty or ix.max()>=pd.Timestamp('2026-10-27'):
            raise ValueError('development worker cannot authorize forward inputs')
    if set(execution)-{'top_n','rebalance_days','capital_cny','participation_rate','protocol_ref','daily_stress'}:
        raise ValueError('unexpected execution setting')
    code={str(p.resolve()):sha(p) for p in sorted(Path(__file__).parent.rglob('*.py'))}
    body={'schema':'certalpha.central-paired-worker/v1','scope':'development_only',
          'registered_at_utc':datetime.now(timezone.utc).isoformat(),
          'ledger_path':str(Path(ledger_path).resolve()),
          'input_paths':{k:str(Path(v).resolve()) for k,v in input_paths.items()},
          'inputs_sha256':{k:sha(v) for k,v in input_paths.items()},'code_sha256':code,
          'execution':execution,'account_model':'independently funded counterfactual accounts with identical constraints',
          'formal_evaluation_authorized':False}
    body['bundle_sha256']=content_hash({'code':code,'execution':execution})
    body['snapshot_sha256']=content_hash(body['inputs_sha256'])
    body['sha256']=content_hash(body)
    ledger=EvaluationAccessLedger(ledger_path)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    _write(directory/'manifest.json',body)
    ledger.register(body['sha256'],body['bundle_sha256'])
    ledger.bind_snapshot(body['sha256'],body['bundle_sha256'],body['snapshot_sha256'])
    return body


def _verify(directory):
    m=json.loads((Path(directory)/'manifest.json').read_text(encoding='utf8'))
    if m.get('sha256')!=content_hash({k:v for k,v in m.items() if k!='sha256'}):
        raise ValueError('paired worker manifest changed')
    if m['scope']!='development_only':raise ValueError('forward authorization not implemented by this worker')
    code={str(p.resolve()):sha(p) for p in sorted(Path(__file__).parent.rglob('*.py'))}
    if code!=m['code_sha256']:raise ValueError('frozen code inventory changed')
    for k,path in m['input_paths'].items():
        if sha(path)!=m['inputs_sha256'][k]:raise ValueError('bound input changed: '+k)
    return m,EvaluationAccessLedger(m['ledger_path'])


def execute_pair(directory, *, recover=False):
    directory=Path(directory);m,ledger=_verify(directory)
    contract=m['sha256'];state=ledger.state(contract);checkpoint=directory/'result.json'
    if checkpoint.exists():
        r=json.loads(checkpoint.read_text(encoding='utf8'))
        if r.get('sha256')!=content_hash({k:v for k,v in r.items() if k!='sha256'}) or r.get('contract')!=contract:
            raise ValueError('paired checkpoint modified')
        if state['state']=='SEALED':
            if state['result']!=r['sha256']:raise ValueError('sealed result mismatch')
            return r
        if state['state']!='RESULT_GENERATED':
            ledger.claim(contract,m['bundle_sha256'],m['snapshot_sha256'],recover=True)
            ledger.transition(contract,'OPEN_INPUTS',details={'recovery':'existing checkpoint only'})
            ledger.transition(contract,'RESULT_GENERATED',result_sha256=r['sha256'])
        ledger.transition(contract,'SEAL',result_sha256=r['sha256'])
        return r
    attempt=ledger.claim(contract,m['bundle_sha256'],m['snapshot_sha256'],recover=recover)
    try:
        ledger.transition(contract,'OPEN_INPUTS')
        paths=m['input_paths'];panel=pd.read_parquet(paths['panel'])
        scores={k:pd.read_parquet(paths[k]) for k in ('candidate','baseline')}
        if not scores['candidate'].index.equals(scores['baseline'].index) or not scores['candidate'].columns.equals(scores['baseline'].columns):
            raise ValueError('candidate/baseline axes mismatch')
        if not scores['candidate'].columns.equals(panel['close'].columns) or not scores['candidate'].index.isin(panel.index).all():
            raise ValueError('score axes outside frozen panel')
        actions=json.loads(Path(paths['actions']).read_text(encoding='utf8'))
        if isinstance(actions,dict):actions=require_settlement_rows(actions)
        journals={}
        for role in ('candidate','baseline'):
            result=run_portfolio_execution(scores[role],panel,corporate_actions=actions,
                protocol_registry_path=paths['registry'],**m['execution'])
            journals[role]=result['trade_journal']
        comparison=compare_execution_journals(journals['candidate'],journals['baseline'])
        payload={'journals':journals,'comparison':comparison}
        digest=content_hash(payload); previous=ledger.computation_digest(contract)
        if previous and previous!=digest:raise EvaluationAccessError('recovered computation differs')
        ledger.note(contract,'SCORES_COMPUTED',{'payload_sha256':digest})
        _verify(directory)
        r={'contract':contract,'attempt':attempt,'result':payload,
           'formal_evaluation_authorized':False}
        r['sha256']=content_hash(r)
        # A previous incomplete temp file is preserved as evidence. Each recovery
        # uses a fresh name; only the fully flushed file becomes the checkpoint.
        import uuid
        temporary=directory/(attempt+'.'+uuid.uuid4().hex+'.tmp.json')
        _write(temporary,r)
        if checkpoint.exists():raise ValueError('checkpoint appeared unexpectedly')
        os.replace(temporary,checkpoint)
        ledger.transition(contract,'RESULT_GENERATED',result_sha256=r['sha256'])
        ledger.transition(contract,'SEAL',result_sha256=r['sha256'])
        return r
    except BaseException as exc:
        if ledger.state(contract)['state'] in ('CLAIMED','INPUTS_OPENED'):
            ledger.transition(contract,'TECHNICAL_FAILURE',details={'type':type(exc).__name__,'reason':str(exc)})
        raise
