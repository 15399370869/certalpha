from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import json
import threading
import pytest
from certalpha import confirmation_queue as cq, dual_track as dt
from certalpha.confirmation_runtime import bind_runtime_protocol
from certalpha.execution_authorization import token_sha256, append_ledger


@pytest.fixture
def setup(tmp_path, monkeypatch):
    registry=tmp_path/'certalpha_runs/hyp_registry.jsonl'
    workdir=tmp_path/'workspace';workdir.mkdir()
    pending_file=workdir/'pending_confirm.jsonl'
    monkeypatch.setattr(cq,'_gate',lambda: ({'n_expired':0},{'allowed':True,'n_expired':0}))
    runner=SimpleNamespace(start=Mock(side_effect=lambda kind,factor,secret: {
        'runId':factor['run_id'],'kind':kind,'status':'queued','factor':factor,
        'secret':secret,'startedAt':'now','finishedAt':None,'executionMode':'worker','demo':False}))
    def read_pending():
        return [json.loads(x) for x in pending_file.read_text(encoding='utf-8').splitlines() if x.strip()] if pending_file.exists() else []
    def add(ident='one', expression='rank(close)', freeze=True):
        token='unit-test-authorization-'+ident
        ast=cq._canonical_ast_hash(expression)
        candidate={'ast_hash':ast,'factor_id':ident,'name':ident,'expression':expression,
                   'family':'custom','hypothesis':'H','mechanism':'M'}
        with pending_file.open('a',encoding='utf-8') as f:f.write(json.dumps(candidate)+'\n')
        identity={'ast_hash':ast,'hyp_id':'H-'+ident,'contract_sha256':'','run_id':'confirm-'+ident,'holdoutToken':token}
        if freeze:
            contract={k:'test' for k in dt.CONFIRM_REQUIRED}
            contract.update(title=ident,factor_id=ident,hypothesis='H',mechanism='M',family='custom',
                expression=expression,canonical_expression=expression,expected_sign=1,
                run_id=identity['run_id'],universe='hs300',random_seed=42,
                fingerprints={**{k:'0'*64 for k in dt.FINGERPRINT_KEYS},'certificate_path':'cert.json','data_root':'data'},
                execution={'data_source':'static','universe':'hs300','mode':'confirm','profile':'confirmation_snapshot_padded',
                    'start_date':'2024-01-01','end_date':'2025-12-31'},
                knowledge_model={},knowledge_context={'page_stores':{},'nli_models':{},
                    'human_review_ledger':'reviews.jsonl','human_review_ledger_head_sha256':'0'*64},
                holdout_authorization={'ledger_path':'once-'+ident+'.jsonl','protocol':{
                    'boundary':{'authorized_capabilities':['holdout_read']},
                    'gates_authorization':{'capability_token_sha256':{'holdout_read':token_sha256(token)}}}})
            for k in ('label_definition','preprocessing','cost_tradability','metrics_thresholds'):contract.pop(k,None)
            bind_runtime_protocol(contract)
            dt.register_hypothesis({'title':ident,'hypothesis':'H','expected_output':'test only'},track='confirm',registry_path=str(registry),hyp_id=identity['hyp_id'])
            event=dt.freeze_contract(identity['hyp_id'],contract,registry_path=str(registry))
            identity['contract_sha256']=event['contract_sha256']
        return candidate, identity
    def submit(items,request_id='test-request-01'):
        return cq.confirm_selected(runner,{'requestId':request_id,'items':items},repo_root=tmp_path,
            workdir=workdir,pending_file=pending_file,read_pending=read_pending,history_rows=lambda:[])
    return SimpleNamespace(root=tmp_path,registry=registry,workdir=workdir,pending_file=pending_file,
        runner=runner,add=add,submit=submit,read=read_pending)


def test_selected_dispatch_uses_frozen_contract_and_keeps_unselected(setup):
    first,item=setup.add();second,_=setup.add('two','rank(volume)')
    result=setup.submit([item])
    assert result['submitted']==1 and result['runs'][0]['runId']=='confirm-one'
    kind,factor=setup.runner.start.call_args.args
    assert kind=='confirm' and factor['expression']==first['expression']
    assert factor['start_date']=='2024-01-01' and 'prescreen_options' not in factor
    assert setup.read()==[second]
    persisted=(setup.workdir/'confirmation_submissions/test-request-01.json').read_text(encoding='utf-8')
    assert item['holdoutToken'] not in persisted and 'secret' not in persisted


def test_all_dispatches_each_and_replays_without_duplicate_workers(setup):
    _,a=setup.add();_,b=setup.add('two','rank(volume)')
    result=setup.submit([a,b]); replay=setup.submit([a,b])
    assert result['submitted']==2 and replay['submitted']==2 and replay['replayed']
    assert setup.runner.start.call_count==2 and setup.read()==[]


def test_partial_failure_keeps_blocked_candidates(setup):
    _,a=setup.add();second,b=setup.add('two','rank(volume)')
    b['holdoutToken']='invalid-test-code'
    result=setup.submit([a,b])
    assert result['submitted']==1 and len(result['skipped'])==1
    assert setup.read()==[second] and setup.runner.start.call_count==1
    assert b['holdoutToken'] not in json.dumps(result)


@pytest.mark.parametrize('change,status',[
    ({'holdoutToken':''},'authorization_required'),({'contract_sha256':''},'preregistration_required'),
    ({'run_id':'other'},'run_id_mismatch'),({'run_id':'../escape'},'invalid_run_id')])
def test_missing_or_changed_material_never_starts(setup,change,status):
    candidate,item=setup.add();item.update(change)
    result=setup.submit([item])
    assert result['submitted']==0 and result['skipped'][0]['status']==status
    setup.runner.start.assert_not_called();assert setup.read()==[candidate]


def test_non_pending_and_duplicate_items_are_explicit(setup):
    _,item=setup.add()
    result=setup.submit([item,item])
    assert result['submitted']==1 and result['skipped'][0]['status']=='duplicate'
    result=setup.submit([item],'new-request-01')
    assert result['submitted']==0 and result['skipped'][0]['status']=='not_pending'


def test_contract_for_different_expression_is_rejected(setup):
    candidate,a=setup.add();_,b=setup.add('two','rank(volume)')
    b['ast_hash']=a['ast_hash']
    result=setup.submit([b])
    assert result['skipped'][0]['status']=='candidate_mismatch'
    setup.runner.start.assert_not_called();assert candidate in setup.read()


def test_spent_authorization_is_rejected_before_start(setup):
    candidate,item=setup.add()
    path=setup.root/'once-one.jsonl';fp=token_sha256(item['holdoutToken'])
    append_ledger(path,'AUTHORIZED',fp);append_ledger(path,'STARTED',fp)
    result=setup.submit([item]);assert result['submitted']==0
    assert setup.read()==[candidate];setup.runner.start.assert_not_called()


def test_same_request_id_cannot_change_selection(setup):
    _,a=setup.add();setup.submit([a])
    _,b=setup.add('two','rank(volume)')
    with pytest.raises(ValueError,match='另一组'):setup.submit([b])
    assert setup.runner.start.call_count==1


def test_concurrent_retry_starts_only_once(setup):
    _,a=setup.add();results=[]
    def call():results.append(setup.submit([a]))
    threads=[threading.Thread(target=call) for _ in range(2)]
    for t in threads:t.start()
    for t in threads:t.join()
    assert len(results)==2 and all(r['submitted']==1 for r in results)
    assert setup.runner.start.call_count==1


def test_catalog_reports_contract_and_preserves_missing_material_rows(setup):
    _,a=setup.add();candidate,b=setup.add('two','rank(volume)',freeze=False)
    rows=cq.pending_catalog(setup.read(),repo_root=setup.root,workdir=setup.workdir)
    assert rows[0]['confirmation']['contracts'][0]['available']
    assert rows[0]['confirmation']['contracts'][0]['contract_sha256']==a['contract_sha256']
    assert rows[1]['confirmation']['status']=='preregistration_required'
    assert a['holdoutToken'] not in json.dumps(rows)


def test_stale_evidence_blocks_same_single_and_batch_gate(setup,monkeypatch):
    _,a=setup.add()
    monkeypatch.setattr(cq,'_gate',lambda: ({},{'allowed':False,'reason':'expired'}))
    result=setup.submit([a]);assert result['skipped'][0]['status']=='evidence_stale'
    with pytest.raises(cq.SubmissionBlocked,match='expired'):
        cq.submit_confirmation(setup.runner,a,a['holdoutToken'],repo_root=setup.root,history_rows=[])
    setup.runner.start.assert_not_called()


def test_worker_failure_never_removes_candidate(setup):
    candidate,a=setup.add();setup.runner.start.side_effect=FileExistsError('already reserved')
    result=setup.submit([a]);assert result['skipped'][0]['status']=='already_submitted'
    assert setup.read()==[candidate]


def test_interrupted_receipt_does_not_restart_uncertain_dispatch(setup):
    _,a=setup.add();setup.submit([a])
    path=setup.workdir/'confirmation_submissions/test-request-01.json'
    receipt=json.loads(path.read_text(encoding='utf-8'))
    receipt['inflight']=[{'ast_hash':a['ast_hash'],'run_id':a['run_id']}]
    path.write_text(json.dumps(receipt),encoding='utf-8')
    result=setup.submit([a]);assert result['skipped'][-1]['status']=='submission_unknown'
    assert setup.runner.start.call_count==1


@pytest.mark.parametrize('extra',[{'expression':'rank(volume)'},{'prescreen_options':{}},{'start_date':'2020-01-01'}])
def test_batch_cannot_override_frozen_execution(setup,extra):
    _,a=setup.add()
    with pytest.raises(ValueError,match='仅接受'):setup.submit([{**a,**extra}])
    setup.runner.start.assert_not_called()


def test_http_selected_and_all_routes_dispatch_with_saved_receipt(setup,monkeypatch):
    import urllib.request
    from http.server import ThreadingHTTPServer
    from scripts import workspace_server as ws
    first,a=setup.add();second,b=setup.add('two','rank(volume)')
    monkeypatch.setattr(ws,'PKG_ROOT',setup.root)
    monkeypatch.setattr(ws,'WORKDIR',setup.workdir)
    monkeypatch.setattr(ws,'PENDING_FILE',setup.pending_file)
    monkeypatch.setattr(ws,'HISTORY_FILE',setup.root/'history.jsonl')
    monkeypatch.setattr(ws.Handler,'runner',setup.runner)
    server=ThreadingHTTPServer(('127.0.0.1',0),ws.Handler)
    host='http://127.0.0.1:'+str(server.server_port)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    def post(items,rid):
        req=urllib.request.Request(host+'/api/workspace/confirm-pending',
            data=json.dumps({'items':items,'requestId':rid}).encode(),
            headers={'Content-Type':'application/json','Origin':host})
        with urllib.request.urlopen(req) as r:return json.load(r)
    try:
        with urllib.request.urlopen(host+'/api/workspace/pending') as r:catalog=json.load(r)
        assert len(catalog['rows'])==2
        result=post([a],'http-selected-01');assert result['submitted']==1
        again=post([a],'http-selected-01');assert again['replayed']
        result=post([b],'http-all-02');assert result['submitted']==1
        assert setup.runner.start.call_count==2 and setup.read()==[]
        assert a['holdoutToken'] not in json.dumps(again)
    finally:
        server.shutdown();server.server_close();thread.join()


def test_actual_runner_builds_independent_worker_job_with_memory_only_token(setup,monkeypatch):
    from scripts import workspace_server as ws
    from certalpha import confirmation_runtime as runtime
    _,a=setup.add()
    monkeypatch.setattr(ws,'PKG_ROOT',setup.root)
    monkeypatch.setattr(ws,'WORKDIR',setup.workdir)
    contract=dt.frozen_contract(a['hyp_id'],a['contract_sha256'],registry_path=str(setup.registry))
    # Numerical data and knowledge certificate verification is independently
    # covered by runtime tests. This test covers the real queue envelope and entry.
    monkeypatch.setattr(runtime,'verify_contract_fingerprints',lambda c,r,**kw:{
        'live_fingerprints':{k:c['fingerprints'][k] for k in dt.FINGERPRINT_KEYS},
        'knowledge_verification':{}})
    dispatched=[]
    class ThreadCapture:
        def __init__(self,*args,**kwargs):self.kwargs=kwargs
        def start(self):dispatched.append(self.kwargs)
    monkeypatch.setattr(ws.threading,'Thread',ThreadCapture)
    runner=ws.ResearchRunner()
    result=cq.submit_confirmation(runner,a,a['holdoutToken'],repo_root=setup.root,history_rows=[])
    assert result['kind']=='confirm' and len(dispatched)==1
    cmd=dispatched[0]['args'][3]
    assert Path(cmd[1]).name=='confirmation_worker.py'
    experiment = dispatched[0]['args'][5]
    assert experiment.reference == result['experiment_snapshot']
    assert experiment.root != ws._HERE.parent
    assert 'CERTALPHA_HOLDOUT_TOKEN' not in experiment.env
    assert a['holdoutToken'] not in experiment.receipt.read_text(encoding='utf-8')
    job_path=setup.workdir/a['run_id']/'confirmation_job_v1.json'
    job=json.loads(job_path.read_text(encoding='utf-8'))
    assert job['contract_sha256']==a['contract_sha256'] and job['run_id']==a['run_id']
    assert runner.run_secrets[a['run_id']]==a['holdoutToken']
    for path in setup.workdir.rglob('*.json'):
        assert a['holdoutToken'] not in path.read_text(encoding='utf-8')
    assert dt.confirmation_entry(a['run_id'],registry_path=str(setup.registry))['hyp_id']==a['hyp_id']


def test_prescreen_budget_error_remains_a_structured_http_rejection(setup,monkeypatch):
    import urllib.request,urllib.error
    from http.server import ThreadingHTTPServer
    from scripts import workspace_server as ws
    monkeypatch.setattr(ws,'HISTORY_FILE',setup.root/'history.jsonl')
    setup.runner.start.side_effect=dt.GateBlocked('budget_exhausted','test budget')
    monkeypatch.setattr(ws.Handler,'runner',setup.runner)
    server=ThreadingHTTPServer(('127.0.0.1',0),ws.Handler)
    host='http://127.0.0.1:'+str(server.server_port)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        request=urllib.request.Request(host+'/api/workspace/runs',
            data=json.dumps({'kind':'prescreen','factor':{'expression':'rank(close)'}}).encode(),
            headers={'Content-Type':'application/json','Origin':host})
        with pytest.raises(urllib.error.HTTPError) as caught:urllib.request.urlopen(request)
        assert caught.value.code==409
        reply=json.load(caught.value)
        assert reply['worker_started'] is False and 'budget_exhausted' in reply['error']
    finally:server.shutdown();server.server_close();thread.join()
