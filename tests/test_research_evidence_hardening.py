import json
import socket
from dataclasses import replace

import pytest

from certalpha.full_pipeline_lookahead import audit_full_pipeline
from certalpha.replay_io_guard import deny_external_io
from certalpha.search_evidence_journal import SearchEvidenceJournal, inspect_journal
from certalpha.tsfresh_stability_search import StabilityRewardEvaluator, StabilityObjectiveGASearch
from test_temporal_replay_contract import panel, runner
from test_tsfresh_stability_search import _fixture


def test_extra_model_state_and_orders_are_compared():
    def bad(data, asof):
        snap = runner(data, asof)
        return replace(snap, stages={**snap.stages, 'model_state': {'coef': len(data)},
                                     'orders': [{'shares': len(data)}]})
    p = panel()
    report = audit_full_pipeline(bad, p, [p.index[25]])
    assert report['verdict'] == 'failed'
    assert {'model_state','orders'} <= set(report['violations'][0]['changed_stages'])


def test_missing_strict_training_stages_cannot_certify():
    p = panel()
    result = audit_full_pipeline(runner, p, [p.index[25]], strict_training_replay=True,
        require_temporal_contract=True, deny_external_io=True, check_future_perturbation=True)
    assert result['verdict'] == 'not_evaluated'
    assert result['end_to_end_no_lookahead_certified'] is False


def test_swallowed_external_read_still_fails(tmp_path):
    path = tmp_path/'hidden_cache.txt'
    path.write_text('future')
    with pytest.raises(PermissionError, match='caught by runner'):
        with deny_external_io():
            try:
                path.read_text()
            except PermissionError:
                pass
    assert path.read_text() == 'future'


def test_network_denied():
    with pytest.raises(PermissionError, match='DENIED'):
        with deny_external_io():
            socket.socket()


def test_future_mutation_and_signed_model_state_are_checked():
    def good(data, asof):
        snap = runner(data, asof)
        return replace(snap, stages={**snap.stages, 'model_state': {'coef': 1.},
            'preprocessing_state': {'mean': 1.}, 'hyperparameter_selection': {'alpha':10},
            'orders': [{'shares':1}]})
    p = panel()
    result = audit_full_pipeline(good, p, [p.index[25]], strict_training_replay=True,
        require_temporal_contract=True, deny_external_io=True, check_future_perturbation=True)
    assert result['verdict'] == 'passed'
    assert result['points'][0]['future_perturbation']['equal']
    assert result['end_to_end_no_lookahead_certified'] is False


def test_proposals_daily_grid_parentage_and_rejections(tmp_path):
    registry, folds = _fixture()
    journal = SearchEvidenceJournal(tmp_path/'search.jsonl', binding={'scope':'fixture'})
    search = StabilityObjectiveGASearch(StabilityRewardEvaluator(folds,registry),
        leaf_aliases=list(registry.alias_names), population=8, generations=2, seed=41, journal=journal)
    assert search._score('unknown_leaf') is None
    search.run()
    journal.close()
    report = inspect_journal(journal.path)
    assert report['pending_count'] == 0
    assert report['engineering_failure_count'] >= 1
    assert report['aligned_daily_ic_grid']
    assert any(r['parent_candidates'] for r in search.attempts)
    assert all(len(r['daily_ic']) == 6 for r in search.attempts if r['status']=='EVALUATED')
    assert report['statistical_inference'] == 'NOT_AUTHORIZED'
    with pytest.raises(FileExistsError):
        SearchEvidenceJournal(journal.path, binding={})


def test_crash_leaves_pending_proposal_and_no_fake_returns(tmp_path):
    j = SearchEvidenceJournal(tmp_path/'j.jsonl',binding={})
    j.append('PROPOSAL',{'candidate_id':'1','parent_candidates':[]})
    j.close()
    assert inspect_journal(j.path)['pending_count']==1
    rows=j.path.read_text().splitlines()
    item=json.loads(rows[-1]); item['payload']['candidate_id']='tampered'
    rows[-1]=json.dumps(item)
    j.path.write_text('\n'.join(rows))
    with pytest.raises(ValueError,match='chain'):
        inspect_journal(j.path)


def test_container_mounts_only_registered_bundle_and_requires_digest(tmp_path):
    import hashlib
    from certalpha.isolated_replay_worker import container_command
    bundle=tmp_path/'bundle'; bundle.mkdir()
    source=bundle/'worker.py'; source.write_text('print(1)')
    (bundle/'manifest.json').write_text(json.dumps({'files':{'worker.py':hashlib.sha256(source.read_bytes()).hexdigest()}}))
    args=dict(image='python@sha256:'+'a'*64,entrypoint='worker.py')
    cmd=container_command(bundle,tmp_path/'output',**args)
    assert '--network=none' in cmd and '--read-only' in cmd
    assert sum(x=='--mount' for x in cmd)==2
    (bundle/'hidden.parquet').write_bytes(b'future')
    with pytest.raises(ValueError,match='unregistered'):
        container_command(bundle,tmp_path/'output',**args)
    with pytest.raises(ValueError,match='digest'):
        container_command(bundle,tmp_path/'output',image='python:latest',entrypoint='worker.py')


def test_portfolio_plan_does_not_authorize_execution_and_binds_bytes(tmp_path,monkeypatch):
    import hashlib
    from datetime import datetime,timedelta,timezone
    from certalpha import portfolio_forward_plan as p
    from certalpha.evaluation_access import EvaluationAccessLedger
    from certalpha.evaluation_protocol import content_hash
    from certalpha.tsfresh_forward_contract import CONTRACT_ID
    model=tmp_path/'model'; model.mkdir()
    files={k:k.encode() for k in ['frozen_model_bundle.json','raw_preprocessing.parquet',
        'formula_preprocessing.parquet','candidate_shortlist.json']}
    for name,data in files.items(): (model/name).write_bytes(data)
    body={'contract_id':CONTRACT_ID,'one_shot':True,'current_result':'NOT_EVALUATED',
          'forward_interval':{'minimum_signal_dates':126}}
    for name,data in files.items():
        body[name.rsplit('.',1)[0]+'_sha256']=hashlib.sha256(data).hexdigest()
    body['contract_sha256']=content_hash(body)
    (model/'prospective_forward_contract.json').write_text(json.dumps(body))
    ledger=EvaluationAccessLedger(tmp_path/'access.sqlite',create=True)
    ledger.register(body['contract_sha256'],'bundle')
    monkeypatch.setattr(p,'get_protocol',lambda ref:{'stage':'portfolio','cost_model':{'commission':.001}})
    first=(datetime.now(timezone.utc)+timedelta(days=3)).date().isoformat()
    args=dict(root=tmp_path,first_signal_date=first,model_dir=model,protocol_ref='fixture@1',ledger_path=ledger.path)
    plan=tmp_path/'plan.json'
    p.register_plan(plan,**args)
    assert p.verify_plan(plan)['execution_authorized'] is False
    with pytest.raises(FileExistsError): p.register_plan(plan,**args)
    (model/'frozen_model_bundle.json').write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'): p.verify_plan(plan)


def test_training_script_cannot_reissue_original_forward_contract():
    import ast
    from pathlib import Path
    source=Path(__file__).resolve().parents[1]/'scripts/run_tsfresh_stability_search.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    strings={n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str)}
    assert 'prospective_forward_contract.json' not in strings
    assert 'NOT_REGISTERED_EXPLORATORY_PROPOSAL' in strings
