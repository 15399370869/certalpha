import json
from pathlib import Path
import pytest
from certalpha import portfolio_pair_worker as worker
from certalpha.evaluation_access import EvaluationAccessLedger, EvaluationAccessError
from test_portfolio_execution_layer import _panel


@pytest.fixture
def registered(tmp_path):
    scores,panel=_panel(n_days=12,n_stocks=2)
    paths={k:tmp_path/(k+'.parquet') for k in ('candidate','baseline','panel')}
    scores.to_parquet(paths['candidate']);(-scores).to_parquet(paths['baseline']);panel.to_parquet(paths['panel'])
    paths['actions']=tmp_path/'actions.json';paths['actions'].write_text('[]',encoding='utf8')
    paths['registry']=Path(__file__).resolve().parents[1]/'profiles/pku_certalpha/evaluation_protocol_registry_v1.json'
    ledger=tmp_path/'central.sqlite3';EvaluationAccessLedger(ledger,create=True)
    folder=tmp_path/'run'
    manifest=worker.register_pair(folder,input_paths=paths,execution={'top_n':1},ledger_path=ledger)
    return folder,manifest,ledger


def test_once_seals_both_accounts_and_does_not_recompute(registered,monkeypatch):
    folder,m,path=registered
    result=worker.execute_pair(folder)
    assert EvaluationAccessLedger(path).state(m['sha256'])['state']=='SEALED'
    assert result['formal_evaluation_authorized'] is False
    journals=result['result']['journals']
    assert journals['candidate']['initial_cash_cents']==journals['baseline']['initial_cash_cents']
    monkeypatch.setattr(worker,'run_portfolio_execution',lambda *a,**kw:pytest.fail('sealed execution repeated'))
    assert worker.execute_pair(folder)==result


def test_failed_pair_retained_and_exact_input_recovery(registered,monkeypatch):
    folder,m,path=registered
    original=worker.run_portfolio_execution
    monkeypatch.setattr(worker,'run_portfolio_execution',lambda *a,**k:(_ for _ in ()).throw(RuntimeError('simulated crash')))
    with pytest.raises(RuntimeError,match='simulated crash'):worker.execute_pair(folder)
    assert EvaluationAccessLedger(path).state(m['sha256'])['state']=='TECHNICAL_FAILED'
    monkeypatch.setattr(worker,'run_portfolio_execution',original)
    with pytest.raises(EvaluationAccessError,match='recovery'):worker.execute_pair(folder)
    result=worker.execute_pair(folder,recover=True)
    assert result['result']['comparison']['n_sessions']==11


def test_changed_input_cannot_use_recovery_to_replace_experiment(registered):
    folder,m,path=registered
    Path(m['input_paths']['actions']).write_text('[{}]',encoding='utf8')
    with pytest.raises(ValueError,match='bound input changed'):worker.execute_pair(folder,recover=True)
    assert EvaluationAccessLedger(path).state(m['sha256'])['state']=='READY'


def test_checkpoint_tamper_rejected(registered):
    folder,m,path=registered
    worker.execute_pair(folder)
    result=json.loads((folder/'result.json').read_text(encoding='utf8'))
    result['result']['comparison']['delta_u']=10
    (folder/'result.json').write_text(json.dumps(result),encoding='utf8')
    with pytest.raises(ValueError,match='checkpoint modified'):worker.execute_pair(folder)
