import json,platform
import pytest
from scripts import run_frozen_multifactor_activity as runner

@pytest.fixture
def bound(tmp_path,monkeypatch):
    (tmp_path/'input.csv').write_text('date,value\n2020-01-01,1\n',encoding='utf-8')
    code={'files':{},'sha256':'test-code'}
    monkeypatch.setattr(runner,'code_inventory',lambda root:code)
    monkeypatch.setattr(runner,'versions',lambda:{'numpy':'test-version'})
    c={'implementation':code,'dependencies':runner.versions(),'python_version':platform.python_version(),
       'inputs':{'input.csv':runner.sha(tmp_path/'input.csv')}}
    (tmp_path/'contract.json').write_text(json.dumps(c),encoding='utf-8')
    return tmp_path,runner.sha(tmp_path/'contract.json')

def test_repeatable_preflight_never_claims_execution(bound):
    root,digest=bound
    assert runner.check(root,digest)==runner.check(root,digest)
    assert not (root/'results').exists()

def test_corrupt_input_is_rejected_before_access_receipt(bound):
    root,digest=bound;(root/'input.csv').write_text('changed',encoding='utf-8')
    with pytest.raises(ValueError,match='input drift'):runner.check(root,digest)
    assert not (root/'results').exists()

def test_explicit_contract_digest_is_required(bound):
    root,digest=bound
    with pytest.raises(ValueError,match='hash mismatch'):runner.check(root,None)

def test_environment_and_implementation_drift_fail_closed(bound,monkeypatch):
    root,digest=bound
    monkeypatch.setattr(runner,'versions',lambda:{'numpy':'other'})
    with pytest.raises(ValueError,match='Environment'):runner.check(root,digest)
    monkeypatch.setattr(runner,'code_inventory',lambda root:{'changed':True})
    with pytest.raises(ValueError,match='implementation'):runner.check(root,digest)
