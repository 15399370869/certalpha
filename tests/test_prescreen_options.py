import copy
from types import SimpleNamespace
import pytest
from certalpha.prescreen_options import resolve_options, validate_selection, defaults
from certalpha.evaluation_protocol import (ProtocolRegistryError, bind_protocol, default_protocol_ref,
    content_hash, assert_protocol_binding, prescreen_thresholds_from_binding)
from certalpha.orchestrator import protocol_hash

def bound(selection):
    b = bind_protocol(default_protocol_ref('prescreen'), universe_id='hs300',
        universe_type='snapshot_padded', data_source='static',
        date_start='2020-01-01', date_end='2023-08-31')
    b['runtime']['prescreen_selection'] = selection
    b['binding_hash'] = content_hash({k:v for k,v in b.items() if k != 'binding_hash'})
    return b

def test_default_retains_registered_thresholds_and_protocol_identity():
    s = resolve_options()
    assert s['is_default_policy']
    th = prescreen_thresholds_from_binding(bound(s))
    assert th.min_abs_rankic == .02 and th.min_icir == .3
    assert th.min_coverage == .8 and th.max_turnover == 3
    assert protocol_hash(SimpleNamespace(evaluation_protocol_hash='a'*64)) == 'a'*16

def test_explore_changes_real_thresholds_without_mutating_registered_protocol():
    default = bound(resolve_options())
    b = bound(resolve_options({'preset':'explore', 'rationale':'弱信号探索'}))
    th = prescreen_thresholds_from_binding(b)
    assert (th.min_abs_rankic, th.min_icir, th.min_coverage) == (.01, .05, .8)
    assert b['protocol'] == default['protocol']
    assert b['binding_hash'] != default['binding_hash']
    assert b['runtime']['prescreen_selection']['formal_acceptance'] is False
    c = SimpleNamespace(evaluation_protocol_hash=b['protocol_hash'],
        prescreen_selection_hash=b['runtime']['prescreen_selection']['policy_hash'])
    assert protocol_hash(c) != b['protocol_hash'][:16]

def test_same_policy_different_reason_is_same_comparison_group_with_distinct_receipt():
    a = resolve_options({'preset':'explore','rationale':'first'})
    b = resolve_options({'preset':'explore','rationale':'second'})
    assert a['policy_hash'] == b['policy_hash']
    assert a['receipt_hash'] != b['receipt_hash']
    c = resolve_options({'preset':'custom','thresholds':a['thresholds'],'rationale':'same'})
    assert c['policy_hash'] == a['policy_hash']

@pytest.mark.parametrize('bad', [None, True, float('nan'), float('inf'), -.01, .3, '0.01'])
def test_invalid_values_rejected(bad):
    with pytest.raises(ValueError):
        resolve_options({'preset':'custom','rationale':'test',
                         'thresholds':{**defaults(), 'min_abs_rankic':bad}})

@pytest.mark.parametrize('raw', [[], {'preset':'fake'}, {'preset':'explore'},
    {'preset':'default','thresholds':defaults()}, {'preset':'custom','rationale':'x','thresholds':{}},
    {'preset':'default','min_valid_days':1}, {'preset':'default','trade_mask':False}])
def test_no_silent_fallback_or_data_gate_override(raw):
    with pytest.raises(ValueError): resolve_options(raw)

def test_forged_receipt_rejected_even_if_binding_hash_recomputed():
    s = resolve_options({'preset':'explore','rationale':'test'})
    s['thresholds']['min_coverage'] = 0
    with pytest.raises(ValueError): assert_protocol_binding(bound(s))

def test_formal_binding_rejects_prescreen_selection():
    from certalpha.evaluation_protocol import get_protocol, registry_hash
    p = get_protocol(default_protocol_ref('confirm'))
    b = bound(resolve_options())
    b.update(protocol_ref=default_protocol_ref('confirm'), protocol=p,
             protocol_hash=content_hash(p), stage='confirm', registry_hash=registry_hash())
    b['binding_hash'] = content_hash({k:v for k,v in b.items() if k != 'binding_hash'})
    with pytest.raises(ProtocolRegistryError, match='正式评价'): assert_protocol_binding(b)

def test_formal_api_rejects_selection_before_any_registration(tmp_path, monkeypatch):
    from scripts import workspace_server as ws
    monkeypatch.setattr(ws, 'WORKDIR', tmp_path)
    runner = ws.ResearchRunner()
    with pytest.raises(ValueError, match='正式确认'):
        runner.start('confirm', {'prescreen_options':{'preset':'explore','rationale':'test'}})
    assert list(tmp_path.iterdir()) == []

def test_custom_snapshot_validates():
    raw = {'preset':'custom', 'rationale':'measured plan', 'thresholds':{**defaults(),'min_icir':.12}}
    assert validate_selection(copy.deepcopy(resolve_options(raw))) == resolve_options(raw)

def test_selection_survives_export_and_history(tmp_path, monkeypatch):
    import json
    from scripts import workspace_server as ws
    from certalpha import _paths
    monkeypatch.setattr(ws, 'HISTORY_FILE', tmp_path/'history.jsonl')
    monkeypatch.setattr(_paths, 'RUNS_DIR', tmp_path/'runs')
    selection = resolve_options({'preset':'explore','rationale':'audit test'})
    rec = {'runId':'test_selection', 'kind':'prescreen','status':'rejected',
           'dateRange':{'start':'2022-01-01','end':'2023-08-31'},
           'factor':{'id':'x','name':'test','expression':'rank(close)','family':'price_volume'},
           'prescreen_selection':selection,'executionMode':'test','stdout':'','stderr':'',
           'exitCode':0,'startedAt':'2026-10-27T00:00:00Z','finishedAt':'2026-10-27T00:00:01Z',
           'result':{'evaluation_protocol':bound(selection),'protocol_hash':'test-policy','metrics':{}}}
    monkeypatch.setattr(ws, 'WORKDIR', tmp_path)
    runner = ws.ResearchRunner()
    runner._snapshot_report(rec, tmp_path)
    runner._append_history(rec)
    runner._append_history(rec)
    assert len((tmp_path/'history.jsonl').read_text(encoding='utf-8').splitlines()) == 1
    snap=json.loads((tmp_path/'report_snapshot.json').read_text(encoding='utf-8'))
    hist=json.loads((tmp_path/'history.jsonl').read_text(encoding='utf-8').splitlines()[-1])
    assert snap['prescreen_selection'] == hist['prescreen_selection'] == selection
    assert snap['evaluation_protocol'] == bound(selection)
    assert snap['protocol_hash'] == 'test-policy'
    assert snap['dateRange'] == hist['dateRange'] == rec['dateRange']
