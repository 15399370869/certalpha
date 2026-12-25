import hashlib
import json

import pytest

from certalpha import portfolio_forward_plan as plan
from certalpha.evaluation_protocol import content_hash


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    source = tmp_path / 'certalpha/main.py'
    source.parent.mkdir()
    source.write_text('version = 1', encoding='utf8')
    body = {'input_files_sha256': {str(source): hashlib.sha256(source.read_bytes()).hexdigest()},
            'protocol_ref': 'test@1', 'protocol_snapshot': {'version': 1},
            'first_signal_date': '2026-10-27', 'minimum_signal_dates': 126,
            'label_horizon_sessions': 5, 'execution_blockers': ['worker not certified']}
    body['sha256'] = content_hash(body)
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(body), encoding='utf8')
    monkeypatch.setattr(plan, 'get_protocol', lambda _: {'version': 1})
    return path


def test_new_module_invalidates_freeze_without_modifying_old_file(frozen):
    (frozen.parent / 'certalpha/new_module.py').write_text('version = 2', encoding='utf8')
    audit = plan.inspect_plan_readiness(frozen, asof='2026-10-29')
    assert audit['code_or_model_drift'] == []
    assert len(audit['added_source_files']) == 1
    assert audit['requires_new_registration'] is True
    with pytest.raises(ValueError, match='inventory changed'):
        plan.verify_plan(frozen)


def test_protocol_drift_blocks_readiness_even_when_python_unchanged(frozen, monkeypatch):
    monkeypatch.setattr(plan, 'get_protocol', lambda _: {'version': 2})
    audit = plan.inspect_plan_readiness(frozen)
    assert audit['protocol_drift'] and audit['requires_new_registration']
    assert not audit['labels_accessed'] and not audit['execution_authorized']


def test_calendar_cannot_count_intraday_entries_as_two_sessions(frozen):
    with pytest.raises(ValueError, match='local dates'):
        plan.inspect_plan_readiness(frozen, verified_sessions=['2026-10-27 09:30', '2026-10-27 15:00'])


def test_missing_calendar_is_unknown_not_mature(frozen):
    audit = plan.inspect_plan_readiness(frozen)
    assert audit['calendar_mature'] is None and audit['calendar_sessions_elapsed'] is None
    assert not audit['requires_new_registration']
    assert audit['status'] == 'BLOCKED'
