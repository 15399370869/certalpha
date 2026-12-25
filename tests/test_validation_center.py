import json
from copy import deepcopy

import pytest

from certalpha import validation_center as center
from certalpha.confirmation_runtime import seal_result_exclusive


@pytest.fixture
def sample(tmp_path):
    work = tmp_path / 'certalpha_runs/workspace'
    path = work / 'pre' / 'report_snapshot.json'
    path.parent.mkdir(parents=True)
    row = dict(runId='pre', kind='prescreen', status='success', protocol_hash='p',
               factor=dict(id='alpha', expression='rank(close)', data_source='csmar', universe='hs300'))
    snap = dict(row, data=dict(start='2022-01-01', end='2023-08-31'), metrics=dict(rankic=0.0))
    del snap['protocol_hash']
    snap['fingerprints'] = {'protocol': 'p'}
    path.write_text(json.dumps(snap), encoding='utf8')
    return row, work, path


def test_legacy_report_and_source_change(sample, tmp_path):
    row, work, path = sample
    others = [dict(row, demo=True), dict(row, evaluation_only=True), dict(row, evaluated=False),
              dict(row, status='failed'), dict(row, kind='confirm', runId='same_formula')]
    report = center.build_center([row, *others], [], repo_root=tmp_path, workdir=work)
    item, = report['records']
    assert item['level'] == 1 and item['rankic'] == 0
    assert not item['related'][0]['verified']
    draft = item['draft']
    assert draft['expected_sign'] is None and draft['run_id'] is None
    assert 'holdout_authorization' not in draft
    draft['execution'].update(start_date='2022-01-01', end_date='2024-12-31')
    center.verify_source(draft, work)
    with pytest.raises(ValueError):
        center.verify_source(dict(draft, expression='rank(open)'), work)
    path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError):
        center.verify_source(draft, work)


@pytest.mark.parametrize('sign', [-1, 1])
def test_explicit_direction_cannot_be_flipped(sample, sign):
    from certalpha.trading_design import chat_parameters
    row, work, path = sample
    snap = json.loads(path.read_bytes())
    snap['factor']['params'] = chat_parameters(sign)
    path.write_text(json.dumps(snap), encoding='utf8')
    snap, digest = center.forward.source(work, 'pre')
    contract = center.draft(snap, center.source_identity(snap, digest))
    assert contract['expected_sign'] == sign
    assert center.development_checks(snap)['design']['selection']['top_n'] == 30
    contract['execution'].update(start_date='2022-01-01', end_date='2024-12-31')
    center.verify_source(contract, work)
    with pytest.raises(ValueError, match='方向'):
        center.verify_source(dict(contract, expected_sign=-sign), work)
    with pytest.raises(ValueError, match='方向'):
        center.explicit_sign(dict(snap['factor'], expected_sign=-sign))


def test_window_and_missing_source(sample, tmp_path):
    row, work, path = sample
    periods = [('2023-08-08', '2024-12-31')]
    result = center.window_check(dict(start='2022-01-01', end='2023-08-31'), periods)
    assert result['overlaps'] == [['2023-08-08','2023-08-31']]
    assert not result['reaches_confirmation']
    assert center.window_check({}, periods)['status'] == 'unknown'
    snap = json.loads(path.read_bytes())
    snap['data']['end'] = center.DEFAULT_HOLDOUT_START
    path.write_text(json.dumps(snap), encoding='utf8')
    item, = center.build_center([row], [], repo_root=tmp_path, workdir=work)['records']
    assert 'draft' not in item
    path.write_text('{}', encoding='utf8')
    item, = center.build_center([row], [], repo_root=tmp_path, workdir=work)['records']
    assert item['level'] == 0 and 'draft' not in item


def test_only_matching_published_receipt_can_promote(sample, tmp_path, monkeypatch):
    row, work, _ = sample
    item, = center.build_center([row], [], repo_root=tmp_path, workdir=work)['records']
    contract = deepcopy(item['draft'])
    contract['execution'].update(start_date='2022-01-01',end_date='2025-01-01')
    contract['run_id'] = 'confirm'
    keys = dict(hyp_id='hyp', contract_sha256=center.dual_track.contract_sha256(contract))
    dest = work / 'confirm'
    dest.mkdir()
    result = dict(status='success', evaluated=True, execution_state='succeeded',
                  selection_audit=dict(verdict='passed'), metrics=dict(holdout_passed=True))
    _, digest = seal_result_exclusive(dest, dict(schema='certalpha-confirmation-result-v1', track='confirm',
        run_id='confirm', read_only=True, child_returncode=0, result=result, **keys))
    entry = dict(row, kind='confirm', runId='confirm', sealed_result_sha256=digest, **keys)
    event = dict(kind='result_published', run_id='confirm', status='success', result_sha256=digest, **keys)
    monkeypatch.setattr(center.dual_track, 'frozen_contract', lambda *a, **kw: contract)
    monkeypatch.setattr(center.dual_track, 'confirmation_entry', lambda *a, **kw: keys)
    monkeypatch.setattr(center.dual_track, '_load_events', lambda *a: [event])
    monkeypatch.setattr(center, 'strict_contract_issues', lambda c: [])
    assert center.published(entry, tmp_path, work, item['ref'])
    assert not center.published(entry, tmp_path, work, dict(item['ref'], run_id='other'))
    event['result_sha256'] = '0'*64
    assert not center.published(entry, tmp_path, work, item['ref'])


def test_inconsistent_benchmark_is_withheld(tmp_path):
    folder = tmp_path / 'certalpha_runs/route_benchmark'
    folder.mkdir(parents=True)
    from certalpha.route_benchmark_report import ROUTES, build_summary
    raw = json.dumps({route:[dict(factor_id=prefix+'_00', status='generation_failed', pre_passed=None)]
                      for route,prefix in ROUTES.items()}).encode()
    meta = build_summary(raw, dict(budget_per_route=1, generated_at='test', note='', profile='dev', llm_mode='test'))
    (folder/'benchmark_details.json').write_bytes(raw)
    path = folder/'benchmark_summary.json'
    path.write_text(json.dumps(meta), encoding='utf8')
    assert center.benchmark(tmp_path)['stats']['llm']['n_attempts'] == 1
    meta['stats']['llm']['passed'] = 1
    path.write_text(json.dumps(meta), encoding='utf8')
    assert center.benchmark(tmp_path) is None


def test_unverified_net_and_repeated_missing_population():
    missing = dict(status='insufficient', reason="'candidate_ids'")
    checks = center.development_checks(dict(metrics={'portfolio_net_return': 0.99},
                                            statistical_report={'dsr': missing, 'pbo': missing}))
    assert 'net' not in checks
    assert checks['gaps'][0]['tests'] == ['DSR', 'PBO']
    assert '候选编号' in checks['gaps'][0]['reason']
