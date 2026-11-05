from dataclasses import asdict, replace
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from certalpha.preprocessing import PreprocessingConfig, apply_preprocessing
from certalpha.factor_postprocess import replay_postprocessed_factor
from certalpha.multifactor_portfolio import CombinationError, combine_walk_forward
from test_multifactor_portfolio_constraints import data


def market():
    rng = np.random.default_rng(81)
    dates = pd.bdate_range('2020-01-01', periods=65)
    codes = pd.Index([str(x).zfill(6) for x in range(40)])
    industry = pd.DataFrame(np.tile(['A']*20+['B']*20, (65, 1)), index=dates, columns=codes)
    mv = pd.DataFrame(np.exp(rng.normal(20, 1, (65, 40))), index=dates, columns=codes)
    raw = np.log(mv)*2 + (industry=='B')*4 + rng.normal(size=(65, 40))
    panel = pd.concat({'close': raw, 'industry': industry, 'float_mv': mv,
                       'amount': mv/100, 'universe_member': mv>0}, axis=1)
    return raw, panel


def test_industry_size_residuals_are_orthogonal_and_missing_not_reference():
    raw, panel = market()
    panel.loc[panel.index[2], ('industry', '000000')] = None
    panel.loc[panel.index[3], ('float_mv', '000001')] = 0
    result, _, diag = apply_preprocessing(raw, panel, {'neutralization': 'industry_size'})
    assert pd.isna(result.iloc[2, 0]) and pd.isna(result.iloc[3, 1])
    assert result.T.groupby(panel['industry'].iloc[0]).mean().abs().to_numpy().max() < 1e-10
    assert result.corrwith(np.log(panel['float_mv'].where(panel['float_mv']>0)), axis=1).abs().max() < 1e-10
    assert sum(r['missing_industry'] for r in diag['days']) == 1


def test_small_industry_excluded_and_singular_design_not_certified():
    raw, panel = market(); panel[('industry', '000000')] = 'tiny'
    result, _, diag = apply_preprocessing(raw, panel, {'neutralization': 'industry'})
    assert result['000000'].isna().all()
    assert all(r['small_industry_excluded']==1 for r in diag['days'])
    panel['float_mv'] = 10.
    result, _, diag = apply_preprocessing(raw, panel, {'neutralization': 'industry_size'})
    assert result.isna().all().all() and diag['status']=='insufficient_evidence'


@pytest.mark.parametrize('method', ['raw', 'amount_proxy', 'industry', 'industry_size'])
def test_new_transforms_pass_prefix_and_preserve_nan(method):
    raw, panel = market(); panel.loc[panel.index[30], ('close', '000000')] = np.nan
    config = PreprocessingConfig(neutralization=method, winsorization='mad', standardize=True)
    cfg = SimpleNamespace(preprocessing=asdict(config), winsorize=False, neutralize_amount=False, seed=42)
    result, _, report = replay_postprocessed_factor(lambda p: p['close'], panel, cfg, [35, 50])
    assert report['verdict']=='passed', report['errors']
    assert pd.isna(result.iloc[30, 0])
    assert result.std(axis=1, ddof=0).dropna().sub(1).abs().max() < 1e-10


def test_no_label_argument_and_configuration_identity_changes():
    import inspect
    assert 'label' not in inspect.signature(apply_preprocessing).parameters
    from certalpha.orchestrator import OrchestratorConfig, Orchestrator, protocol_hash
    a = OrchestratorConfig(preprocessing={'neutralization':'industry'})
    b = replace(a, preprocessing={'neutralization':'industry_size'})
    assert protocol_hash(a) != protocol_hash(b)
    with pytest.raises(ValueError, match='registered/frozen'):
        Orchestrator(replace(a, evaluation_protocol_ref='frozen@1.0.0'))


@pytest.mark.parametrize('orthogonalization,weighting', [('none','equal'), ('sequential','equal'), ('symmetric','equal'), ('none','icir'), ('symmetric','max_icir')])
def test_combination_variants_use_only_mature_training(orthogonalization, weighting):
    f, y, active, p = data()
    p = replace(p, orthogonalization=orthogonalization, weighting=weighting)
    a, report = combine_walk_forward(f, y, active, start=y.index[50], protocol=p, directions={k:1 for k in f})
    changed = y.copy(); changed.iloc[70:] *= -20
    b, _ = combine_walk_forward({k:v.iloc[:74] for k,v in f.items()}, changed.iloc[:74], active.iloc[:74],
                              start=y.index[50], protocol=p, directions={k:1 for k in f})
    pd.testing.assert_frame_equal(a.iloc[:20], b.iloc[:20])
    if orthogonalization=='symmetric':
        assert all(r['condition_number'] < 1.00001 for r in report['refits'])
    assert all(max(r['factor_weights'].values()) <= p.max_factor_weight+1e-7 for r in report['refits'])


def test_symmetric_is_permutation_equivariant_and_duplicates_fail_closed():
    f, y, active, p = data(); p = replace(p, orthogonalization='symmetric', weighting='equal')
    a, _ = combine_walk_forward(f,y,active,start=y.index[50],protocol=p,directions={k:1 for k in f})
    rev = dict(reversed(list(f.items())))
    b, _ = combine_walk_forward(rev,y,active,start=y.index[50],protocol=p,directions={k:1 for k in rev})
    np.testing.assert_allclose(a,b,atol=1e-10)
    f['duplicate'] = f['0']
    with pytest.raises(CombinationError, match='ill-conditioned symmetric'):
        combine_walk_forward(f,y,active,start=y.index[50],protocol=p,directions={k:1 for k in f})


def test_delayed_label_receipt_is_excluded_from_training():
    f, y, active, p = data()
    receipts = pd.DataFrame({c: y.index+pd.Timedelta(days=3) for c in y.columns}, index=y.index)
    receipts.iloc[40:45] = pd.Timestamp('2030-01-01')
    _, report = combine_walk_forward(f,y,active,start=y.index[50],protocol=p,directions={k:1 for k in f},label_available_at=receipts)
    first = report['refits'][0]
    assert not set(map(str,y.index[40:45])) & set(first['training_sessions'])
    assert first['label_availability_basis']=='actual_receipts'


def test_unavailable_labels_may_stay_nan_without_becoming_zero():
    f, y, active, p = data()
    receipts = pd.DataFrame({c: y.index+pd.Timedelta(days=3) for c in y.columns}, index=y.index)
    receipts.iloc[40:45] = pd.Timestamp('2030-01-01')
    y.iloc[40:45] = np.nan
    _, report = combine_walk_forward(f,y,active,start=y.index[50],protocol=p,directions={k:1 for k in f},label_available_at=receipts)
    assert not set(map(str,y.index[40:45])) & set(report['refits'][0]['training_sessions'])
    assert 'label_arrival_sha256' in report


def test_pairwise_label_mask_keeps_trading_universe_and_is_prefix_causal():
    f, y, active, p = data()
    p = replace(p, label_missing_policy='pairwise_available')
    y.iloc[40:45, 0] = np.nan
    a, report = combine_walk_forward(f,y,active,start=y.index[50],protocol=p,directions={k:1 for k in f})
    assert np.isfinite(a['000001']).any()
    changed = y.copy(); changed.iloc[70:] *= -20
    b, _ = combine_walk_forward({k:v.iloc[:74] for k,v in f.items()}, changed.iloc[:74],active.iloc[:74],
                                start=y.index[50],protocol=p,directions={k:1 for k in f})
    pd.testing.assert_frame_equal(a.iloc[:20],b.iloc[:20])
    assert report['evaluation']['days'] > 0


def test_unknown_st_on_known_suspension_remains_missing_but_does_not_block():
    from certalpha.execution_data_quality import inspect_execution_panel
    from test_portfolio_execution_layer import _panel
    _, panel = _panel(n_days=5, n_stocks=12)
    day=panel.index[1]; code=panel['close'].columns[0]
    panel.loc[day, ('is_suspended',code)] = True
    panel.loc[day, ('is_st',code)] = np.nan
    assert not any(x['reason']=='unknown_is_st' for x in inspect_execution_panel(panel)['problems'])
    assert pd.isna(panel.loc[day, ('is_st',code)])
    panel.loc[day, ('is_suspended',code)] = False
    assert any(x['reason']=='unknown_is_st' for x in inspect_execution_panel(panel)['problems'])


def test_development_preprocessing_stops_before_confirmation_and_pool(tmp_path, monkeypatch):
    from certalpha.orchestrator import Orchestrator, OrchestratorConfig
    from certalpha.spec import FactorSpec
    import certalpha.orchestrator as module
    raw, panel = market()
    # This fixture makes only the prescreen gate deterministic. Production
    # certificate/pool calls must never be reached by the new development mode.
    monkeypatch.setattr(module, 'prescreen', lambda *a, **k: SimpleNamespace(
        passed=True, mean_rankic=.1, icir=.4, coverage=1., failures=[], icir_valid=False))
    cfg = OrchestratorConfig(workdir=str(tmp_path), preprocessing={'neutralization':'industry_size'}, use_global_trial_ledger=False)
    orch = Orchestrator(cfg)
    monkeypatch.setattr(orch.pool, 'try_admit', lambda *a, **k: pytest.fail('development entered certified pool'))
    spec = FactorSpec(factor_id='new_development_transform', hypothesis='fixture', expression='close', economic_rationale='fixture')
    result = orch.process(spec,panel,raw.shift(-5),lookahead_probe_dates=[35,50])
    assert result['status']=='development_screened'
    assert result['formal_acceptance'] is False and result['verdict']=='needs_revision'
    assert not (tmp_path/'pool.jsonl').exists()
