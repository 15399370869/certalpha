from dataclasses import asdict, replace
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from certalpha.tsfresh_formula_dsl import build_feature_registry, compile_feature_registry
from certalpha.tsfresh_stability_search import StabilityRewardEvaluator, StabilitySearchError, StabilityObjectiveGASearch
from certalpha.tsfresh_stability_reward_v2 import (
    RewardWeightsV2, ProvenanceFold, StabilityRewardEvaluatorV2,
    daily_abs_rank_similarity, missing_provenance,
)


def fixture(sparse=False):
    rng=np.random.default_rng(76)
    registry=compile_feature_registry(build_feature_registry(['a','b','c']))
    folds=[]
    for k in range(3):
        idx=pd.RangeIndex(k*120,(k+1)*120)
        dates=pd.Series(np.repeat(pd.date_range(f'2021-0{k+1}-01',periods=4),30),index=idx)
        raw=pd.DataFrame(rng.normal(size=(120,3)),index=idx,columns=['a','b','c'])
        if sparse:
            raw.loc[idx[::4],'a']=np.nan
            raw.loc[idx[0],'a']=np.inf
        clean=raw.replace([np.inf,-np.inf],np.nan).fillna(0.)
        missing,filled=missing_provenance(raw,clean)
        refs=pd.DataFrame({'baseline::sum':clean.a+clean.b},index=idx)
        folds.append(ProvenanceFold(str(k),clean,clean.a+clean.b,dates,(),missing,filled,refs))
    weights=RewardWeightsV2(.5,.25,.001,.02,.85,.05,.05,.05)
    return registry,folds,weights


def evaluator(registry,folds,weights):
    return StabilityRewardEvaluatorV2(folds,registry,weights=weights,development_window=('2021-01-01','2021-03-31'))


def test_imputation_does_not_erase_original_missingness():
    reg,folds,w=fixture(True); alias=reg.name_aliases['a']
    old=StabilityRewardEvaluator(folds,reg).evaluate(alias)
    score=evaluator(reg,folds,w).evaluate(alias).to_dict()
    assert old.missing_share == score['formula_output_missing_share'] == 0
    assert score['data_sparsity_share'] == score['imputation_dependency_share'] == .25
    assert score['raw_formula_output_missing_share'] == .25
    assert score['penalties']['data_sparsity'] == .0125
    assert score['penalties']['imputation_dependency'] == .0125
    assert score['operation_instability_share'] == 0


def test_config_weight_changes_actual_reward_exactly():
    reg,folds,w=fixture(True); a=reg.name_aliases['a']
    first=evaluator(reg,folds,w).evaluate(a)
    new=RewardWeightsV2.from_config(asdict(w)|{'data_sparsity':.25})
    second=evaluator(reg,folds,new).evaluate(a)
    assert second.reward == pytest.approx(first.reward-.20*.25)
    assert first.diagnostics['weights_sha256'] != second.diagnostics['weights_sha256']


@pytest.mark.parametrize('patch',[
    {'data_sparsity':'0.05'},{'data_sparsity':True},{'data_sparsity':-1},
    {'fold_std':float('nan')},{'fold_std':float('inf')},
    {'redundancy_threshold':1.0},{'unknown':0.1},
])
def test_invalid_config_fails_closed(patch):
    _,_,w=fixture()
    with pytest.raises(StabilitySearchError): RewardWeightsV2.from_config(asdict(w)|patch)


def test_missing_weight_is_not_silently_defaulted():
    _,_,w=fixture(); cfg=asdict(w);cfg.pop('data_sparsity')
    with pytest.raises(StabilitySearchError): RewardWeightsV2.from_config(cfg)


@pytest.mark.parametrize('field',['raw_missing_mask','imputed_mask','reference_outputs'])
def test_provenance_and_library_are_required(field):
    reg,folds,w=fixture()
    folds[0]=replace(folds[0],**{field:None})
    with pytest.raises(StabilitySearchError): evaluator(reg,folds,w)


def test_falsified_imputation_mask_is_rejected():
    reg,folds,w=fixture(True)
    folds[0]=replace(folds[0],imputed_mask=folds[0].imputed_mask & False)
    with pytest.raises(StabilitySearchError,match='every missing'): evaluator(reg,folds,w)


def test_column_order_and_dates_are_checked():
    reg,folds,w=fixture()
    folds[0]=replace(folds[0],raw_missing_mask=folds[0].raw_missing_mask.iloc[:,::-1])
    with pytest.raises(StabilitySearchError,match='align'): evaluator(reg,folds,w)
    reg,folds,w=fixture()
    with pytest.raises(StabilitySearchError,match='outside'):
        StabilityRewardEvaluatorV2(folds,reg,weights=w,development_window=('2021-01-01','2021-02-01'))


def test_daily_sign_reversal_does_not_cancel_redundancy():
    x=pd.Series(np.tile(np.arange(12),2),dtype=float)
    ref=pd.DataFrame({'flip':np.r_[np.arange(12),-np.arange(12)]})
    dates=pd.Series(pd.to_datetime(['2021-01-01']*12+['2021-01-02']*12))
    score=daily_abs_rank_similarity(x,ref,dates)['flip']
    assert score['mean_abs_daily_rank_corr'] == pytest.approx(1)
    assert score['valid_days']==2


def test_baseline_duplicate_detected_even_when_not_equal_to_own_leaves():
    reg,folds,w=fixture(); a,b=reg.name_aliases['a'],reg.name_aliases['b']
    score=evaluator(reg,folds,w).evaluate(f'add({a},{b})').to_dict()
    assert score['max_reference_redundancy']==pytest.approx(1)
    assert score['max_leaf_redundancy'] < .95
    assert score['penalties']['redundancy']==pytest.approx(.02)


def test_selected_context_is_scored_and_versioned():
    reg,folds,w=fixture(); e=evaluator(reg,folds,w); a=reg.name_aliases['c']
    first=e.evaluate(a)
    e.set_selected([a]); second=e.evaluate(a)
    assert second.diagnostics['max_reference_redundancy']==pytest.approx(1)
    assert second.diagnostics['selected_reference_count']==1
    assert first.diagnostics['reference_pool_id'] != second.diagnostics['reference_pool_id']
    assert second.reward < first.reward
    e.set_selected([])
    assert e.evaluate(a).to_dict()==first.to_dict()


def test_unknown_reference_similarity_is_not_zero():
    reg,folds,w=fixture()
    folds=[replace(f,reference_outputs=f.reference_outputs*np.nan) for f in folds]
    with pytest.raises(StabilitySearchError,match='overlap'):
        evaluator(reg,folds,w).evaluate(reg.name_aliases['a'])


def test_operation_overflow_is_distinct_from_data_sparsity():
    reg,folds,w=fixture(); a=reg.name_aliases['a']
    for f in folds:
        f.validation_features.loc[f.validation_features.index[::10],'a']=1e200
    with np.errstate(over='ignore'):
        score=evaluator(reg,folds,w).evaluate(f'mul({a},{a})').to_dict()
    assert score['data_sparsity_share']==score['imputation_dependency_share']==0
    assert score['operation_instability_share']==pytest.approx(.1)
    assert score['penalties']['operation_instability']==pytest.approx(.005)


def test_ga_deterministic_under_fixed_reference_context():
    reg,folds,w=fixture(True)
    kwargs=dict(leaf_aliases=list(reg.alias_names),population=4,generations=1,seed=11,max_output=2)
    first=StabilityObjectiveGASearch(evaluator(reg,folds,w),**kwargs).run()
    second=StabilityObjectiveGASearch(evaluator(reg,folds,w),**kwargs).run()
    assert first==second
    assert first['proposal_attempt_count']==first['evaluated_attempt_count']+first['engineering_rejection_count']


def test_fold_preprocessing_uses_train_median_not_validation():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from run_tsfresh_stability_search import _fit_preprocessor,_transform_with_parameters
    train=pd.DataFrame({'a':[1.,2.,3.,4.]})
    _,params=_fit_preprocessor(train)
    validation=pd.DataFrame({'a':[np.nan,10000.]},index=[8,9])
    transformed=_transform_with_parameters(validation,params)
    raw,filled=missing_provenance(validation,transformed)
    assert transformed.loc[8,'a']==0
    assert raw.loc[8,'a'] and filled.loc[8,'a']


def test_v2_runner_loads_numeric_registered_weights():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from run_tsfresh_stability_search_v2 import load_protocol,DEFAULT_PROTOCOL
    cfg=load_protocol(DEFAULT_PROTOCOL)
    weights=RewardWeightsV2.from_config(cfg['reward']['weights'])
    assert asdict(weights)==cfg['reward']['weights']
    assert cfg['prospective_forward']['status']=='NOT_REGISTERED_WITH_THIS_EXPERIMENT'


def test_runner_end_to_end_keeps_provenance_and_does_not_register_forward(tmp_path, monkeypatch):
    import json
    import shutil
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_tsfresh_stability_search_v2 as runner
    project=tmp_path/'project';project.mkdir()
    cfg=runner.load_protocol(runner.DEFAULT_PROTOCOL)
    rng=np.random.default_rng(123)
    cal=pd.bdate_range('2020-01-01',periods=300)
    signals=cal[40:280:10]
    codes=[f'{i:06d}' for i in range(30)]
    close=pd.DataFrame(np.exp(np.cumsum(rng.normal(0,.02,(300,30)),axis=0)),index=cal,columns=codes)
    samples=pd.DataFrame({'asof':np.repeat(signals,30),'security_id':codes*len(signals)})
    features=pd.DataFrame(rng.normal(size=(len(samples),3)),columns=['a','b','c'])
    features.loc[features.index[::5],'a']=np.nan
    paths={'feature_matrix':'features.parquet','sample_map':'samples.parquet',
           'label_source':'close.parquet','feature_registry':'registry.json'}
    for key,frame in [('feature_matrix',features),('sample_map',samples),('label_source',close)]:
        frame.to_parquet(project/paths[key])
    (project/paths['feature_registry']).write_text(json.dumps(build_feature_registry(features.columns)),encoding='utf-8')
    cfg['development_inputs'].update(paths,expected_sample_count=len(samples),expected_feature_count=3,
         expected_asof_date_count=len(signals),date_range=[str(signals[0].date()),str(signals[-1].date())])
    cfg['ga'].update(population=4,generations=1,seeds=[11],per_seed_selected=2,final_formula_limit=2)
    cfg['frozen_models']['direct_features']=2
    cfg['diagnostics']['sparse_leaf_count']=1
    library=project/'accepted_factor_library';library.mkdir();(library/'index.json').write_text('{}')
    for name in ['scripts/run_tsfresh_stability_search_v2.py','scripts/run_tsfresh_stability_search.py',
                 'scripts/run_tsfresh_abcd_pilot.py','certalpha/tsfresh_stability_reward_v2.py',
                 'certalpha/tsfresh_stability_search.py','certalpha/tsfresh_formula_dsl.py',
                 'certalpha/accepted_factor_library.py','certalpha/evaluation_protocol.py']:
        dest=project/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(runner.ROOT/name,dest)
    protocol=project/'v2.json';protocol.write_text(json.dumps(cfg),encoding='utf-8')
    monkeypatch.setattr(runner,'ROOT',project)
    out=tmp_path/'experiment'
    assert runner.run(out,protocol)==0
    report=json.loads((out/'training_report.json').read_text(encoding='utf-8'))
    assert report['no_drift'] and not report['independent_effectiveness_claim']
    assert not (out/'prospective_forward_contract.json').exists()
    probes=json.loads((out/'sparse_leaf_diagnostics.json').read_text(encoding='utf-8'))
    assert probes[0]['v1']['missing_share']==0
    assert probes[0]['v2']['data_sparsity_share']>0
    assert pd.read_parquet(out/'inner_1/raw_missing_mask.parquet').any().any()
