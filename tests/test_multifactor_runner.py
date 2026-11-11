from dataclasses import asdict
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from certalpha import dual_track, trial_ledger
from certalpha.multifactor_runner import run_manifest,run_family
from certalpha.multifactor_portfolio import CombinationProtocol,PortfolioConstraints,CombinationError
from certalpha.backtest_data_guard import BacktestDataGapError
from certalpha.spec import FactorSpec,LabelSpec


@pytest.fixture
def bundle(tmp_path,monkeypatch):
    from test_portfolio_execution_layer import _panel
    _,panel=_panel(n_days=90,n_stocks=12)
    rng=np.random.default_rng(12)
    panel['volume']=rng.integers(1000000,3000000,(90,12))
    panel['amount']=panel['close'].to_numpy(float)*panel['volume'].to_numpy(float)
    dates,codes=panel.index,panel['close'].columns
    y=(panel['close'].rank(axis=1,pct=True)+panel['volume'].rank(axis=1,pct=True))*.01+rng.normal(0,.001,(90,12))
    benchmark=pd.DataFrame(1/12,index=dates,columns=codes)
    industry=pd.DataFrame('industry',index=dates,columns=codes)
    style=pd.DataFrame(0.,index=dates,columns=codes)
    for name,frame in [('panel',panel),('labels',y),('benchmark',benchmark),('industries',industry),('size',style)]:
        frame.to_parquet(tmp_path/(name+'.parquet'))
    (tmp_path/'calendar.json').write_text(json.dumps(dates.strftime('%Y-%m-%d').tolist()),encoding='utf8')
    (tmp_path/'actions.json').write_text('[]',encoding='utf8')
    specs=[]
    for expr in ('close','volume'):
        spec=FactorSpec(expr,'fixture','fixture',expr,label=LabelSpec(horizon=3),lookahead_checked=True,verdict='passed',hyp_id='fixture-'+expr,contract_sha256='a'*64)
        specs.append({'spec_json':spec.to_json(),'ic_series':{}})
    (tmp_path/'pool.jsonl').write_text('\n'.join(json.dumps(v) for v in specs),encoding='utf8')
    registry=tmp_path/'hyp.jsonl'
    dual_track.register_hypothesis({'title':'fixture','hypothesis':'fixture','exploration_budget':{'max_trials':2},'viewed_windows':['fixture']},
                                    track='exploratory',hyp_id='combo',registry_path=str(registry))
    # Historical certification is tested independently; this integration fixture
    # isolates the new pipeline from the external evidence registry.
    monkeypatch.setattr(dual_track,'frozen_contract',lambda hyp_id,*a,**kw:{'expression':hyp_id.removeprefix('fixture-')})
    monkeypatch.setattr(dual_track,'promotion_gate',lambda **kw:(True,'fixture_only'))
    # A separate audit test checks published confirmation receipts. This
    # synthetic market integration does not manufacture a real certificate.
    monkeypatch.setattr('certalpha.multifactor_runner._require_completed_certificate',lambda *a:'b'*64)
    monkeypatch.setattr(trial_ledger,'LOCKS_DIR',str(tmp_path/'locks'))
    monkeypatch.setattr(trial_ledger,'TRIAL_LEDGER_FILE',str(tmp_path/'locks/ledger.json'))
    monkeypatch.setattr(trial_ledger,'TRIAL_EVENTS_FILE',str(tmp_path/'locks/events.jsonl'))
    m={'scope':{'universe':'fixture','data_version':'fixture-v1','label':'fixture_h3','costs':'registry','research_family_id':'fixture'},
       'inputs':{**{k:k+'.parquet' for k in ('panel','labels','benchmark','industries')},
                 'style:size':'size.parquet','calendar':'calendar.json','pool':'pool.jsonl','actions':'actions.json',
                 'registry':os.environ['CERTALPHA_EVAL_PROTOCOL_REGISTRY']},
       'factor_ids':['close','volume'],'directions':{'close':1,'volume':1},'start':str(dates[50].date()),'feature_start':str(dates[0].date()),
       'combination':asdict(CombinationProtocol(min_train=30,lookback=40,horizon=3,min_factors=2,max_factor_weight=.7,max_factor_change=1.,weighting='equal',residual_ic_min=0.)),
       'constraints':asdict(PortfolioConstraints(max_weight=.5,max_active_weight=.5,tracking_error=1,industry_deviation=1,style_deviation=1,turnover=1)),
       'risk':{'min_history':30,'lookback':40,'alpha_scale':.001},'execution':{'capital_cny':1000000},'hyp_id':'combo','hyp_registry':'hyp.jsonl'}
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(m),encoding='utf8')
    return manifest,m


def test_full_pipeline_registers_consumes_budget_and_reconciles_fills(bundle):
    manifest,m=bundle; out=manifest.parent/'run'
    result=run_manifest(manifest,out)
    assert result['status']=='COMPUTED' and result['certified'] is False
    assert result['execution']['portfolio']['actual_fill_count']>0
    assert len(result['monitor']['days'])==39
    assert (out/'trial.json').exists() and (out/'registration.json').exists()
    with pytest.raises(FileExistsError):run_manifest(manifest,out)
    events=dual_track._load_events(manifest.parent/'hyp.jsonl')
    assert sum(e['kind']=='exploration_trial' for e in events)==1


def test_missing_trading_day_aborts_and_logs_without_partial_success(bundle):
    manifest,m=bundle; path=manifest.parent/'calendar.json'
    dates=json.loads(path.read_text()); dates.insert(2,'2022-01-05T12:00:00')
    path.write_text(json.dumps(dates),encoding='utf8')
    out=manifest.parent/'bad'
    with pytest.raises(BacktestDataGapError,match='日历'):run_manifest(manifest,out)
    error=json.loads((out/'error.json').read_text(encoding='utf8'))
    assert error['evaluated'] is False and error['metrics']=={}
    assert not (out/'result.json').exists() and (out/'error.log').exists()


def test_certificate_gate_denial_is_not_replaced_with_research_pass(bundle,monkeypatch):
    manifest,m=bundle
    monkeypatch.setattr(dual_track,'promotion_gate',lambda **kw:(False,'confirm_gate:no_entry'))
    with pytest.raises(CombinationError,match='certificate binding'):run_manifest(manifest,manifest.parent/'denied')


def test_family_refuses_different_data_bytes_before_running(bundle):
    manifest,m=bundle
    base=json.loads(json.dumps(m)); base['factor_ids']=['close'];base['directions']={'close':1}
    base['inputs']['labels']='other.parquet'
    labels=pd.read_parquet(manifest.parent/'labels.parquet');labels.iloc[0,0]+=1
    labels.to_parquet(manifest.parent/'other.parquet')
    (manifest.parent/'base.json').write_text(json.dumps(base),encoding='utf8')
    family={'cases':{'candidate':'manifest.json','baseline':'base.json'},'max_rank_ic_drop':.01,'max_net_return_drop':.02}
    path=manifest.parent/'family.json';path.write_text(json.dumps(family),encoding='utf8')
    with pytest.raises(CombinationError,match='input bytes differ'):run_family(path,manifest.parent/'family')
    assert (manifest.parent/'family/error.json').exists()
    assert not (manifest.parent/'family/family_registration.json').exists()


def test_family_reports_parameter_cliff_without_selecting_best(bundle,monkeypatch):
    import certalpha.multifactor_runner as runner
    manifest,m=bundle
    base=json.loads(json.dumps(m));base['factor_ids']=['close'];base['directions']={'close':1}
    neighbor=json.loads(json.dumps(m));neighbor['constraints']['risk_aversion']=2
    for name,conf in [('base',base),('neighbor',neighbor)]:
        (manifest.parent/(name+'.json')).write_text(json.dumps(conf),encoding='utf8')
    family={'cases':{'baseline':'base.json','candidate':'manifest.json','neighbor_risk':'neighbor.json'},'max_rank_ic_drop':.01,'max_net_return_drop':.02}
    path=manifest.parent/'family.json';path.write_text(json.dumps(family),encoding='utf8')
    def fake_run(source,output):
        value={'baseline':.03,'candidate':.08,'neighbor_risk':.01}[Path(output).name]
        return {'research':{'evaluation':{'rank_ic':value,'windows':[{'start':'a','end':'b','rank_ic':value}]}},
                'execution':{'summary':{'net_return':value,'turnover':.2},'portfolio':{'net':{'max_drawdown':.1}}},
                'elapsed_seconds':1.,'monitor':{'breach_days':0}}
    monkeypatch.setattr(runner,'run_manifest',fake_run)
    result=run_family(path,manifest.parent/'family')
    assert 'parameter_cliff:neighbor_risk' in result['veto_reasons']
    assert result['comparisons']['baseline']['candidate_minus_case']['rank_ic']==pytest.approx(.05)
    assert result['certified'] is False and result['research_checks_passed'] is False


def test_missing_input_file_leaves_failure_log(bundle):
    manifest,m=bundle;m['inputs']['labels']='missing.parquet'
    manifest.write_text(json.dumps(m),encoding='utf8')
    output=manifest.parent/'missing'
    with pytest.raises(FileNotFoundError):run_manifest(manifest,output)
    assert 'missing.parquet' in (output/'error.log').read_text(encoding='utf8')
    assert not (output/'result.json').exists()


def test_actual_exposure_breach_is_detected(bundle):
    from certalpha.multifactor_runner import RiskAllocator
    manifest,m=bundle;panel=pd.read_parquet(manifest.parent/'panel.parquet')
    codes=panel['close'].columns;dates=panel.index
    allocator=RiskAllocator(panel['close'].astype(float).pct_change(fill_method=None),
                pd.read_parquet(manifest.parent/'benchmark.parquet'),pd.read_parquet(manifest.parent/'industries.parquet'),
                {'size':pd.read_parquet(manifest.parent/'size.parquet')},PortfolioConstraints(max_weight=.2),min_history=30)
    day=str(dates[60].date())
    journal={'days':[{'exec_date':day,'positions_end':{codes[0]:10000},'cash_row':{'end_cents':0}}],
             'valuation_prices':{day:{codes[0]:1000}}}
    monitor=allocator.monitor(journal)
    assert monitor['breach_days']==1
    assert any(v['constraint']=='max_weight' for v in monitor['days'][0]['breaches'])


def execution_family_fixture(bundle):
    manifest,m=bundle
    dual_track.register_hypothesis({'title':'execution fixture','hypothesis':'fixture',
        'exploration_budget':{'max_trials':8},'viewed_windows':['fixture']},track='exploratory',
        hyp_id='execution-combo',registry_path=str(manifest.parent/'hyp.jsonl'))
    m['hyp_id']='execution-combo'
    from scripts.build_multifactor_execution_forecasts import build_forecasts
    panel=pd.read_parquet(manifest.parent/'panel.parquet')
    forecasts,_=build_forecasts(panel,capital_cny=1_000_000.,participation_rate=.05,
                                linear_cost_bps=10.,impact_bps_at_capacity=10.)
    for key,frame in forecasts.items():
        filename=key.split(':',1)[1]+'.parquet'
        frame.to_parquet(manifest.parent/filename)
        m['inputs'][key]=filename
    cases={}
    for name,mode in [('baseline','baseline'),('order_reverse','baseline'),('constraints','constraints'),('costs','costs')]:
        conf=json.loads(json.dumps(m))
        conf['risk']['execution_mode']=mode
        if name=='order_reverse': conf['factor_ids']=list(reversed(conf['factor_ids']))
        filename=name+'.json'
        (manifest.parent/filename).write_text(json.dumps(conf),encoding='utf8')
        cases[name]=filename
    path=manifest.parent/'execution_family.json'
    path.write_text(json.dumps({'mode':'execution_v1','cases':cases}),encoding='utf8')
    return path


def test_execution_family_runs_real_entry_and_reconciles_targets(bundle):
    path=execution_family_fixture(bundle)
    result=run_family(path,path.parent/'execution_results')
    assert set(result['metrics'])=={'baseline','order_reverse','constraints','costs'},result['failures']
    assert result['status']=='COMPUTED'
    assert result['order_dispersion_complete']
    assert isinstance(result['order_original_loading_differences']['order_reverse'],list)
    assert all(row['target_weight_l1']>=0 for row in result['order_target_weight_differences']['order_reverse'])
    assert result['comparisons']['costs']['reference']=='constraints'
    assert all(v['mean_target_actual_l1'] is not None for v in result['metrics'].values())
    assert result['certified'] is False


def test_execution_family_rejects_changed_settings_before_trials(bundle):
    path=execution_family_fixture(bundle)
    source=path.parent/'costs.json'
    conf=json.loads(source.read_text());conf['constraints']['tracking_error']=.9
    source.write_text(json.dumps(conf),encoding='utf8')
    with pytest.raises(CombinationError,match='changed frozen'):
        run_family(path,path.parent/'rejected_family')
    assert not (path.parent/'rejected_family/family_registration.json').exists()


def test_forecasts_future_rows_cannot_change_earlier_allocation():
    from certalpha.multifactor_runner import RiskAllocator
    dates=pd.date_range('2024-01-01',periods=10)
    codes=pd.Index([str(i) for i in range(10)])
    returns=pd.DataFrame(np.random.default_rng(1).normal(0,.01,(10,10)),index=dates,columns=codes)
    bench=returns*0+.1
    ind=pd.DataFrame('sector',index=dates,columns=codes)
    style=returns*0
    forecasts={name:returns*0+1 for name in ('buy_capacity','sell_capacity')}
    settings=PortfolioConstraints(max_weight=.3,max_active_weight=.2,tracking_error=1,industry_deviation=1,style_deviation=1,turnover=1)
    def allocate(frames):
        allocator=RiskAllocator(returns,bench,ind,{'size':style},settings,lookback=5,min_history=3,
                                execution_forecasts=frames,execution_mode='constraints')
        return allocator(date=dates[5],scores=returns.iloc[5],previous=bench.iloc[5].to_dict(),eligible=set(codes),initial=False)[0]
    before=allocate(forecasts)
    changed={k:v.copy() for k,v in forecasts.items()}
    for frame in changed.values():frame.iloc[6:]=0
    assert allocate(changed)==before


def test_execution_family_rejects_repeated_order(bundle):
    path=execution_family_fixture(bundle)
    family=json.loads(path.read_text())
    family['cases']['order_duplicate']=family['cases']['order_reverse']
    path.write_text(json.dumps(family),encoding='utf8')
    with pytest.raises(CombinationError,match='duplicate factor order'):
        run_family(path,path.parent/'duplicates')
    assert not (path.parent/'duplicates/family_registration.json').exists()


def test_execution_family_preserves_failed_order_without_dispersion(bundle,monkeypatch):
    import certalpha.multifactor_execution_family as family_module
    path=execution_family_fixture(bundle)
    original=family_module.run_manifest
    def fail_one(source,output):
        if Path(source).stem=='order_reverse':
            raise CombinationError('optimizer','fixture infeasible',failure_kind='tracking_error_infeasible')
        return original(source,output)
    monkeypatch.setattr(family_module,'run_manifest',fail_one)
    report=run_family(path,path.parent/'failed_order')
    assert report['status']=='FAILED'
    assert report['order_dispersion'] is None
    assert report['order_dispersion_complete'] is False
    assert report['case_failure_rate']==.25
    assert report['failures']['order_reverse']['details']['failure_kind']=='tracking_error_infeasible'
    assert 'case_failures' in report['readiness']['reasons']
