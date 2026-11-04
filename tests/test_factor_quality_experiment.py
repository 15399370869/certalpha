from dataclasses import asdict
import json
from pathlib import Path
import pandas as pd
import pytest
from certalpha import dual_track, trial_ledger
from certalpha.factor_quality_experiment import run_experiment
from certalpha.preprocessing import PreprocessingConfig
from certalpha.multifactor_portfolio import CombinationProtocol
from certalpha.evaluation_protocol import DEFAULT_REGISTRY_PATH


def test_end_to_end_freezes_attempts_and_uses_common_ledger(tmp_path, monkeypatch):
    from test_portfolio_execution_layer import _panel
    _, panel = _panel(n_days=90, n_stocks=12)
    reference = panel['close'].shift(1).fillna(panel['open']).astype(float)
    panel = pd.concat([panel, pd.concat({'opening_reference_price':reference,
                       'price_limit_up':(reference*1.1).round(2),
                       'price_limit_down':(reference*.9).round(2)},axis=1)],axis=1)
    dates = panel.index; codes = panel['close'].columns
    features = pd.concat([panel, pd.concat({
        'industry': pd.DataFrame('I', index=dates, columns=codes),
        'float_mv': panel['close']*1000000}, axis=1)], axis=1)
    features.to_parquet(tmp_path/'features.parquet'); panel.to_parquet(tmp_path/'execution.parquet')
    (tmp_path/'actions.json').write_text('[]',encoding='utf8')
    registry = tmp_path/'hypotheses.jsonl'
    dual_track.register_hypothesis({'title':'fixture','hypothesis':'fixture',
        'exploration_budget':{'max_trials':2},'viewed_windows':['fixture']},
        track='exploratory',hyp_id='fixture',registry_path=str(registry))
    monkeypatch.setattr(trial_ledger,'LOCKS_DIR',str(tmp_path/'locks'))
    monkeypatch.setattr(trial_ledger,'TRIAL_LEDGER_FILE',str(tmp_path/'locks/count.json'))
    monkeypatch.setattr(trial_ledger,'TRIAL_EVENTS_FILE',str(tmp_path/'locks/events.jsonl'))
    m = {'schema':'certalpha.factor-quality-experiment/v1','scope':{'type':'development_only','prior_exposure':'synthetic fixture'},
         'inputs':{'panel':'features.parquet','execution_panel':'execution.parquet','actions':'actions.json','registry':str(DEFAULT_REGISTRY_PATH)},
         'factors':[{'id':'reversal','kind':'reversal','window':5}],
         'preprocessing':{k:asdict(PreprocessingConfig(neutralization=k,min_valid=5)) for k in ['raw','amount_proxy']},
         'start':str(dates[25].date()),'end':str(dates[-1].date()),'horizon':5,'combination_start':str(dates[50].date()),
         'combination_factors':[],'combination_preprocessing':'raw','combination':asdict(CombinationProtocol()),'combination_cases':{},
         'execution':{'top_n':3,'capital_cny':1000000.,'rebalance_days':5,'participation_rate':.01},
         'stress_scenarios':{'primary':{'extra_ticks':1,'capacity_fraction':.1,'max_buy_gap':.03}},
         'baseline':'reversal__raw','hyp_id':'fixture','hyp_registry':str(registry)}
    path = tmp_path/'manifest.json'; path.write_text(json.dumps(m),encoding='utf8')
    result = run_experiment(path,tmp_path/'run')
    assert len(result['executions'])==2
    assert result['formal_delta_u'] is None and result['forward_status']=='NOT_REGISTERED'
    assert all(row['cost_source']=='simulated_fill_ledger' for row in result['executions'])
    assert result['executions'][0]['paired_development_increment']['delta_u']==0
    assert sum(e['kind']=='exploration_trial' for e in dual_track._load_events(registry))==2
    with pytest.raises(FileExistsError):
        run_experiment(path,tmp_path/'run')
    with pytest.raises(Exception,match='budget'):
        run_experiment(path,tmp_path/'over_budget')
    assert (tmp_path/'over_budget/error.json').exists()
