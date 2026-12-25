import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from certalpha.frozen_multifactor_activity import features_for_roster,combination_signals

EXPRESSIONS=[('control_repair','rank(-ts_delta(close,5)*ts_delta(volume,5))'),('control_divergence','rank(ts_delta(volume,10))-rank(ts_delta(close,10))'),('momentum63','rank(close/delay(close,63)-1)'),('reversal5','rank(-(close/delay(close,5)-1))'),('lowvol20','rank(-ts_std(close/delay(close,1)-1,20))'),('volume_surprise20','rank(volume/ts_mean(volume,20)-1)')]
def fixture():
    rng=np.random.default_rng(71);dates=pd.bdate_range('2020-01-01',periods=320);cols=[str(i) for i in range(25)]
    close=pd.DataFrame(np.exp(rng.normal(size=(320,25))*.1+3),index=dates,columns=cols)
    panel=pd.concat({'close':close,'volume':close*100,'universe_member':close>0},axis=1)
    roster=[{'candidate_id':k,'expression':e,'direction':1,'hypothesis':'development'} for k,e in EXPRESSIONS]
    return panel,roster

def test_all_candidates_and_past_outputs_unchanged_by_future_prices():
    panel,roster=fixture();f,j=features_for_roster(panel,roster)
    changed=panel.copy();changed.loc[changed.index[250]:,'close']*=10
    other,_=features_for_roster(changed,roster)
    for k in f:pd.testing.assert_frame_equal(f[k].iloc[:250],other[k].iloc[:250])
    assert len(f)==6 and not j.iloc[:63].any().any()

def test_rank_does_not_include_current_nonmembers():
    panel,roster=fixture();panel.loc[:,('universe_member','0')]=False
    f,_=features_for_roster(panel,roster)
    assert all(x['0'].isna().all() for x in f.values())

def test_fixed_eight_methods_and_ridge_search_budget():
    panel,roster=fixture();f,_=features_for_roster(panel,roster)
    # Avoid endogenous future prices; artificial labels are only test fixtures.
    y=f['momentum63']*.001+f['lowvol20']*.002
    methods=['old_equal_control','old_ridge_control']+['old_plus_'+k for k,_ in EXPRESSIONS[2:]]+['all_six_equal','all_six_ridge']
    c={'methods':methods,'outer':{'initial_train_sessions':200,'folds':3,'horizon':5,'additional_pre_test_gap':5},'inner':{'alphas':[.1,1.,10.],'folds':3},'max_total_ridge_inner_fits':54}
    # Preparation window starts after the fixed rolling warmup, as in the campaign.
    f={k:x.iloc[63:] for k,x in f.items()};y=y.iloc[63:]
    c['outer']['initial_train_sessions']=190
    signals,folds,fits=combination_signals(f,y,c)
    assert set(signals)==set(methods) and fits==54 and len(folds)==3
    changed=y.copy();changed.iloc[190:]*=-100
    _,altered,_=combination_signals(f,changed,c)
    assert folds[0]['ridge']==altered[0]['ridge']

def test_official_benchmark_needed_fields_and_coverage():
    root=Path(_ca_path('CERTALPHA_USER_ROOT', r'\Documents\Codex\2026-10-15\http-127-0-0-1-8600-2\outputs\total_return_campaign_20261029'))
    binding=json.loads((root/'benchmark_binding.json').read_text(encoding='utf-8'))
    df=pd.read_csv(root/'H00300_validated.csv')
    assert len(df)==194 and not df.date.duplicated().any()
    assert df.close.notna().all() and df.open.iloc[1]>0
    assert df.open.isna().sum()==133  # no invented later opens
    assert df.equity_next_open.iloc[-1]-1==pytest.approx(binding['next_open_total_return'])
