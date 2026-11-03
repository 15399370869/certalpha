import numpy as np
import pandas as pd
import pytest
from certalpha.multifactor_explanation import explain_fold

def fixture():
    rng=np.random.default_rng(37); dates=pd.bdate_range('2023-01-01',periods=80)
    fs={name:pd.DataFrame(rng.normal(size=(80,40)),index=dates) for name in ('a','b')}
    fold={'fold':0,'train_start':str(dates[0].date()),'train_end':str(dates[49].date()),
        'max_training_label_date':str(dates[54].date()),'test_start':str(dates[60].date()),
        'test_end':str(dates[-1].date()),'ridge_coefficients':[.03,.01],'ridge_alpha':1.}
    target=fs['a']*.03+fs['b']*.01
    return fs,target,fold

def test_reconstruction_and_version_scope():
    fs,target,fold=fixture();r,pred=explain_fold(fs,target,fold,min_samples_leaf=10)
    assert r['teacher_reconstruction_max_error']<1e-12
    assert r['train_rows']==2000 and r['test_rows']==800
    assert r['mean_daily_r2']>.7
    assert r['tradable_model_release'] is False

def test_future_feature_changes_cannot_change_explainer_fit():
    fs,target,fold=fixture();a,_=explain_fold(fs,target,fold,min_samples_leaf=10)
    fs['a'].iloc[60:]*=-10;target=fs['a']*.03+fs['b']*.01
    b,_=explain_fold(fs,target,fold,min_samples_leaf=10)
    assert a['tree']==b['tree']

def test_teacher_mismatch_is_blocked():
    fs,target,fold=fixture();target.iloc[60:]+=1
    with pytest.raises(ValueError,match='do not match'):explain_fold(fs,target,fold)

def test_temporal_overlap_blocked():
    fs,target,fold=fixture();fold['max_training_label_date']=fold['test_start']
    with pytest.raises(ValueError,match='overlaps'):explain_fold(fs,target,fold)

def test_missing_teacher_cells_cannot_silently_change_test_universe():
    fs,target,fold=fixture();target.iloc[65,0]=np.nan
    with pytest.raises(ValueError,match='finite mask'):explain_fold(fs,target,fold)

def test_misaligned_feature_columns_rejected():
    fs,target,fold=fixture();fs['b']=fs['b'].iloc[:,::-1]
    with pytest.raises(ValueError,match='identities'):explain_fold(fs,target,fold)
