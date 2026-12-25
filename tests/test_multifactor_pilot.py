import numpy as np
import pandas as pd
from certalpha.multifactor_pilot import chronological_splits,build_signals,factor_features


def fixture():
    rng=np.random.default_rng(19); ix=pd.bdate_range('2020-01-01',periods=320)
    a=pd.DataFrame(rng.normal(size=(320,25)),index=ix)
    b=pd.DataFrame(rng.normal(size=(320,25)),index=ix)
    return {'repair':a,'divergence':b},a*.001+b*.002


def test_all_nested_labels_mature_before_validation():
    features,y=fixture(); _,folds=build_signals(features,y)
    for fold in folds:
        assert fold['max_training_label_date']<fold['test_start']
        for trial in fold['inner_trials']:
            for fit in trial['fits']: assert fit['max_label_date']<fit['validation_start']


def test_outer_label_perturbation_cannot_select_first_fold_weights():
    f,y=fixture(); original,folds=build_signals(f,y)
    changed=y.copy(); changed.iloc[200:]*=-100
    altered,other=build_signals(f,changed)
    assert folds[0]['ridge_coefficients']==other[0]['ridge_coefficients']
    assert folds[0]['ridge_alpha']==other[0]['ridge_alpha']
    end=folds[0]['test_end']
    pd.testing.assert_frame_equal(original['D_ridge'].loc[:end],altered['D_ridge'].loc[:end])


def test_duplicate_factors_are_not_counted_as_complementary():
    features,y=fixture(); features['divergence']=features['repair'].copy()
    signals,folds=build_signals(features,y)
    assert all(f['dedup_kept']==['repair'] for f in folds)
    pd.testing.assert_frame_equal(signals['B_equal'],signals['C_dedup'])


def test_future_prices_and_missing_labels_do_not_change_past_features():
    rng=np.random.default_rng(4); ix=pd.bdate_range('2021-01-01',periods=100); cols=list('ABCDEF')
    close=pd.DataFrame(np.exp(rng.normal(size=(100,6))*.1),index=ix,columns=cols)
    panel=pd.concat({'close':close,'volume':close*100,'universe_member':close>0},axis=1)
    f,m=factor_features(panel); cut=ix[70]
    altered=panel.copy(); altered.loc[ix[71]:,'close']=np.nan
    other,_=factor_features(altered)
    for key in f: pd.testing.assert_frame_equal(f[key].loc[:cut],other[key].loc[:cut])
    # Decision-time joint mask does not consume any forward label panel.
    assert m.loc[cut].all()


def test_train_splits_have_fixed_pretest_gap():
    f,y=fixture()
    for split in chronological_splits(y.index): assert max(split['train'])+5<min(split['test'])-4


def test_label_maturity_is_independent_of_retired_protocol(monkeypatch):
    from certalpha import dual_isolation
    def unused(*args, **kwargs):
        raise AssertionError('retired protocol was used')
    monkeypatch.setattr(dual_isolation,'load_protocol',unused)
    monkeypatch.setattr(dual_isolation,'purge_positions',unused)
    _, target=fixture()
    for fold in chronological_splits(target.index,horizon=7,gap=3):
        assert fold['train'].tolist()==list(range(int(fold['test'][0])-10))
        assert max(fold['train'])+7+3<min(fold['test'])
        assert fold['purged']==list(range(int(fold['test'][0])-10,int(fold['test'][0])))
