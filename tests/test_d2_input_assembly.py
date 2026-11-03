import copy,json
import numpy as np
import pandas as pd
import pytest
from certalpha.d2_input_assembly import assemble,history_requirement,model_inputs,predict_calendar_day,FIELDS
from certalpha import d2_factor_learning as learn
from scripts.run_d2_factor_learning import load_pack

def fixture():
    dates=pd.date_range('2020-01-01',periods=35)
    raw={k:pd.DataFrame(np.arange(105).reshape(35,3)+10.,index=dates,columns=['a','b','c']) for k in FIELDS}
    eligible=pd.DataFrame(True,index=dates,columns=['a','b','c'])
    entries=[dict(feature_id='return',expression='$close/Ref($close,1)-1'),dict(feature_id='nested',expression='rank(ts_delta(volume,2))-rank(ts_delta(close,2))')]
    manifest=dict(features=entries,public_count=1,feature_contract=dict(feature_ids=['return','nested']),feature_contract_sha256='test')
    return raw,eligible,manifest,dates

def test_raw_future_and_absent_quotes_are_not_filled():
    raw,e,m,d=fixture();raw['close'].iloc[10,1]=np.nan;e.iloc[10,1]=False
    a=assemble(raw,e,m,d[:21],['a','b','c'])
    for f in raw.values():f.iloc[21:]=1e9
    b=assemble(raw,e,m,d[:21],['a','b','c'])
    np.testing.assert_array_equal(a['x'],b['x']);np.testing.assert_array_equal(a['states'],b['states'])
    assert np.isnan(a['x'][10,1]).all()

def test_reject_missing_roster_and_ambiguous_eligibility():
    raw,e,m,d=fixture()
    with pytest.raises(ValueError,match='axes'):assemble(raw,e,m,d,['a','missing'])
    with pytest.raises(ValueError,match='boolean'):assemble(raw,e.astype(float),m,d,['a','b','c'])
    m['feature_contract']['feature_ids'].reverse()
    with pytest.raises(ValueError,match='order'):assemble(raw,e,m,d,['a','b','c'])

def test_nested_history_includes_shift_and_rolling():
    m=dict(features=[dict(feature_id='x',expression='Mean(Ref($close,250),20)')])
    assert history_requirement(m)['warmup_sessions']==290

def test_staged_live_package_cannot_enter_development_loader(tmp_path):
    (tmp_path/'manifest.json').write_text(json.dumps(dict(status='STAGED_BLOCKED')))
    with pytest.raises(ValueError,match='package'):load_pack(tmp_path)

def test_calendar_retains_original_policy_phase(monkeypatch):
    raw,e,m,d=fixture();pack=assemble(raw,e,m,d,['a','b','c'])
    model=dict(stocks=['a','b'],feature_ids=m['feature_contract']['feature_ids'],feature_contract_sha256='test',
               code_sha256=learn.model_digest(),outer_start=str(pack['dates'][0]),config=dict(episode_sessions=20))
    def predict(bundle,x,eligible,states):
        return {'policy_blend':np.full(x.shape[:2],states[0,0])},[dict(action=0)]
    monkeypatch.setattr(learn,'predict_fold',predict)
    result=predict_calendar_day(pack,model,m,str(pack['dates'][22]),pack['dates'])
    assert result['policy_episode_start']==pack['dates'][20]
    assert result['scores']['policy_blend'][0]==pack['states'][20,0]
    broken={k:np.delete(v,21,axis=0) if k!='stocks' else v for k,v in pack.items()}
    with pytest.raises(ValueError):predict_calendar_day(broken,model,m,str(pack['dates'][22]),pack['dates'])
    model['feature_ids']=['wrong']
    with pytest.raises(ValueError,match='contract'):model_inputs(pack,model,m)
