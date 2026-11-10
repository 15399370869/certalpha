import json
from datetime import datetime, timezone
import pytest
from certalpha.prospective_history_window import select_factors
from certalpha import factor_forward_accounts as f


def test_window_selection_is_formula_based_and_preserves_input():
    source={'features':[{'feature_id':'short','expression':'ts_mean(close,60)'},
                        {'feature_id':'long','expression':'ts_mean(close,250)'},
                        {'feature_id':'unknown','expression':'unregistered(close)'}],
            'feature_contract':{'feature_ids':['short','long','unknown'],'mined_expressions':[]}}
    selected=select_factors(source,90)
    assert selected['feature_contract']['feature_ids']==['short']
    assert len(source['features'])==3
    assert [x['reason'] for x in selected['history_window_selection']['skipped']]==['WINDOW_EXCEEDS_LIMIT','UNKNOWN_WINDOW']
    assert selected['history_window_selection']['historical_backtest_fill'] is False
    assert len(select_factors(selected,90)['history_window_selection']['skipped'])==2


def test_90_registration_keeps_family_and_refuses_shorter_than_formula(tmp_path,monkeypatch):
    monkeypatch.setattr(f,'clock',lambda:datetime(2026,11,9,15,10,tzinfo=timezone.utc))
    manifest={'features':[{'feature_id':'short','expression':'ts_mean(close,60)'}],
              'feature_contract':{'feature_ids':['short']}}
    m=tmp_path/'m.json';m.write_text(json.dumps(manifest))
    c=tmp_path/'c.json';c.write_text(json.dumps({'sessions':['2026-11-09','2026-11-10','2026-11-11']}))
    contract=f.register(tmp_path/'new',m,c,first_signal_date='2026-11-10',history_window_sessions=90,statistical_family_size=455)
    assert contract['warmup_sessions']==90
    assert contract['statistical_family_size']==455
    assert contract['history_policy']['older_history']=='leave_missing'
    assert f.verified(tmp_path/'new')['sha256']==contract['sha256']
    with pytest.raises(ValueError,match='below formula'):
        f.register(tmp_path/'bad',m,c,first_signal_date='2026-11-10',history_window_sessions=30)
    assert not (tmp_path/'bad').exists()
