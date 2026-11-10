import hashlib
import json
from datetime import datetime, timezone, timedelta

import pandas as pd
import pytest

from certalpha.daily_sim_campaign import save_new
from certalpha import strategy_agent as sa
from scripts.prepare_strategy_market import prepare


def capture(tmp_path):
    folder=tmp_path/'capture'/'stocks'/'600519';folder.mkdir(parents=True)
    x=pd.DataFrame({'date':pd.bdate_range(end='2022-04-22',periods=80),'close':100.,
                    'adjustment_factor':2.,'instrument':'600519'})
    x.to_parquet(folder/'bars.parquet',index=False)
    save_new(folder/'receipt.json',{'instrument':'600519','source':'AKShare/Sina raw decoder',
        'rows':80,'latest_date':'2022-04-22','observed_at_utc':'2022-04-22T10:00:00+00:00',
        'price_ffill':False,'missing_values_zero_filled':False,
        'sha256_bars':hashlib.sha256((folder/'bars.parquet').read_bytes()).hexdigest()})
    return tmp_path/'capture',folder


def test_import_preserves_unknown_states_and_conservative_arrival(tmp_path,monkeypatch):
    root,_=capture(tmp_path);out=tmp_path/'output';report=prepare(root,['600519'],out)
    monkeypatch.setenv('CERTALPHA_AGENT_DATA_BUNDLE',str(out/'bundle.json'))
    panel,evidence=sa.load_market_bundle()
    assert panel['close'].iloc[-1,0]==200.
    assert panel['is_suspended'].isna().all().all()
    assert report['unknown_current_states']==['600519']
    assert set(panel['available_at'].iloc[:,0])=={report['prepared_at_utc']}
    params={'stocks':['600519'],'signal_date':'2022-04-22','as_of':datetime.now(timezone.utc).isoformat(),
            'horizon_sessions':5,'strategies':['reversal_20']}
    result=sa.assess(sa.bind_task(params))
    assert '状态未知' in result['observations'][0]['conditions_missed'][0]
    old=sa.assess(sa.bind_task({**params,'as_of':'2022-04-22T20:00:00+08:00'}))
    assert '晚于分析时点' in old['observations'][0]['conditions_missed'][0]
    (out/'sources/600519_receipt.json').write_text('{}')
    with pytest.raises(ValueError,match='凭证'):sa.load_market_bundle()


def test_import_rejects_changed_bars_and_preserves_existing_output(tmp_path):
    root,folder=capture(tmp_path)
    (folder/'bars.parquet').write_bytes(b'changed')
    with pytest.raises(ValueError,match='指纹'):prepare(root,['600519'],tmp_path/'new')
    assert not (tmp_path/'new').exists()
    existing=tmp_path/'existing';existing.mkdir();(existing/'sentinel').write_text('keep')
    with pytest.raises(FileExistsError):prepare(root,['600519'],existing)
    assert (existing/'sentinel').read_text()=='keep'


def test_authoritative_state_is_recomputed_before_binding(tmp_path,monkeypatch):
    from certalpha import forward_state_evidence as state
    root,_=capture(tmp_path);states=tmp_path/'states.json'
    content={'sources_sha256':{},'rows':[{'code':'600519','day':'2022-04-22','status':'STATE_READY',
            'problems':[],'is_suspended':False}]}
    states.write_text(json.dumps(content))
    calls=[]
    def verified(path):
        calls.append(path)
        return content
    monkeypatch.setattr(state,'verified_states',verified)
    out=tmp_path/'ready';prepare(root,['600519'],out,states)
    monkeypatch.setenv('CERTALPHA_AGENT_DATA_BUNDLE',str(out/'bundle.json'))
    params={'stocks':['600519'],'signal_date':'2022-04-22','as_of':datetime.now(timezone.utc).isoformat(),
            'horizon_sessions':5,'strategies':['reversal_20']}
    result=sa.assess(sa.bind_task(params))
    assert calls and result['status']=='observed' and result['observations'][0]['value']==0
