import hashlib
import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from certalpha import strategy_agent as sa
from certalpha.research_chat import ChatSession


def parameters(**changes):
    return {'stocks':['600519'], 'signal_date':'2022-04-22', 'as_of':'2022-04-22T17:00:00+08:00',
            'horizon_sessions':5, 'strategies':['reversal_20','low_volatility_60','trend_ma20'], **changes}


def market():
    days=pd.bdate_range(end='2022-04-22',periods=80)
    panel=pd.concat({
        'close':pd.DataFrame({'600519':np.linspace(100,80,len(days))},index=days),
        'available_at':pd.DataFrame({'600519':[d.date().isoformat()+'T15:05:00+08:00' for d in days]},index=days),
        'is_suspended':pd.DataFrame({'600519':False},index=days),
        'has_market_row':pd.DataFrame({'600519':True},index=days),
    },axis=1)
    return panel, {'source':'SYNTHETIC_TEST_ONLY','data_version':'fixture','price_basis':'adjusted','panel_sha256':'a'*64}


@pytest.mark.parametrize('change',[
    {'stocks':['600519','600519']}, {'stocks':['AAPL']}, {'stocks':['600519.SH']},
    {'horizon_sessions':True}, {'strategies':['unknown']}, {'strategies':[]},
    {'as_of':'2022-04-22T17:00:00'}, {'signal_date':'2022-04-23'},
])
def test_invalid_task_rejected(change):
    with pytest.raises(ValueError):sa.bind_task(parameters(**change))


def test_scope_immutable_and_hash_checked():
    task=sa.bind_task(parameters())
    assert sa.bind_task(None,task)==task
    with pytest.raises(ValueError,match='固定'):sa.bind_task(parameters(horizon_sessions=20),task)
    bad=deepcopy(task);bad['parameters']['stocks']=['000001']
    with pytest.raises(ValueError):sa.assess(bad,market)


def test_real_observation_values_and_future_prefix_invariance():
    task=sa.bind_task(parameters())
    result=sa.assess(task,market)
    assert result['status']=='observed' and result['trade_authority'] is False
    assert result['observations'][0]['value']>0
    assert result['observations'][1]['direction']=='requires_cross_section_comparison'
    assert result['observations'][2]['direction']=='at_or_below_ma20'
    panel,evidence=market()
    future=panel.iloc[[-1]].copy();future.index=[pd.Timestamp('2022-04-25')];future.loc[:,('close','600519')]=999999.
    assert sa.assess(task,lambda:(pd.concat([panel,future]),evidence))==result


@pytest.mark.parametrize('kind',['missing_price','late','missing_arrival','naive_arrival','early_arrival','unknown_state','missing_market_row'])
def test_missing_and_late_data_never_become_direction(kind):
    panel,evidence=market();day=panel.index[-1]
    if kind=='missing_price':panel.at[day,('close','600519')]=np.nan
    elif kind=='late':panel.at[day,('available_at','600519')]='2022-04-23T00:00:00+08:00'
    elif kind=='missing_arrival':panel.at[day,('available_at','600519')]=None
    elif kind=='naive_arrival':panel.at[day,('available_at','600519')]='2022-04-22T15:05:00'
    elif kind=='early_arrival':panel.at[day,('available_at','600519')]='2022-04-22T09:00:00+08:00'
    elif kind=='unknown_state':panel[('is_suspended','600519')]=pd.Series(pd.NA,index=panel.index,dtype='boolean')
    else:panel.at[day,('has_market_row','600519')]=False
    result=sa.assess(sa.bind_task(parameters()),lambda:(panel,evidence))
    assert result['status']=='data_insufficient'
    assert all(r['value'] is None and r['direction']=='undetermined' for r in result['observations'])


def test_suspension_and_exact_session():
    panel,evidence=market();panel.at[panel.index[-1],('is_suspended','600519')]=True
    panel.at[panel.index[-1],('close','600519')]=np.nan
    panel.at[panel.index[-1],('has_market_row','600519')]=False
    result=sa.assess(sa.bind_task(parameters()),lambda:(panel,evidence))
    assert all(r['status']=='trade_blocked' for r in result['observations'])
    assert all(r['value'] is None for r in result['observations'])
    result=sa.assess(sa.bind_task(parameters(signal_date='2022-04-21')),lambda:(panel.drop(pd.Timestamp('2022-04-21')),evidence))
    assert result['status']=='data_insufficient' and not result['observations']


def test_bundle_tampering_and_path_escape(tmp_path,monkeypatch):
    panel,_=market();panel.to_parquet(tmp_path/'panel.parquet')
    ref={'path':'panel.parquet','sha256':hashlib.sha256((tmp_path/'panel.parquet').read_bytes()).hexdigest()}
    doc={'schema':'strategy-market-bundle/v1','source':'TEST_ONLY','data_version':'1','price_basis':'adjusted','panel':ref}
    path=tmp_path/'bundle.json';path.write_text(json.dumps(doc))
    monkeypatch.setenv('CERTALPHA_AGENT_DATA_BUNDLE',str(path))
    assert sa.load_market_bundle()[1]['source']=='TEST_ONLY'
    (tmp_path/'panel.parquet').write_bytes(b'tampered')
    with pytest.raises(ValueError,match='指纹'):sa.load_market_bundle()
    doc['panel']['path']='../outside.parquet';path.write_text(json.dumps(doc))
    with pytest.raises(ValueError,match='超出'):sa.load_market_bundle()


def test_model_cannot_change_scope_or_gain_write_authority():
    s=object.__new__(ChatSession);s.strategy_task=sa.bind_task(parameters());s.on_event=None
    for action in ('mine_factor','gen_strategy_code','save_digest','propose_plan','finish_implementation'):
        assert '只读' in s._exec({'action':action})
        assert '只读' in s._exec_once({'action':action})
    assert '覆盖参数' in s._exec({'action':'assess_strategy','stocks':['000001']})
    assert '允许范围' in s._exec({'action':'fetch_url','url':'https://example.com/latest'})


def test_model_receives_only_bound_observation(tmp_path,monkeypatch):
    class Client:
        def chat(self,system,prompt):
            assert '600519' in prompt and 'strategy-observation/v1' in prompt
            assert '2022-04-22' in prompt and '不能据此' in prompt
            return json.dumps({'action':'reply','text':'仅完成条件观察。'})
    class Bridge:
        def skills_prompt(self):return ''
    monkeypatch.setattr(sa,'load_market_bundle',market)
    s=ChatSession(Client(),bridge=Bridge(),notes_dir=str(tmp_path),verbose=False)
    s.strategy_task=sa.bind_task(parameters())
    assert s.send('说明条件')=='仅完成条件观察。'


def test_zero_volatility_is_a_real_zero_not_missing():
    panel,evidence=market();panel.loc[:,('close','600519')]=100.
    result=sa.assess(sa.bind_task(parameters()),lambda:(panel,evidence))
    assert result['status']=='observed'
    assert all(r['value']==0 for r in result['observations'])


def test_source_revision_needs_new_task():
    task=sa.bind_task(parameters());panel,evidence=market()
    result=sa.assess(task,lambda:(panel,evidence),expected_evidence={**evidence,'data_version':'older'})
    assert result['status']=='data_insufficient' and not result['observations']
    assert '新建任务' in result['missing'][0]


def test_missing_feed_and_out_of_scope_do_not_call_model(tmp_path,monkeypatch):
    class Client:
        def chat(self,*args):raise AssertionError('no model call permitted')
    s=ChatSession(Client(),bridge=object(),notes_dir=str(tmp_path),verbose=False)
    s.strategy_task=sa.bind_task(parameters())
    monkeypatch.delenv('CERTALPHA_AGENT_DATA_BUNDLE',raising=False)
    assert '尚未接入' in s.send('分析当前条件')
    assert '范围外' in s.send('再看看000001')


def test_server_task_and_evidence_survive_restart(tmp_path,monkeypatch):
    from scripts import workspace_server as ws
    monkeypatch.setattr(ws,'CHAT_SESSIONS_FILE',tmp_path/'sessions.json')
    monkeypatch.setattr(ws,'WORKDIR',tmp_path/'workspace')
    monkeypatch.delenv('CERTALPHA_AGENT_DATA_BUNDLE',raising=False)
    manager=ws.ChatManager()
    sid,error=manager.start_turn('条件观察',{},strategy_task=parameters())
    assert error is None
    snapshot=ws.ChatManager().snapshot(sid)
    assert snapshot['strategyTask']['parameters']['stocks']==['600519']
    assert snapshot['progress'][0]['events'][0]['type']=='strategy_observation'
    before=len(manager.sessions[sid]['messages'])
    _,error=manager.start_turn('换条件',{},sid,strategy_task=parameters(stocks=['000001']))
    assert error['code']=='STRATEGY_SCOPE_CONFLICT' and len(manager.sessions[sid]['messages'])==before


def test_request_id_cannot_replay_other_scope(monkeypatch):
    from scripts import workspace_server as ws
    monkeypatch.setattr(ws,'_CHAT_REQ_CACHE',{'reused':{'_request_hash':'different','id':'private'}})
    handler=object.__new__(ws.Handler)
    handler.path='/api/workspace/chat'
    handler._csrf_check=lambda:True
    handler._body=lambda:{'requestId':'reused','message':'hello','strategyTask':parameters()}
    replies=[];handler._json=lambda value,status=200:replies.append((value,status))
    handler.do_POST()
    assert replies[0][1]==409 and 'private' not in str(replies)
