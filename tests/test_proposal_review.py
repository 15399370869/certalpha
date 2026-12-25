import json
from types import SimpleNamespace
from unittest.mock import Mock
import pytest

from certalpha import mining_proposals as mp, mining_workbench as mw, proposal_review as pr
from certalpha import llm_adapter
from scripts import mining_campaign as campaign
from test_mining_workbench import sandbox


def response(i=1):
    return dict(history=f'H{i}',failure=f'F{i}',change='将下行波动的固定窗口改为十日',
                why='与原反转组合比较，若净收益无改善则否决该假设')


def test_preview_is_local_and_bound(sandbox,monkeypatch):
    from scripts.workspace_server import Handler
    h=object.__new__(Handler)
    h.path='/api/workspace/mining/preview'
    h._body=lambda:dict(sandbox,provider='')
    captured=[]
    h._json=lambda result,*args:captured.append(result)
    h._csrf_check=lambda:True
    monkeypatch.setattr(mw,'provider',lambda:pytest.fail('provider called'))
    h.do_POST()
    card=captured[0]['families']['downside']
    assert card['history']==pr.UNKNOWN and card['failure']==pr.NO_FAILURE
    assert not campaign.HOME.exists()


def test_review_survives_offline_campaign(sandbox,monkeypatch):
    from scripts import validation_study as v
    run=mw.register(sandbox)
    job,=mw.catalog()['jobs']
    def stub(folder,plan,notify):
        for key,seed in zip(plan['family_order'],plan['seeds']):
            items=[dict(review=dict(response(i),change=f'改用 {expr} 与原反转信号比较'),
                        expression=expr,direction=1,hypothesis='加入新信号后配对增量为正')
                   for i,expr in enumerate(plan['menu'][key][:3],1)]
            raw=json.dumps(dict(factors=items))
            mp.once(folder/f'{key}-{seed}-1.response',dict(text=raw,sha256=mp.digest(raw),attempt=1,seconds=0))
    monkeypatch.setattr(campaign,'propose',stub)
    monkeypatch.setattr(v,'prescreen_with_ic',lambda *a,**kw:(SimpleNamespace(mean_rankic=0,icir=0,
                coverage=1,turnover=.1,failures=['synthetic'],passed=False),None))
    mw.work(run['id'],job['sha'])
    done,=mw.catalog()['jobs']
    assert done['state']=='completed' and done['review']==job['review']
    assert len(done['answers'])==6
    for row in done['answers']:
        review=row['review']
        assert not row['error'] and review['answer']['history']==f"H{review['index']}"
        assert review['expression'] in review['answer']['change'] and review['review_id']


def test_unselected_history_is_not_a_failure_of_this_hypothesis():
    rows=[dict(run_id='unrelated',family='reversal',expression='rank(close)',reason='其他假设被拒',status='rejected')]
    card=pr.single(rows,None,None,'',None)
    assert card['history']==pr.UNKNOWN and card['failure']==pr.NO_FAILURE and not card['refs']
    with pytest.raises(ValueError,match='重复'):
        pr.bind_single(card,response(),'rank(close)')
    assert '其他假设被拒' in pr.single(rows,None,None,'rank(close)',None)['failure']


def test_two_windows_keep_separate_evidence_but_summarize_each_obstacle_once(tmp_path,monkeypatch):
    controls=dict(ref='first',kind='conditional',title='test',test='条件残差',reason='预筛未通过',
                  hypothesis='test',outcome='rejected')
    costs=dict(controls,ref='second',kind='matched_turnover',reason='结算受阻',outcome='blocked')
    row=dict(ref='candidate',study='dev',sha='seal',reason='增量证据不足',hypotheses=[])
    records={'market_resid(60)':[dict(row,children=[controls,costs])],
             'market_resid(80)':[dict(row,children=[dict(costs,ref='third'),dict(controls,ref='fourth')])]}
    monkeypatch.setattr(pr,'_records',lambda *_:(records,0))
    plan=dict(family_order=['residual'],menu={'residual':list(records)})
    card=pr.batch(tmp_path,plan)['families']['residual']
    assert card['failure'].count('结算受阻')==card['failure'].count('预筛未通过')==1
    assert '只改变是否控制' in card['change'] and '先补齐成交结算凭证' in card['change']
    assert [o['refs'][1:] for o in card['options']]==[['first','second'],['third','fourth']]


@pytest.mark.parametrize('legacy',[True,False])
def test_batch_mandatory_review_before_expression_and_replay(tmp_path,sandbox,legacy):
    body=dict(sandbox,hypothesis='sensitive local note')
    run=mw.register(body)
    plan=mw.read(mw.directory(run['id'])/'registration.json')
    review=plan['proposal_review']['families']['downside']
    row=dict(expression='downside(10)',direction=1,hypothesis='下行波动风险偏低的股票可能有超额收益')
    answer=response()
    if legacy:
        review.pop('task')
    else:
        answer['change']='改用 downside(10) 与原反转信号比较'
    valid=dict(review=answer,**row)
    calls=[]
    def chat(system,user):
        calls.append((system,user))
        return json.dumps(dict(factors=[valid,dict(row,review=response()),dict(review=response(3),**row)]))
    client=SimpleNamespace(chat=chat,api_key='',base_url='offline',model='offline',temperature=0,
                           max_tokens=2400,timeout_s=30,max_retries=1)
    receipt=mp.request(tmp_path,'downside',client,11,review=review)
    assert '先完成提案前三问' in calls[0][0] and 'sensitive local note' not in str(calls)
    a,b,c=mp.parse('downside',receipt,review=review)
    assert a['proposal_review']['answer']==answer
    assert b==dict(error='review_missing') and c==dict(error='review_invalid')
    assert mp.request(tmp_path,'downside',client,11,review=review)==receipt
    with pytest.raises(ValueError):
        mp.request(tmp_path,'downside',client,11,review=dict(review,history='changed'))
    assert len(calls)==1


def test_scope_and_history_are_local(sandbox,monkeypatch):
    from certalpha import validation_study_metrics as metrics
    case=mw.register(sandbox)
    p=mw.read(mw.directory(case['id'])/'registration.json')
    old=dict(p,created='2020-02-03T00:00:00+00:00',candidates=[])
    base=mw.RUNS/'validation_studies'
    ident='20201212T000001Z_01234567'
    (base/ident).mkdir(parents=True)
    sample=dict(plan=old,id=ident,seal={'results.json':'a'*64},increments=[],
                attempts=[dict(id='x',direction=1,expression='downside(10)',status='rejected',
                               failures=['ICIR=0.03'],hypothesis='test scenario')])
    monkeypatch.setattr(metrics,'read_study',lambda _:sample)
    monkeypatch.setattr(pr,'_extensions',lambda *_:[])
    def option():
        return pr.batch(mw.RUNS,p)['families']['downside']['options'][0]
    assert option()['same'] and option()['refs']==[ident+'/x'] and 'ICIR' in option()['failure']
    old['universe']='a500'
    assert not option()['seen']
    old['universe']='hs300'
    old['created']='2099-01-01T00:00:00+00:00'
    assert option()['history']==pr.UNKNOWN
    def broken(_):
        raise ValueError('bad seal')
    monkeypatch.setattr(metrics,'read_study',broken)
    assert pr.batch(mw.RUNS,p)['omitted']==1 and not option()['refs']


def test_single_agent_and_syntax(monkeypatch):
    proposal=dict(review=response(),hypothesis='短期超跌后价格可能回升',
        economic_rationale='检验过度反应后的修复，持有五日并等权分散至二十只股票。',
        mechanism='行为偏差',expression='rank(close / delay(close, 21) - 1)',
        params=dict(window=21,family='reversal',direction=-1,trading_design={
            'schema':'trading-design/v2','label_horizon_days':5,'expected_holding_days':5,
            'rebalance_days':5,'signal_update_days':1,'smoothing':{'method':'none','window':1},
            'buffer':{'method':'none'},'selection':{'method':'top_k','top_n':20,'weighting':'equal'},
            'cost_assumption_ref':'registered_execution_costs; unverified_until_ledger'}),kb_docs=[])
    proposal['review']['change']='将反转窗口设为二十一日以识别价格超跌'
    c=Mock(model='offline',task=None,identity={})
    c.chat.return_value=json.dumps(proposal,ensure_ascii=False)
    agent=llm_adapter.HypothesisAgent(client=c)
    agent.principle_gate=False
    monkeypatch.setattr(agent,'build_context',lambda *a,**k:'test')
    agent.proposal_review=pr.single([],None,None,'',None)
    spec=agent.propose([],seq=1,data_source='static')
    assert c.chat.call_count==1 and 'H1' in c.chat.call_args.args[0]
    assert spec.params['proposal_review']['answer']==proposal['review']
    with pytest.raises(ValueError):
        pr.validate_single(dict(hypothesis='a',review=response()),agent.proposal_review)
    rows=[dict(run_id='prior',expression='rank(close/delay(close,21)-1)',family='reversal',status='rejected',reason='不足')]
    rev=pr.single(rows,'reversal','prior','',None)
    assert '不足' in rev['failure']
    with pytest.raises(ValueError,match='重复'):
        pr.bind_single(rev,response(),proposal['expression'])
    assert not pr.single(rows,'trend',None,'',None)['refs']


def test_blind_review_does_not_use_outcomes():
    leads={'window=20':dict(id='control')}
    rows=[dict(edit='window=20',reason='old_failure',status='discard')]
    assert pr.edit_reviews('C',leads,rows)==pr.edit_reviews('C',leads,[])
    assert 'old_failure' in pr.edit_reviews('D',leads,rows)['window=20']['failure']
    assert 'old_failure' not in str(pr.edit_reviews('E',leads,rows+[{}]*8))


def test_efficient_selector_keeps_wire_shape_and_binds_review():
    from certalpha.research_v29 import select
    model=SimpleNamespace(model='local',last_model='local')
    def choose(system,raw):
        data=json.loads(raw)
        assert set(data)=={'parent','options','history'}
        assert all(set(o['review'])=={'history','failure','change'} for o in data['options'])
        assert 'discarded_test' in data['options'][0]['review']['failure']
        return '{"option_id":1}'
    model.chat=choose
    lead=dict(anomaly='test',evidence={},explanation='试验窗口')
    assert select(model,SimpleNamespace(code=lambda:'p'),{'window=10':lead,'window=20':lead},
                  [dict(edit='window=10',status='discard',reason='discarded_test')])=='window=10'
