"""Regression probes for task isolation, evidence binding and the pre-spend check."""
import json
from types import SimpleNamespace

import pytest

from certalpha import mining_proposals as mp, mining_workbench as mw, proposal_review as pr
from certalpha import validation_study_metrics as metrics
from scripts import mining_campaign as campaign
from test_mining_workbench import sandbox


def preview(sandbox,question,**fields):
    body=dict(sandbox,hypothesis=question,families=['residual','downside'],**fields)
    return mw.register(body,preview=True)


def fake_client(calls):
    def chat(system,user):
        calls.append((system,user))
        return '{"factors":[]}'
    return SimpleNamespace(chat=chat,model='local',base_url='stub',api_key='',
                           temperature=0,max_tokens=2400,timeout_s=30,max_retries=1)


def test_two_problems_have_different_actual_prompts(sandbox,tmp_path):
    calls=[]
    for n,question in enumerate(['market_resid(60) 控制低波动后的独立预测 private-note',
                                 'market_resid(80) 换手与扣费收益 private-note']):
        group=preview(sandbox,question)['families']['residual']
        folder=tmp_path/str(n)
        folder.mkdir()
        mp.request(folder,'residual',fake_client(calls),72,review=group)
    assert calls[0]!=calls[1] and 'private-note' not in str(calls)
    assert '预测' in str(calls[0]) and '换手' in str(calls[1])


def parse_one(group,expr,change,why='比较基准，扣费净收益没有改善则放弃',hypothesis='检验加入新信号能否改善预测表现'):
    index=next(o['index'] for o in group['options'] if o['expression']==expr)
    row=dict(review=dict(history=f'H{index}',failure=f'F{index}',change=change,why=why),
             expression=expr,direction=1,hypothesis=hypothesis)
    return mp.parse('residual',dict(text=json.dumps(dict(factors=[row]))),review=group)[0]


def test_unexecuted_window_claim_is_rejected(sandbox):
    group=preview(sandbox,'market_resid(60) 能改善反转吗')['families']['residual']
    assert 'error' in parse_one(group,'market_resid(60)','把市场残差波动窗口从60日改到80日')


def prior(sandbox,monkeypatch):
    plan=mw.read(mw.directory(mw.register(sandbox)['id'])/'registration.json')
    ident='20201212T000001Z_01234567'
    folder=mw.RUNS/'validation_studies'/ident
    folder.mkdir(parents=True)
    old=dict(plan,created='2020-01-01T00:00:00+00:00',candidates=[],
             web={'hypothesis':'market_resid(60) 的独立预测'})
    rows=[dict(id=key,expression=expr,direction=1,status='rejected',route=key,
               failures=['ICIR=0.03'],hypothesis='仅模型的独立假设' if key=='llm' else '')
          for key,expr in [('llm','market_resid(60)'),('template','downside(10)'),
                           ('random_dsl','market_resid(40)')]]
    study=dict(plan=old,id=ident,seal={'results.json':'a'*64},increments=[],attempts=rows,data={})
    monkeypatch.setattr(metrics,'read_study',lambda _:study)
    monkeypatch.setattr(pr,'_extensions',lambda *_:[])
    return study


def test_batch_note_does_not_become_every_hypothesis(sandbox,monkeypatch):
    s=prior(sandbox,monkeypatch)
    check=preview(sandbox,s['plan']['web']['hypothesis'])
    assert not any(o['same'] for g in check['families'].values() for o in g['options'])
    right=preview(sandbox,'仅模型的独立假设')
    assert [o['expression'] for g in right['families'].values() for o in g['options'] if o['same']]==['market_resid(60)']


def test_repeat_is_blocked_without_creating_a_job(sandbox,monkeypatch):
    prior(sandbox,monkeypatch)
    original=set(campaign.HOME.iterdir())
    with pytest.raises(ValueError,match='重复|复现'):
        mw.register(dict(sandbox,hypothesis='market_resid(60) 的独立预测',families=['residual','downside'],seed=91))
    assert set(campaign.HOME.iterdir())==original


def test_frozen_roles_and_explicit_replication(sandbox,monkeypatch):
    prior(sandbox,monkeypatch)
    body=dict(sandbox,hypothesis='market_resid(60) 的独立预测',families=['residual','downside'],
              research_mode='replicate',replication_reason='核对原公式在同一开发快照上的一致性')
    run=mw.register(body)
    folder=mw.directory(run['id'])
    p=mw.read(folder/'registration.json')
    group=p['proposal_review']['families']['residual']
    assert group['task']['allowed']==['market_resid(60)']
    assert p['proposal_review']['budget']['requests']==1
    assert 'error' in parse_one(group,'market_resid(80)','改用 market_resid(80) 与原反转信号比较')
    item=parse_one(group,'market_resid(60)','复现 market_resid(60) 并核对原反转基准')
    answer=item['proposal_review']['answer']
    assert item['proposal_review']['actual']['kind']=='复现'
    raw=json.dumps(dict(factors=[dict(review=answer,expression=item['expression'],direction=1,
                                      hypothesis=item['hypothesis'])]))
    mp.once(folder/f"residual-{p['seeds'][0]}-1.response",dict(text=raw,sha256=mp.digest(raw)))
    rows,_=campaign.proposals(folder,p)
    assert len(rows)==18 and rows[0]['role']=='复现' and rows[0]['hypothesis_id']
    assert rows[1]['error']=='budget_skipped'
    assert all(not r.get('hypothesis_id') for r in rows if r['route']!='llm')
    assert all(r.get('role')=='模板对照' for r in rows if r['route']=='template')
    assert sum(bool(r.get('expression')) for r in rows)==3
    assert p['allocations']==[1,0]


def test_old_results_cannot_leak_and_blind_isolated(sandbox,monkeypatch):
    from certalpha import research_gate as gate
    s=prior(sandbox,monkeypatch)
    def group(**kw):
        return preview(sandbox,'独立预测 private note',**kw)['families']['residual']
    no_permission=group()
    assert no_permission['task']['prior'] and not no_permission['task']['feedback']
    assert 'market_resid(60)' not in no_permission['task']['allowed']
    ctx=gate.declaration(s['plan'])
    s['data']['research_memory']=ctx
    assert group()['task']['feedback'][0]['diagnoses']==['预筛未通过','ICIR未达标']
    blind=group(research_mode='blind')
    assert not blind['task']['feedback'] and not blind['task']['prior']
    assert 'market_resid(60)' in blind['task']['allowed']
    assert 'ICIR' not in pr.batch_prompt(mp.SYSTEM,blind)
    for key,value in [('holdout_touched',True),('feedback_allowed',False),('label_available','2099-01-01')]:
        s['data']['research_memory']=dict(ctx,**{key:value})
        assert not group()['task']['feedback']


def test_invalid_evidence_and_new_history_stop_before_spend(sandbox,monkeypatch):
    s=prior(sandbox,monkeypatch)
    body=dict(sandbox,hypothesis='market_resid(80) 预测能力',families=['residual','downside'])
    job=mw.register(body)
    first=next(x for x in mw.catalog()['jobs'] if x['id']==job['id'])
    monkeypatch.setattr(campaign,'propose',lambda *a:pytest.fail('provider should not run'))
    s['attempts'].append(dict(s['attempts'][0],expression='market_resid(80)',id='new'))
    with pytest.raises(ValueError,match='重复'):
        mw.work(first['id'],first['sha'])
    def broken(_):
        raise ValueError('bad seal')
    monkeypatch.setattr(metrics,'read_study',broken)
    assert mw.register(body,preview=True)['budget']['decision']=='blocked'
    with pytest.raises(ValueError,match='复核'):
        mw.register(body)


def test_unresolved_settlement_cannot_use_replication_override(sandbox,monkeypatch):
    prior(sandbox,monkeypatch)
    blocked=dict(kind='matched_turnover',ref='old',reason='非整股分配缺证',test='换手',outcome='blocked',hypothesis='test')
    monkeypatch.setattr(pr,'_extensions',lambda *_:[('market_resid(60)',blocked)])
    r=preview(sandbox,'market_resid(60) 换手匹配',research_mode='replicate',
              replication_reason='核对原始数据的交易结算情况')
    assert r['budget']['requests']==0 and '结算凭证' in r['budget']['reasons'][0]
    with pytest.raises(ValueError,match='预算'):
        mp.request(mw.RUNS,'residual',fake_client([]),23,review=r['families']['residual'])


def test_bad_child_receipt_cannot_be_treated_as_no_prior_attempt(sandbox,monkeypatch):
    from certalpha import next_hypotheses
    read_children=pr._extensions
    s=prior(sandbox,monkeypatch)
    monkeypatch.setattr(pr,'_extensions',read_children)
    monkeypatch.setattr(next_hypotheses,'next_round',lambda _:dict(proposals=[]))
    plan=dict(source=dict(study=s['id']))
    folder=mw.RUNS/'followup_experiments'/pr.digest(plan)
    folder.mkdir(parents=True)
    mp.once(folder/'plan.json',plan)
    mp.once(folder/'result.json',dict(result={},digest='broken'))
    check=preview(sandbox,'market_resid(30) 的预测')
    assert check['omitted']==1 and check['budget']['decision']=='blocked'
    assert 'market_resid(60)' in check['families']['residual']['task']['prior']


def test_single_request_rejects_unchanged_or_wrong_window():
    from certalpha.research_gate import single_delta,check_single_budget
    parent={'expression':'ts_mean(close,60)'}
    review={'expressions':[parent['expression']]}
    with pytest.raises(ValueError,match='父式'):
        check_single_budget(review,'改变窗口',60,[parent])
    with pytest.raises(ValueError,match='完全相同'):
        check_single_budget(review,'ts_mean(close, 60)',None,[])
    with pytest.raises(ValueError,match='窗口'):
        single_delta('ts_mean(close,60)',dict(change='把窗口从60日改到80日'))
    delta=single_delta('ts_mean(close,80)',dict(change='把窗口从60日改到80日'),80,{'from':60,'to':80})
    assert delta['windows']==[80]


def test_only_named_slots_are_funded_end_to_end(sandbox,monkeypatch):
    from scripts import validation_study as v
    plan_body=dict(sandbox,hypothesis='market_resid(30) 独立预测',families=['residual','downside'])
    job=mw.register(plan_body)
    saved,=mw.catalog()['jobs']
    seen=[]
    def stub(folder,plan,notify):
        assert plan['allocations']==[1,0]
        g=plan['proposal_review']['families']['residual']
        item=parse_one(g,'market_resid(30)','改用 market_resid(30) 与原反转信号比较')
        def chat(system,user):
            seen.append(user)
            return json.dumps({'factors':[dict(review=item['proposal_review']['answer'],
                expression=item['expression'],hypothesis=item['hypothesis'],direction=1)]})
        client=fake_client([])
        client.chat=chat
        mp.request(folder,'residual',client,plan['seeds'][0],review=g)
    monkeypatch.setattr(campaign,'propose',stub)
    monkeypatch.setattr(v,'prescreen_with_ic',lambda *a,**kw:(SimpleNamespace(mean_rankic=0,icir=0,
                   coverage=1,turnover=.1,failures=['synthetic'],passed=False),None))
    mw.work(job['id'],saved['sha'])
    study=metrics.read_study(mw.RUNS/'validation_studies'/job['id'])
    assert len(seen)==1 and study['data']['research_memory']['feedback_allowed']
    assert sum(r['status']=='unallocated' for r in study['attempts'])==15
    assert all(r['attempts']==1 and r['failed']==0 for r in study['summary']['routes'].values())
    assert study['plan']['increment_rules']['comparisons']==126
    assert mw.register(plan_body,preview=True)['budget']['decision']=='blocked'
    bad=study['attempts']
    bad[1]['status']='rejected'
    with pytest.raises(ValueError,match='名额'):
        metrics.route_totals(bad,study['plan']['seeds'],3,[1,0])
