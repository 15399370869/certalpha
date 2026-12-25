import numpy as np
import pandas as pd
import pytest

from certalpha import followup as f, followup_runner as runner
from certalpha.statistical_validation import InferencePolicy
from test_next_hypotheses import study,computed


@pytest.fixture
def registered(monkeypatch,tmp_path):
    s = study([computed()])
    s['id']='20261212T111132Z_644e9b26'
    s['data']['panel_sha256']='panel'
    s['plan'].update(warmup='2021-09-01',screen_start='2022-01-01',screen_end='2022-12-30',
                     test_start='2023-01-16',end='2023-07-31',horizon=5,top_n=30,pool=[dict(expression='a')],
                     costs='portfolio_execution@6.0.0',screen='workspace_prescreen@3.0.0',universe='hs300')
    s['plan']['candidates'][0].update(direction=1,expression='specific(60)')
    monkeypatch.setattr(f.mw,'RUNS',tmp_path)
    (tmp_path/'snap').mkdir()
    (tmp_path/'snap/data.json').write_text('{"panel_sha256":"panel"}')
    monkeypatch.setattr(f.mw,'snapshots',lambda:[dict(id='snap',sha='data')])
    monkeypatch.setattr(f,'parent',lambda _:s)
    cards=f.next_round(s)['proposals']
    return s,dict(study=s['id'],proposal=cards[0]['id'],ref='x')


def test_frozen_plan_and_lineage(registered,monkeypatch):
    s,req=registered
    monkeypatch.setattr(f.mw,'spawn_worker',lambda *args:pytest.fail('automatic launch'))
    job=f.handle('compile',req)
    assert job==f.handle('compile',req)
    assert job['state']=='registered' and job['plan']['track']=='组合优化研究'
    assert job['plan']['params']['half_lives']==[1,3,5,10]
    assert job['plan']['evidence']['formula']=='specific(60)'
    folder=f.folder_for(job['id'])
    assert f.verify(folder)==job['plan']
    for invalid in [dict(req,ref='no'),dict(req,proposal='bad'),dict(req,formula='free')]:
        with pytest.raises(ValueError):
            f.handle('compile',invalid)
    req['proposal']=f.next_round(s)['proposals'][1]['id']
    child=f.handle('compile',req)
    assert child['plan']['track']=='Alpha 研究' and 'market_resid(60)' in child['plan']['child']
    assert len(f.catalog(s['id'])['jobs'])==2
    s['seal']['results.json']='changed'
    with pytest.raises(ValueError):
        f.verify(folder)
    (folder/'plan.json').write_text('{}')
    assert f.catalog(s['id'])['invalid']==1


def test_worker_rechecks_and_stops(registered,monkeypatch):
    s,req=registered
    job=f.handle('compile',req)
    out=dict(decision='证据不足')
    monkeypatch.setattr(runner,'compute',lambda *_:out)
    runner.work(job['id'])
    assert f.catalog(s['id'])['jobs'][0]['result']==out
    folder=f.folder_for(job['id'])
    (folder/'result.json').write_text('{"result":{},"digest":"changed"}')
    assert f.catalog(s['id'])['invalid']==1


def test_same_snapshot_with_new_code_does_not_clear_missing_evidence(registered,monkeypatch):
    from scripts import mining_campaign
    _,req=registered
    job=f.handle('compile',req)
    old=f.folder_for(job['id'])
    result=dict(decision='成交受阻',blocked='缺少非整股证据')
    f.mp.once(old/'result.json',dict(result=result,digest=f.digest([job['id'],result])))
    code=mining_campaign.code()
    monkeypatch.setattr(mining_campaign,'code',lambda:dict(code,change='unrelated'))
    another=f.handle('compile',req)
    with pytest.raises(ValueError,match='非整股'):
        f.verify(f.folder_for(another['id']))


def test_locked_calibration(registered):
    _,req=registered
    plan=f.handle('compile',req)['plan']
    dates=pd.bdate_range('2022-01-01','2023-07-31')
    a=pd.DataFrame(np.random.default_rng(1).normal(size=(len(dates),60)),index=dates)
    b=a.ewm(halflife=3,adjust=False).mean()
    _,first=runner.calibrate(dict(baseline=a,augmented=b),plan)
    b.loc['2023':]*=-1
    _,last=runner.calibrate(dict(baseline=a,augmented=b),plan)
    assert first==last and first['half_life']==3


def test_manual_launch_only_bound_plan(registered,monkeypatch):
    from certalpha import autoresearch_web as ar
    _,req=registered
    job=f.handle('compile',req)
    folder=f.folder_for(job['id'])
    body=dict(id=job['id'])
    launches=[]
    def launch(path,module,args):
        launches.append((path,module,args))
        f.mw.state(path,state='running',step='启动')
    monkeypatch.setattr(f.mw,'spawn_worker',launch)
    monkeypatch.setattr(ar,'_active',lambda:'busy')
    with pytest.raises(ValueError,match='运行中'):
        f.handle('start',body)
    monkeypatch.setattr(ar,'_active',lambda:None)
    with pytest.raises(ValueError):
        f.handle('start',dict(body,expression='tampered'))
    with pytest.raises(ValueError):
        f.handle('resume',body)
    f.handle('start',body)
    assert launches==[(folder,'certalpha.followup_runner',[body['id']])]
    with pytest.raises(ValueError):
        f.handle('start',body)
    f.handle('resume',body)
    assert len(launches)==2
    for key in ('../study',None,'0'*63,'a'*65):
        with pytest.raises(ValueError):
            f.folder_for(key)


def test_decisions_separate_prediction_and_trading():
    plan=dict(reason='conditional',minimum=0)
    out=dict(matched=True,risk_ok=True,independent=False,primary=dict(lower=.1,upper=.5))
    assert '独立预测证据不足' in runner.verdict(plan,out)
    assert '方案否决' in runner.verdict(plan,dict(out,risk_ok=False))
    assert '匹配' in runner.verdict(plan,dict(out,matched=False))
    assert '未支持' in runner.verdict(plan,dict(out,primary=dict(lower=-1,upper=0)))
    assert '支持' in runner.verdict(dict(plan,reason='selection'),out)
    assert '补证' in runner.next_step(plan,dict(blocked='交易失败'))
    assert '预筛' in runner.next_step(plan,dict(screen=dict(passed=False,failures=['ICIR=-1'])))
    assert '原风险约束' in runner.next_step(plan,dict(out,risk_ok=False,screen=dict(passed=True)))
    assert '累计交易成本' in runner.next_step(plan,dict(out,decision='未通过',
        screen=dict(passed=True),cost=dict(cost_driven=True)))


def test_pair_block_bootstrap_and_cutoff():
    a=np.random.default_rng(777).normal(size=80)
    args=(InferencePolicy(horizon=5),dict(block=10,draws=1000,seed=1731))
    assert runner.ir_interval(a,a+.3,*args)['lower']>0
    with pytest.raises(ValueError):
        runner.ir_interval(a[:20],a[:20],*args)
    from test_mining_increment import sample
    panel,ind=sample()
    p=dict(reason='weak_signal',direction=1,evidence=dict(formula='downside(10)'),params=dict(min_group=5))
    ind.iloc[:,0]=999
    _,x,_,_=runner.factor(p,panel,ind)
    assert x.iloc[:,0].isna().all()
    pd.testing.assert_frame_equal(x.iloc[:-5],runner.factor(p,panel.iloc[:-5],ind)[1])


def test_synthetic_execution_and_resume(tmp_path):
    from test_portfolio_execution_layer import _panel
    _,panel=_panel(92,40)
    panel.attrs['universe_coverage']=dict(membership_complete=True,source='SYNTHETIC_TEST_ONLY')
    test=panel.iloc[20:]
    dates=test.index
    rng=np.random.default_rng(987)
    scores={k:pd.DataFrame(rng.normal(size=(len(dates),40)),index=dates,columns=panel['close'].columns)
            for k in ('baseline','augmented')}
    plan=dict(config=dict(horizon=5,top_n=10,cash_warmup=True,costs='portfolio_execution@6.0.0'),
              rules=dict(max_extra_drawdown=0,max_extra_turnover=0,min_bp=0),reason='selection')
    cp=f.mw.Checkpoints(tmp_path,'id',lambda *_:None)
    ports=runner.replay(plan,panel,test,[],scores,cp)
    out=runner.evaluate_ports(plan,ports,str(dates[0].date()),InferencePolicy(horizon=5),None)
    assert out['net']['n']==len(dates)-1
    assert out['cost']['net']==pytest.approx(out['cost']['gross']+out['cost']['saved'])
    assert cp('baseline.json',lambda:pytest.fail('duplicate'))==ports['baseline']
    assert f.digest(out)
    with pytest.raises(OSError):
        f.mw.Checkpoints(tmp_path,'changed',lambda *_:None)('baseline.json',lambda:None)
