"""Offline economic reasoning acceptance. No credentials, accounts, or production ledgers."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import sys
import os

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/simulation_dashboard'))
import review
import economic_inputs as inputs
import economic_evidence as evidence
import economic_mechanisms as rules
import economic_study as study
import economic_store as store
import economic_audit as audit
import economic_iteration as iteration
import economic_views as views
import replay_capitals as supplement


def long_path(tmp_path):
    # Windows sandbox temporary paths may already exceed MAX_PATH before appending a hash.
    if os.name=='nt' and not str(tmp_path).startswith('\\\\?\\'):
        return Path('\\\\?\\'+str(tmp_path.resolve()))
    return tmp_path


def fixture(project):
    """Four overlapping windows. No security identifiers or dates may reach a model."""
    clock=list(pd.bdate_range('2026-01-05',periods=32).strftime('%Y-%m-%d'))
    dates=tuple(clock[1:])
    prior=tuple(clock[:-1])
    names=[f'{600000+i:06d}' for i in range(14)]
    def panel(vals,idx=dates):
        return pd.DataFrame([vals]*len(idx),index=idx,columns=names)
    prices=dict(open=panel([10.]*14),preclose=panel([10.]*14),close=panel([10.]*14))
    sizes=panel([(i+1)*1e8 for i in range(14)],prior)
    sectors=panel(['银行','电子']*7,prior)
    markers=[0,6,12,18]
    for k,v in zip(markers,(.03,-.01,.02,-.09)):
        prices['close'].loc[dates[k],names[:4]]=[10+v*10,10+.5*v*10,10.1,9.9]
    sources=dict(prices=prices,size=sizes,sector=sectors,events=[],prior=prior,dates=dates,sources={'bars':'sample'})
    targets,orders,fills=[],[],[]
    days=[dict(date=d,net_pnl_cents=-3000 if i==0 else 0,equity_cents=97000) for i,d in enumerate(dates)]
    positions=[]
    for i in markers:
        signal=prior[i]
        first=dates[i]
        wanted=[]
        for j,code in enumerate(names[:4]):
            wanted.append(dict(instrument=code,weight=.25))
            positions.append(dict(date=first,instrument=code,market_value_cents=20000))
            outcomes={}
            for h in (1,3,5,10):
                window=dates[i:i+h]
                y=inputs._growth(prices,window)[code]-1
                outcomes[str(h)]=dict(value=float(y),peer=0.,end=window[-1])
            targets.append(dict(instrument=code,sector=sectors.at[signal,code],rank=j+1,
                 signal=signal,first=first,opening_gap=.01 if j%2 else -.01,already_held=False,
                 first_buy=first,buy_indices=[len(fills)],outcomes=outcomes))
            fills.append(dict(instrument=code,exec_date=first,signal_date=signal,side='BUY',commission_cents=10,
                  stamp_tax_cents=0,impact_cents=0,slippage_cents=0,fill_qty=20,fill_price_cents=1000,
                  notional_cents=20000))
        orders.append(dict(signal_date=signal,exec_date=first,targets=wanted))
    facts=[dict(id=k,value=v,label=k,as_of=dates[-1],evidence_ids=['journal']) for k,v in [
        ('factor_rule','private'),('frictions','sample fees'),('fill_summary','private trades'),('day_pnl','day'),
        ('net_return',-.03),('gross',-.0284),('cost_drag',-.0016),('valuation_days',31),('cost',1.6),
        ('stock_gap',0.),('cost_gap',0.)]]
    journal=dict(sha256='f'*64,daily=days,days=orders,positions=positions)
    diag=dict(targets=targets,sources=sources['sources'],parts=dict(market=-2840,execution=-160),events=[])
    ctx=dict(expression='($close-$open)/$open',direction=1,total_fills=len(fills),initial_cash_cents=100000,
             daily=[dict(date=r['date'],pnl_cents=r['net_pnl_cents']) for r in days],fills=fills)
    report=review.finish(dict(kind='historical_replay',scope=dict(account='private',dataset='set',benchmark='benchmark',
           contract_sha256='c'*64,signal_day=prior[0],valuation_day=dates[-1]),facts=facts,diagnosis=diag,
           evidence=[dict(id='journal',locator=journal['sha256'])],replay_context=ctx,model_commentary=None))
    return report,journal,sources


@pytest.fixture
def case(tmp_path):
    report,journal,sources=fixture(tmp_path)
    data=inputs.build_inputs(report,journal,sources,tmp_path)
    return report,data,sources


def empty(report,sources,mechanisms):
    return dict(version=evidence.VERSION,report_sha256=report['report_sha256'],mechanisms=mechanisms,
                records=[],corpus=None,pit={},unavailable='没有合规材料',events={})


def local(case):
    return study.run(*case,fetch=empty)


def test_ledger_reconciliation_and_restricted_child(case):
    bundle=local(case)
    assert study.verify(bundle)
    assert bundle['study']['verified_finding']['cost_cents']==160
    assert iteration.propose(bundle)['buffer']==5
    assert iteration.propose(bundle)['authority']=='development_only'
    assert iteration.propose(bundle)['canonical']=='((close-open)/open)'
    for prop in ('gross','cost_drag','net_return','cost','stock_gap','cost_gap'):
        report=deepcopy(case[0])
        next(r for r in report['facts'] if r['id']==prop)['value']+=.01
        assert study.ledger_finding(report) is None
    report=deepcopy(case[0])
    report['replay_context']['fills'][0]['commission_cents']=-1
    assert study.ledger_finding(report) is None
    report=deepcopy(case[0])
    report['replay_context']['fills'].pop()
    assert study.ledger_finding(report) is None
    bundle['study']['verified_finding']['kind']='model_suspected_reversal'
    with pytest.raises(ValueError):
        iteration.propose(bundle)


def test_delivery_check_rejects_mismatched_journal(tmp_path):
    report,journal,src=fixture(tmp_path)
    journal['sha256']='a'*64
    with pytest.raises(ValueError,match='账本指纹'):
        inputs.build_inputs(report,journal,src,tmp_path)


def test_frozen_daily_calendar_and_targets(tmp_path):
    report,journal,src=fixture(tmp_path)
    bad=dict(src,prior=src['prior'][1:])
    with pytest.raises(ValueError,match='回放范围'):
        inputs.build_inputs(report,journal,bad,tmp_path)
    src['prices']['open'].iloc[0,0]=5.
    with pytest.raises(ValueError,match='重算价格'):
        inputs.build_inputs(report,journal,src,tmp_path)


def test_style_ols_signal_date_peers_only():
    # Synthetic returns are exactly an industry intercept and log-size slope.
    x=pd.Series([3.,1.,2.,3.,4.,5.],index=list('ABCDEF'))
    sector=pd.Series(list('XXXYYY'),index=x.index)
    y=.02*x+sector.map({'X':.1,'Y':-.1})
    y['A']+=.032
    out,n=inputs.neutral_panel(y,np.exp(x),sector,['A'])
    assert n==5 and out['A']['joint']==pytest.approx(.032)
    y['A']+=.07
    assert inputs.neutral_panel(y,np.exp(x),sector,['A'])[0]['A']['joint']==pytest.approx(.102)
    x['A']=np.nan
    assert not inputs.neutral_panel(y,x,sector,['A'])[0]
    assert not inputs.neutral_panel(y,pd.Series(1,index=x.index),sector,['A'])[0]


def test_same_day_coverage_no_future_fill(case):
    report,data,src=case
    assert data['size_coverage']['complete']==4
    assert data['batches'][0]['market']['state']=='unknown'
    assert data['batches'][0]['execution']['distance']==pytest.approx(1-80000/97000)
    assert data['batches'][0]['style']['5']['common']==4
    assert data['batches'][0]['style']['5']['controls']==10
    assert inputs.nonoverlap([dict(r,value=1) for r in [
        dict(first='a',end='b',signal='a'),dict(first='b',end='d',signal='b'),
        dict(first='c',end='e',signal='c')]])[-1]['signal']=='c'


def test_adjusted_delay_and_price_separated():
    prices={k:pd.DataFrame({'a':v},index=['1','2']) for k,v in
            [('open',[10,6]),('close',[10,5.5]),('preclose',[10,5])]}
    target=dict(instrument='a',signal='0',first='1',first_buy='2',buy_indices=[0],already_held=False)
    fill=dict(notional_cents=700,fill_price_cents=700,fill_qty=1,exec_date='2',signal_date='0',instrument='a',side='BUY')
    out=inputs._execution([target],dict(targets=[dict(instrument='a',weight=1)]),{},100,
                          prices,dict(fills=[fill]),['1','2'])
    assert out['ideal']==pytest.approx(.1)
    assert out['delay']==pytest.approx(5.5/6-1.1)
    assert out['price']==pytest.approx(5.5/7-5.5/6)
    assert out['distance']==1 and out['delayed']==1
    fill['instrument']='b'
    with pytest.raises(ValueError,match='实际成交'):
        inputs._execution([target],dict(targets=[dict(instrument='a',weight=1)]),{},100,
                          prices,dict(fills=[fill]),['1','2'])


def test_registered_methods_are_executable(case):
    report,data,_=case
    for name in rules.TOOL_NAMES:
        for h in rules.periods(name):
            check=rules.check(report,data,dict(tool=name,days=h,direction=-1,mechanism='pressure'),'A')
            assert len(check['rows'])==4 and check['status'] in study.STATUS
            if name=='entry_delay':
                assert 'coverage' in check['issues']
            if name=='regime_spread':
                assert 'coverage' in check['issues'] and check['supporting'] is None


def test_two_mechanisms_before_tools_and_unobservable_claims(case):
    cards=rules.mechanism_cards(study.local_mechanisms(case[0]))
    assert cards[0]['mechanism']=='pressure' and cards[1]['mechanism']=='continuation'
    example=dict(cards[0],actor='高频量化基金',funding='程序交易账户的日内回转资金',
                 transmission='开盘买入并在收盘前卖出，持续抬高价格',abandon_if='开盘后半小时内有新利好消息')
    assert {'settlement','intraday','ownership'}<=set(audit.inspect_card(example))
    assert 'settlement' not in audit.inspect_card(dict(example,transmission='用已交收底仓卖出股票降低价格'))
    assert 'direction' in audit.inspect_card(dict(cards[0],transmission='买盘导致价格持续上涨'))
    assert not rules.probes(cards,[dict(tool='rank_spread',days=3),dict(tool='rank_spread',days=3)]).get('A_persistence_1')
    d=audit.crossed(case[0]['diagnosis']['targets'])
    assert len(d['rows'])==4 and d['rank']['valid']==4


@pytest.mark.parametrize('field,bad',[('actor','跑输同行了吗'),('friction','排名持续落后于同行吗'),
    ('funding','一些变化很大'),('transmission','未来肯定能够保证盈利'),('invalid_when','有变化'),
    ('abandon_if','本期一定跑赢3个百分点')])
def test_reject_shallow_or_fabricated_claims(case,field,bad):
    obj=study.local_mechanisms(case[0])
    obj['hypotheses'][0][field]=bad
    with pytest.raises(ValueError):
        rules.mechanism_cards(obj)


def test_same_direction_relabel_and_unknown_tool(case):
    obj=study.local_mechanisms(case[0])
    obj['hypotheses'][1]['mechanism']='opening'
    cards=rules.mechanism_cards(obj)
    a=dict(tool='rank_spread',days=1)
    with pytest.raises(ValueError):
        rules.plan_tests(cards,dict(A=a,B=a))
    for name,h in [('new_unbound',1),('horizon_change',1),('gap_spread',True),('gap_spread',99)]:
        with pytest.raises(ValueError):
            rules.test_spec(cards[0],dict(tool=name,days=h))
    with pytest.raises(ValueError,match='重复'):
        study._parse('{"priority":"A","priority":"B"}')


class Recorded:
    model=last_model='offline'
    def __init__(self,role,actions,calls):
        self.task={'task_id':role}
        self.actions=actions
        self.calls=calls

    def chat(self,system,user):
        n=len(self.calls)
        assert n<5 and ('critic' if n==3 else 'author')==self.task['task_id']
        assert not any(t in user for t in ['600001','client','2026-','private','title','excerpt','url','fill_price','account'])
        value=json.loads(user)
        if n==0:
            assert 'tools' not in value and 'checks' not in value
        if n==3:
            assert not {'provisional','proposals','priority','counter'}&value.keys()
        self.calls.append(value)
        return json.dumps(self.actions[n],ensure_ascii=False)


def record(case):
    actions=local(case)['study']['actions']
    calls=[]
    author=Recorded('author',actions,calls)
    critic=Recorded('critic',actions,calls)
    return author,critic,calls


def test_independent_critic_budget_and_evidence_binding(case):
    a,b,calls=record(case)
    with pytest.raises(ValueError):
        study.run(*case,author=a,opponent=a,fetch=empty)
    assert not calls
    result=study.run(*case,author=a,opponent=b,fetch=empty)
    assert len(calls)==5 and study.verify(result) and len(calls)==5
    for mutation in ('role','task','request_sha256'):
        forged=deepcopy(result)
        forged['calls'][3][mutation]='author'
        with pytest.raises(ValueError):
            study.verify(forged)
    result['study']['actions'][3]['objection']='guaranteed'
    with pytest.raises(ValueError):
        study.verify(result)


def test_critic_does_not_promote_unstable_or_incomplete_proof(case):
    bundle=local(case)
    s=bundle['study']
    menu=study.critic_menu(s['checks'],bundle['inputs'],bundle['packet'])
    for p in ('A','B'):
        checks=deepcopy(s['checks'])
        checks[ord(p)-65]['status']='insufficient'
        a=s['actions']
        result=study.review_decision(s['cards'],checks,a[2],a[3],dict(a[4],priority=p),menu)
        assert result['limited'] and result['priority']=='undecided'
        assert result['causality']=='NOT_ESTABLISHED'
    bundle['study']['checks'][0]['mean']=.7
    with pytest.raises(ValueError):
        study.verify(bundle)


def test_too_few_cohorts_no_calls(case):
    a,b,calls=record(case)
    case[1]['baseline']['groups']=0
    with pytest.raises(ValueError):
        study.run(*case,author=a,opponent=b,fetch=empty)
    assert not calls


def test_isolated_append_only_memory_and_download(case,tmp_path):
    b=local(case)
    key,added=store.save(tmp_path,b)
    assert added and store.save(tmp_path,b)==(key,False)
    assert store.read(tmp_path,key)==b
    assert store.history(tmp_path,case[0])[0]['match']
    assert not store.prior(tmp_path,b)
    memo=store.memory(b)
    assert memo['category']=='带条件的实验观察' and memo['scope']['dataset']=='set'
    other=deepcopy(b)
    other['report']['scope']['benchmark']='different'
    assert store.context_key(other)!=store.context_key(b)
    path=tmp_path/supplement.LOCATION
    path.mkdir(parents=True)
    (path/'active.txt').write_text('a'*64,encoding='ascii')
    assert not store.history(tmp_path,case[0])[0]['match']
    output=views.markdown(b)
    for word in ('反方复核','资金从哪里来','可交易起点','预期','带条件的实验观察','证据目录','正式准入依据'):
        assert word in output
    assert 'private trades' not in output
    with sqlite3.connect(tmp_path/store.DB) as con:
        con.execute("UPDATE assessments SET memory='{}'")
    with pytest.raises(ValueError,match='经济复核'):
        store.read(tmp_path,key)
    with pytest.raises(ValueError):
        store.read(tmp_path,'../')


def test_constrained_trial_identity_and_target_counts(case):
    prop=iteration.propose(local(case))
    assert iteration.trial_id(prop)==iteration.trial_id(dict(prop,prose='different'))
    assert iteration.trial_id(prop)!=iteration.trial_id(dict(prop,direction=-1))
    assert iteration.CONFIG['budget']==1 and iteration.CONFIG['end']<'2023-09-01'
    signal=pd.DataFrame([[6,5,3,1],[3,5,6,1],[1,6,5,3]],index=pd.date_range('2022-01-01',periods=3))
    out=iteration.target_diagnostic(signal,dict(top_n=2,horizon=1),1)
    assert out['slots']==4 and out['by_date'][0]['baseline']==1 and out['by_date'][0]['augmented']==0
    assert out['by_date'][1]['augmented']==1
    with pytest.raises(ValueError,match='名额'):
        iteration.target_diagnostic(signal,dict(top_n=5,horizon=1),1)


def test_blocked_or_reserved_experiment_is_not_topped_up(case,tmp_path):
    tmp_path=long_path(tmp_path)
    bundle=local(case)
    trial=iteration.trial_id(iteration.propose(bundle))
    path=tmp_path/iteration.EXPERIMENTS/trial
    path.mkdir(parents=True)
    assert iteration.result(tmp_path,bundle)['state']=='RESERVED'
    iteration.write_once(path/'receipt.json',{'trial':trial,'files':{}})
    with pytest.raises(FileExistsError):
        iteration.write_once(path/'receipt.json',{'replacement':True})
    with pytest.raises(ValueError,match='不完整'):
        iteration.result(tmp_path,bundle)


@pytest.mark.parametrize('instant,ok',[
    ('2026-01-05T15:00:00+08:00',True),('2026-01-05T07:00:01Z',False),
    ('2026-01-05',False),('2026-01-01T13:00:00',False),(None,False),('bad',False)])
def test_information_cutoff_before_ranking(instant,ok):
    assert evidence.known(instant,'2026-01-05') is ok


def test_literature_permissions_future_and_direction(case):
    day=case[0]['scope']['signal_day']
    calls=[]
    def entry(doc,when):
        return dict(doc=doc,permissions={'exploratory_context':True},available_at=when,heading=doc,
                    document_sha256='d'*64,excerpt='本地片段',char_start=2,char_end=6,chunk_id=doc,
                    retrieval_confidence='strong',availability_receipt=dict(available_at=when,document_sha256='d'*64))
    def retrieve(q,index,**kw):
        calls.append(kw['as_of'])
        early=entry('papermine_current','2026-01-05T14:59:00+08:00')
        denied=dict(early,permissions={'exploratory_context':False},chunk_id='forbidden')
        wrong=dict(early,document_sha256='e'*64,chunk_id='mismatch')
        return dict(entries=[early,entry('ht_pending',None),entry('gf_late','2026-01-05T15:01:00+08:00'),denied,wrong])
    codes=['pressure','continuation']
    records,_=evidence.literature(object(),codes,[day],retrieve=retrieve)
    assert set(calls)=={None,day+'T15:00:00+08:00'}
    eligible=[r for r in records if r['scope']=='signal']
    assert len(eligible)==1 and eligible[0]['doc']=='papermine_current'
    assert not any(r['chunk']=='forbidden' for r in records)
    packet=dict(empty(case[0],{},codes),records=records)
    evidence.verify_packet(packet,case[0],codes)
    x=evidence.summary(packet)
    assert x['directions']['pressure']==dict(support=1,oppose=1,shared=1)
    assert '片段' not in str(x)
    tampered=deepcopy(eligible[0])
    tampered.pop('ref')
    tampered['available']='2026-01-05T15:00:01+08:00'
    packet['records']=[evidence._reference(tampered)]
    with pytest.raises(ValueError,match='信号'):
        evidence.verify_packet(packet,case[0],codes)


def test_announcement_scope_and_collisions(case):
    report,_,src=case
    day=report['scope']['signal_day']
    e=dict(stock='600000',first_seen=day+'T05:00:00Z',id='one',published_day=day,title='减持公告',
           url='https://static.cninfo.com.cn/finalpage/one.pdf')
    src['events']=[e,e,dict(e,id='late',first_seen=day+'T08:00:00Z'),
                   dict(e,id='bad',url='https://static.cninfo.com.cn.untrusted.test/test'),
                   dict(e,id='peer',stock='600008'),dict(e,id='conflict'),dict(e,id='conflict',title='冲突')]
    records,details=evidence.events(report,src,[day])
    assert details['conflicting']==1
    assert set(r['doc'] for r in records)=={'one','peer'}
    assert {r['kind'] for r in records}=={'announcement','industry'}
    packet=dict(empty(report,src,['style','liquidity']),records=records)
    evidence.verify_packet(packet,report,['style','liquidity'])
    result=audit.event_links(dict(report=report,packet=packet))
    assert result['announcements'][0]['rank']==1
    assert result['industries'][0]['issuers']==1 and not result['industries'][0]['cluster']


def test_capital_supplement_integrity_and_unit(tmp_path):
    root=long_path(tmp_path)
    df=pd.DataFrame([dict(Stkcd='1',Trddt='2026-11-10',Dsmvosd=123.)])
    prior=('2026-11-09','2026-11-10','2026-11-11')
    orig=pd.DataFrame({'000001':[999.,np.nan,np.nan]},index=prior)
    manifest=supplement.publish(root,df,dict(rows=1,source='fixture'))
    panel,receipt,_,warning=inputs.size_panel(root,dict(size=orig),prior)
    assert not warning and receipt['unit']=='thousand_yuan'
    assert panel.loc[prior[1],'000001']==123000 and pd.isna(panel.loc[prior[2],'000001'])
    orig.loc[prior[1],'000001']=765.
    assert inputs.size_panel(root,dict(size=orig),prior)[3]
    path=root/supplement.LOCATION/(manifest['sha256']+'.parquet')
    path.write_bytes(b'incorrect')
    with pytest.raises(ValueError,match='变更'):
        supplement.load(root)
    with pytest.raises(ValueError,match='重复'):
        supplement.normalize(pd.concat([df,df]))


def test_capital_missing_page_or_wrong_date_never_published(monkeypatch):
    start,end='2026-11-03','2026-12-08'
    def wrong(path,payload,headers):
        if path.endswith('Count'):
            return 2
        return dict(previewDatas=[{**dict.fromkeys(supplement.FIELDS,1),'Trddt':start}])
    monkeypatch.setattr(supplement,'_request',wrong)
    with pytest.raises(ValueError,match='行数'):
        supplement.fetch({},start,end)


def test_legacy_or_future_account_never_runs(case):
    bad=deepcopy(case[0])
    bad['kind']='prospective'
    with pytest.raises(ValueError):
        study.validate_inputs(bad,case[1])
    bad=deepcopy(case[1])
    bad['batches'][0]['style']['5']['end']='2100-01-01'
    with pytest.raises(ValueError):
        study.validate_inputs(case[0],bad)


def test_streamlit_archive_reopens_without_network(case,tmp_path):
    from streamlit.testing.v1 import AppTest
    root=long_path(tmp_path)
    b=local(case)
    key=store.save(root,b)[0]
    src="""
from pathlib import Path
import economic_store,economic_ui
from unittest.mock import patch
project=Path(__ROOT__)
b=economic_store.read(project,__KEY__)
with patch('certalpha.task_llm.client',side_effect=AssertionError('no paid requests')) as llm:
    economic_ui.render_economics(b['report'],project,'test',{'present':True},{'present':True})
    assert not llm.called
""".replace('__ROOT__',repr(str(root))).replace('__KEY__',repr(key))
    app=AppTest.from_string(src,default_timeout=60).run()
    assert not app.exception and len(app.tabs)==5 and len(app.get('download_button'))==2
    assert len(app.dataframe)>=9
    mode=next(x for x in app.radio if x.label=='研究方法')
    mode.set_value('模型研究与独立反方').run()
    assert not app.exception and any(b.label=='开始五步模型研究' for b in app.button)


def test_grouped_industry_disclosures_preserve_time_and_identity(case,tmp_path):
    import economic_controls as controls
    b=local(case)
    report,_,src=case
    days=[r['signal'] for r in b['inputs']['batches']]
    day=days[0]
    def notice(code,uid,stamp='14:00'):
        return dict(id=uid,stock=code,title='增持公告',published_day=day,first_seen=day+'T'+stamp+':00+08:00',
                    url='https://static.cninfo.com.cn/finalpage/'+uid+'.PDF')
    src['events']=[notice('600004','one'),notice('600004','two'),notice('600006','three','15:01')]
    assert not controls.clusters(b,src)
    src['events'].append(notice('600008','four'))
    result=controls.clusters(b,src)
    assert len(result)==1 and len(result[0]['issuers'])==2
    assert result[0]['targets']==['600000','600002']
    with pytest.raises(ValueError,match='不一致'):
        controls.build(b,src)
    def fetch(r,s,m):
        records,stats=evidence.events(r,s,days)
        return dict(empty(r,s,m),records=records,events=stats)
    b=study.run(*case,fetch=fetch)
    store.save(tmp_path,b)
    extra=controls.build(b,src,project=tmp_path)
    controls.save(tmp_path,b,extra)
    assert controls.read(tmp_path,b)==extra
    assert '行业披露分组' in views.markdown(b,None,extra)
    data=deepcopy(extra)
    data['groups'][0]['issuers'][0]['first_seen']=day+'T18:00:00+08:00'
    with pytest.raises(ValueError):
        controls.validate(b,data)


def test_registered_supplement_cannot_replace_original_market(case,tmp_path):
    import economic_controls as controls
    from hashlib import sha256
    b=local(case)
    day=b['inputs']['batches'][0]['signal']
    d=tmp_path/'data_csmar/TRD_Dalyr'
    d.mkdir(parents=True)
    path=d/'2026_p000.parquet'
    frame=pd.DataFrame({'Trddt':[day]*3,'Stkcd':['600000','600001','999999'],
                        'Clsprc':[11.,9.,100.],'PreClosePrice':[10.,10.,1.]})
    frame.to_parquet(path)
    b['inputs']['sources']['size']={path.name:sha256(path.read_bytes()).hexdigest()}
    extra=controls.supplement_market(tmp_path,b,case[2])
    assert extra[day]['count']==2 and extra[day]['breadth']==.5
    assert extra[day]['state']=='narrow'
    assert b['inputs']['batches'][0]['market']['state']=='unknown'
    assert len(controls.regimes(b,{'market':extra}))==4
    path.write_bytes(b'invalid')
    with pytest.raises(ValueError,match='版本'):
        controls.supplement_market(tmp_path,b,case[2])


def test_same_report_no_simulated_trial_registration(case,tmp_path):
    b=local(case)
    key=store.save(tmp_path,b)[0]
    with pytest.raises(ValueError,match='当前工作区'):
        iteration.start(tmp_path,key)
    assert not (tmp_path/iteration.EXPERIMENTS).exists()


def test_later_conflict_does_not_erase_an_earlier_signal(case):
    report,data,source=case
    early,later=[b['signal'] for b in data['batches'][:2]]
    row=dict(id='one',stock='600000',title='增持公告',published_day=early,
             first_seen=early+'T14:30:00+08:00',url='https://static.cninfo.com.cn/test.pdf')
    updated=dict(row,title='减持公告',first_seen=later+'T09:00:00+08:00',published_day=later)
    before,_=evidence.events(report,dict(source,events=[row]),[early])
    results,counts=evidence.events(report,dict(source,events=[row,updated]),[early,later])
    assert before and results==before and counts['conflicting']==1


def test_economic_design_before_tools_observability(case):
    from economic_study import DESIGN_PROMPT
    assert '可卖约束' in DESIGN_PROMPT and '日频观察' in DESIGN_PROMPT
    assert '不能假定当日新买入' in DESIGN_PROMPT
    assert '相反方向预期' in DESIGN_PROMPT


def test_offline_delivery_html_and_audit(case,tmp_path):
    import economic_report
    import verify_economic_study
    b=local(case)
    key=store.save(tmp_path,b)[0]
    content=economic_report.html(b)
    assert 'default-src' in content and content.count('<section id=')==5
    assert '核对账本金额' in content and '只读报告' in content
    body=economic_report.grid([{'测试':'<script>bad()</script>'}])
    assert '<script>' not in body and '&lt;script&gt;' in body
    info=verify_economic_study.audit_replay(tmp_path,key,receipts=True)
    assert info['transport']==dict(attempts=0,mode='local')
    assert not (tmp_path/iteration.EXPERIMENTS).exists()


def test_rag_role_cannot_be_reversed_by_regenerating_id(case):
    report,_,_=case
    codes=['pressure','opening']
    e=dict(kind='paper',doc='papermine_evidence',scope='signal',signal=report['scope']['signal_day'],
           available='2026-01-01T09:00:00+08:00',chunk='source',query=['momentum'],
           document_sha256='b'*64,roles=[['pressure','support']],excerpt='片段',excerpt_sha256=inputs.digest('片段'))
    packet=dict(empty(report,{},codes),records=[evidence._reference(e)])
    with pytest.raises(ValueError,match='检索方向'):
        evidence.verify_packet(packet,report,codes)
    e['roles']=[['pressure','oppose']]
    packet['records']=[evidence._reference(e)]
    evidence.verify_packet(packet,report,codes)


def test_end_to_end_local_and_scripted_ui_generation(tmp_path):
    from streamlit.testing.v1 import AppTest
    # Open a clean account, exercise the local button, switch to an inert two-role
    # client, generate once and switch archives. All writes stay in pytest's directory.
    src="""
import sys
import streamlit as st
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path.cwd()/'tests'))
from test_economic_research import fixture,empty,record
from economic_ui import render_economics
import economic_store as archive
import economic_study as study
import economic_inputs as calc
project=Path(__ROOT__)
report,journal,sources=fixture(project)
data=calc.build_inputs(report,journal,sources,project)
author,critic,calls=record((report,data,sources))
real=study.run
def run(*args,**kwargs):
    kwargs.setdefault('fetch',empty)
    return real(*args,**kwargs)
with patch('economic_ui.study.run',side_effect=run),patch('economic_ui.configured_settings',return_value={}),patch('economic_ui.study.clients',return_value=(author,critic)),patch('certalpha.task_llm.client',side_effect=AssertionError('no network')):
    render_economics(report,project,'flow',journal,sources)
    assert len(calls) in (0,5)
""".replace('__ROOT__',repr(str(tmp_path)))
    app=AppTest.from_string(src,default_timeout=65).run()
    assert not app.exception
    next(x for x in app.button if x.label=='开始本地复核').click().run()
    assert not app.exception and len(app.tabs)==5
    next(x for x in app.radio if x.label=='研究方法').set_value('模型研究与独立反方').run()
    next(x for x in app.button if x.label=='开始五步模型研究').click().run()
    assert not app.exception and len(app.get('download_button'))==2
    report,_,_=fixture(tmp_path)
    saved=store.history(tmp_path,report)
    assert len(saved)==2 and [x['engine'] for x in saved]==['model','local'], [w.value for w in app.warning]
    assert len(store.read(tmp_path,saved[0]['key'])['calls'])==5
    next(x for x in app.selectbox if x.label.startswith('已保存研究')).set_value(saved[1]['key']).run()
    assert not app.exception and len(store.history(tmp_path,report))==2


def test_local_rubric_unchanged_after_passive_review(case):
    b=local(case)
    old=inputs.digest(b)
    panel=audit.audit(b)
    assert panel['authority']=='observation_only'
    assert inputs.digest(b)==old
    model=deepcopy(b)
    model['study']['review']['priority']='A'
    model['study']['cards'][0]['transmission']='日内买入并在当天卖出形成价格反转'
    assert audit.audit(model)['priority']=='undecided'


def test_synthetic_paired_execution_branch_only():
    """Synthetic fixtures exercise the success path without touching a research ledger."""
    from test_portfolio_execution_layer import _panel
    from certalpha.followup_runner import buffered,replay
    from scripts import validation_study as v
    from certalpha.mining_review import attribution
    from certalpha.mining_increment import bound,net_series
    from certalpha.statistical_validation import InferencePolicy
    cfg=iteration.CONFIG
    sample,panel=_panel(n_days=102,n_stocks=40)
    test=panel.iloc[20:]
    rng=np.random.default_rng(22)
    scores=pd.DataFrame(rng.random((len(test),40)),index=test.index,columns=sample.columns)
    arms=dict(baseline=scores,augmented=buffered(scores,cfg,5))
    pair=replay(dict(config=cfg),panel,test,[],arms,lambda name,fn:fn())
    start=str(test.index[0].date())
    metrics=v.study.paired_execution(pair,evaluation_start=start)
    x=attribution(pair)
    assert abs(x['net']-x['gross']-x['saved'])<=1e-9
    daily=net_series(pair['augmented'],start)-net_series(pair['baseline'],start)
    interval=bound(daily,InferencePolicy(horizon=5,lag=5,alpha=.05,min_obs=60))
    assert interval['n']==81 and metrics['baseline']['journal']!=metrics['augmented']['journal']






