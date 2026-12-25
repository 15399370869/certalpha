import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/simulation_dashboard'))
import attribution_research as research


def target(day, code, value):
    return dict(signal=day,instrument=code,rank=1 if code=='a' else 2,first_buy=None,opening_gap=.01,
                outcomes={str(h):dict(value=value,peer=0) for h in (1,3,5,10)})


def sample():
    rows=[target('2026-01-01','a',-.06),target('2026-01-01','b',-.02),target('2026-01-07','a',.03),
          target('2026-01-15','b',.5)]
    del rows[-1]['outcomes']['10']
    return rows


def test_membership_and_whole_batch_deletion():
    result=research.batch_analysis(sample())
    assert result['count']==3
    assert result['means']['10']==pytest.approx(-.05/3)
    a,b,c=result['batches']
    assert a['removed']['10']==pytest.approx(.03)
    assert b['removed']['10']==pytest.approx(-.04)
    assert c['count']==0 and c['removed']['10'] is None
    assert result['flips']['10']==['2026-01-01']
    assert research.batch_analysis(sample()[:2])['batches'][0]['removed']['10'] is None
    assert research.batch_analysis([])['means']['10'] is None


def test_never_use_missing_peers_or_duplicates():
    rows=sample()
    rows[0]['outcomes']['5']['peer']=None
    assert research.batch_analysis(rows)['count']==2
    with pytest.raises(ValueError):
        research.batch_analysis(rows+[rows[1]])


def actions():
    return [
        dict(tests=[
            dict(tool='persistence',days=10,prediction='positive',question='持续买盘是否带来相对同行的优势？'),
            dict(tool='rank_spread',days=5,prediction='negative',question='高排名股票是否出现更强的价格反转？')]),
        dict(challenge='A',test=dict(tool='persistence',days=1,prediction='positive',question='若有买盘延续，首日是否已跑赢同行？')),
        dict(focus='undecided',evidence='BATCH',next='more_batches')]


class Scripted:
    model=last_model='offline'
    def __init__(self):
        self.calls=[]
    def chat(self,system,user):
        packet=json.loads(user)
        assert 'order_id' not in user and 'http' not in user and 'private' not in user
        n=len(self.calls)
        if n==0:
            assert 'results' not in packet
        else:
            assert len(packet['results'])==n+1
            assert packet['baseline']['groups']>=2
            assert packet['results'][0]['valid']>=2
        self.calls.append(packet)
        return json.dumps(actions()[n],ensure_ascii=False)


def report_fixture():
    from review import finish
    facts=[dict(id=k,value=v,label=k,as_of='2026-02-01',evidence_ids=['journal']) for k,v in [
        ('factor_rule','formula'),('frictions','cost'),('fill_summary','fills'),('day_pnl','day'),
        ('net_return',.02),('valuation_days',21),('cost',0)]]
    return finish(dict(kind='historical_replay',scope=dict(account='factor'),
                       facts=facts,replay_context=dict(expression='test',direction=1,total_fills=2),
                       diagnosis=dict(targets=sample()),model_commentary=None))


def test_model_reads_results_replays_and_rejects_forgery(tmp_path):
    import review, review_store
    report=report_fixture()
    calls=Scripted()
    steps=[]
    result=review.inquire_attribution(report,calls,deep=True,progress=steps.append)
    assert result['subagent']['role']=='stock-inquiry' and len(calls.calls)==3 and len(steps)==6
    study=result['research']
    assert study['checks'][0]['status']=='逐批剔除会变号'
    assert study['checks'][1]['valid']==1
    assert study['checks'][0]['mean']==pytest.approx(-.005)
    assert study['baseline']['means']['10']==pytest.approx(-.05/3)
    assert '目前不宜' in study['conclusion']
    full=dict(report,model_commentary=result)
    db=tmp_path/'test.sqlite3'
    review_store.save(db,full)
    assert review_store.records(db)[0]['report']==full
    assert '问股深度研究' in '\n'.join(research.research_markdown(full))
    study['checks'][0]['mean']=123
    with pytest.raises(ValueError,match='检验结果'):
        review_store.verify(full)


@pytest.mark.parametrize('bad',[{'days':2},{'tool':'run_shell'},{'days':True},{'prediction':'maybe'},
                                {'path':'private'},{'question':'已经证明收益为10%' }])
def test_no_free_tool_or_number(bad):
    plan=actions()
    plan[0]['tests'][0].update(bad)
    with pytest.raises(ValueError):
        research.reconstruct(report_fixture(),plan)


def test_reject_unrelated_probe_and_unbound_conclusion():
    plan=actions()
    plan[1]['test']['tool']='gap_spread'
    with pytest.raises(ValueError,match='保持'):
        research.reconstruct(report_fixture(),plan)
    plan=actions()
    plan[2]['focus']='outside'
    with pytest.raises(ValueError,match='引用'):
        research.reconstruct(report_fixture(),plan)


def test_no_model_on_insufficient_batches():
    report=report_fixture()
    report['diagnosis']['targets']=sample()[:2]
    client=Scripted()
    with pytest.raises(ValueError,match='不足'):
        research.investigate(report,client)
    assert client.calls==[]


def test_same_batch_contrasts_and_reversal():
    report=report_fixture()
    targets=report['diagnosis']['targets']
    for t in targets:
        t['outcomes']['1']['value']=.04
    targets[1].update(first_buy='2026-01-02',opening_gap=-.01)
    study=research.reconstruct(report,actions())
    assert '更换持有期限后均值变号' in study['conclusion']
    for tool,expected in [('gap_spread',-.04),('fill_spread',.04),('horizon_change',-.045)]:
        plan=actions()
        plan[0]['tests'][1].update(tool=tool,days=10)
        assert research.reconstruct(report,plan)['checks'][1]['mean']==pytest.approx(expected)


def test_reload_does_not_cross_accounts_benchmarks_or_modified_facts(tmp_path):
    import sqlite3
    import review, review_store
    db=tmp_path/'isolated.sqlite3'
    report=report_fixture()
    assert review_store.latest_research(db,report) is None and not db.exists()
    review_store.save(db,report)
    assert review_store.latest_research(db,report) is None
    full=dict(report,model_commentary=review.inquire_attribution(report,Scripted(),deep=True))
    ident,created=review_store.save(db,full)
    assert created and review_store.save(db,full)==(ident,False)
    assert review_store.latest_research(db,report)==full
    for k,v in [('account','another'),('benchmark','new'),('valuation_day','2026-02-23')]:
        other={k:v for k,v in report.items() if k!='report_sha256'}
        other['scope']=dict(report['scope'],**{k:v})
        assert review_store.latest_research(db,review.finish(other)) is None
    with sqlite3.connect(db) as archive:
        archive.execute("UPDATE reports SET body=json_set(body,'$.model_commentary.research.reason','wrong') WHERE id=?",(ident,))
    with pytest.raises(ValueError,match='指纹'):
        review_store.latest_research(db,report)


def test_feedback_cycle_is_bounded_and_never_retries_invalid_actions():
    import review
    for stop in range(3):
        class Broken(Scripted):
            def chat(self,system,user):
                response=super().chat(system,user)
                return 'not json' if len(self.calls)==stop+1 else response
        failed=Broken()
        with pytest.raises(ValueError):
            review.inquire_attribution(report_fixture(),failed,deep=True)
        assert len(failed.calls)==stop+1
    plan=actions()
    plan[1]['test']=plan[0]['tests'][0]
    with pytest.raises(ValueError,match='重复'):
        research.reconstruct(report_fixture(),plan)
    plan=actions()
    plan[2]['evidence']='B_COUNTER'  # B has only one usable cohort in this fixture.
    with pytest.raises(ValueError,match='引用'):
        research.reconstruct(report_fixture(),plan)


def test_chart_and_report_show_the_same_exclusion_result():
    import review
    from research_ui import batch_chart
    report=report_fixture()
    note=review.inquire_attribution(report,Scripted(),deep=True)
    study=note['research']
    chart=batch_chart(study['baseline'])
    assert len(chart.data)==8
    assert list(chart.data[-1].x)==pytest.approx([3,-4])
    for i,button in enumerate(chart.layout.updatemenus[0].buttons):
        assert list(button.args[0]['visible'])==[n//2==i for n in range(8)]
    assert batch_chart(research.batch_analysis(sample()[:2])) is None
    text='\n'.join(research.research_markdown(dict(report,model_commentary=note)))
    assert '剔除的信号日|剩余名额' in text and '排名前半均值' in text
    assert '从 -0.50 变为 +3.00 个百分点' in text
    assert '只有' not in research.challenge_summary(study)


def test_challenge_changing_group_needs_two_valid_comparisons():
    plan=actions()
    plan[1]['test'].update(tool='gap_spread',days=10)
    study=research.reconstruct(report_fixture(),plan)
    assert '只有 0 批可比较' in research.challenge_summary(study)
    assert study['checks'][2]['mean'] is None
    assert all(x['removed'] is None for x in study['checks'][2]['by_date'])


def test_deep_client_one_attempt_per_round_and_no_private_records(monkeypatch):
    import review
    from certalpha import task_llm
    calls=Scripted()
    def create(settings,stage,**kwargs):
        assert stage=='stock_inquiry_attribution_research'
        assert kwargs['max_retries']==1 and kwargs['stream'] is False
        assert kwargs['response_format']=={'type':'json_object'}
        return calls
    monkeypatch.setattr(task_llm,'client',create)
    report=report_fixture()
    report.pop('report_sha256')
    report['replay_context']['fills']=[dict(order_id='private-trade')]
    report['diagnosis'].update(events=[dict(title='private-announcement')],sources={'path':'private-file'})
    report['scope']['benchmark_source']={'private':'private-location'}
    report['facts'].append(dict(id='personal',value='private-name',evidence_ids=['journal']))
    review.finish(report)
    client=review.research_client({'model':'offline'})
    study=review.inquire_attribution(report,client,deep=True)['research']
    assert len(calls.calls)==3
    assert calls.calls[1]['results']==study['checks'][:2]
    assert calls.calls[2]['results']==study['checks']
    assert calls.calls[2]['evidence_choices']['BATCH']==study['reason']
    assert 'fills' not in calls.calls[2] and 'personal' not in calls.calls[2]['facts']

