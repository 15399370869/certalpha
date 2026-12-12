from datetime import date
import json
import numpy as np,pandas as pd,pytest
from certalpha.branch_memory import scope_key,select_cases,feedback_record,bind_branch,window_edit
from certalpha.prescreen import prescreen
from certalpha.panel_loader import build_fwd_returns
from certalpha.kb_indexer import build_profile
from certalpha.research_feedback import ResearchFeedback,render_feedback

def test_mature_observations_only(tmp_path):
    ix=pd.bdate_range('2023-05-01',periods=85)
    r=np.random.default_rng(24);p=pd.DataFrame(np.exp(r.normal(0,.01,(85,35)).cumsum(0)),index=ix)
    f=build_fwd_returns(p,5,p);signal=p.rolling(12).mean()
    res=prescreen(lambda _:signal,p,f,info_metrics=False)
    key=scope_key('csmar','hs300')
    memory=feedback_record(res,ix,5,key)
    assert memory['metric_interval']==dict(start=str(ix[11].date()),end=str(ix[-6].date()))
    assert memory['label_available']==str(ix[-1].date())
    hist=tmp_path/'history.jsonl';rows=[]
    for name,kind,mem in [('parent','prescreen',memory),('sealed','confirm',memory),('old','prescreen',{}),('blocked','prescreen',dict(memory,feedback_allowed=False))]:
        d=tmp_path/name;d.mkdir()
        (d/'report_snapshot.json').write_text(json.dumps(dict(runId=name,data=dict(start=str(ix[0].date()),end=str(ix[-1].date()),universe='hs300',source='csmar'),
            fingerprints=dict(code='code',data='data',protocol='protocol',protocol_version='1',protocol_name='test'),research_memory=mem)))
        rows.append(dict(runId=name,kind=kind,status='rejected',evaluated=True,factor={'family':'reversal','expression':'rank(delay(close,12)/close)'},metrics={'rankic':res.mean_rankic,'coverage':.98,'sharpe':99}))
    hist.write_text('\n'.join(map(json.dumps,rows)))
    profile=build_profile(history_path=str(hist))
    assert len(profile['quarantined_observations'])==3
    assert select_cases(profile,key,str(ix[-2].date()))==[]
    assert select_cases(profile,dict(key,universe='zz1000'),str(ix[-1].date()))==[]
    selected=select_cases(profile,key,str(ix[-1].date()));assert [x['run_id'] for x in selected]==['parent']
    x=selected[0];assert x['metrics']=={'rankic':res.mean_rankic}
    from certalpha.branch_memory import iteration_references
    _,_, preview=iteration_references(hist, 'csmar','hs300',asof=str(ix[-1].date()))
    row,=preview['cases']
    assert row['rankic']==res.mean_rankic and row['icir'] is None
    assert (row['metric_start'],row['metric_end'])==tuple(memory['metric_interval'][k] for k in ('start','end'))

    feedback=ResearchFeedback('parent',partition='exploration',scope=x['context'],metrics=x['metrics'],evidence_ids=['parent'])
    assert json.loads(render_feedback([feedback]))[0]['evidence_ids']==['parent']
def test_branch_contract():
    parent={'run_id':'p','expression':'rank(delay(close,5)/close)','comparison':{},'design':{'direction':1}}
    q=dict(direction=1,branch=dict(parent_run_id='p',expected_metric={'icir':.2},falsifier='ICIR below 0'))
    assert bind_branch([parent],'rank(delay(close,12)/close)',q)['edit']['to']==12
    for expr in ['rank(delay(open,12)/close)','rank(delay(close,5)/close)','rank(delay(close,5)/close)*2']:
        with pytest.raises(ValueError):bind_branch([parent],expr,q)
    with pytest.raises(ValueError):bind_branch([parent],'rank(delay(close,12)/close)',dict(q,direction=-1))
    with pytest.raises(ValueError):bind_branch([parent],'rank(delay(close,12)/close)',dict(q,branch=dict(q['branch'],expected_metric={'foo':.2})))


def test_reference_preview_matches_eligible_parents(tmp_path):
    from certalpha.branch_memory import iteration_references, editable_window
    assert editable_window('rank(delay(close,5)/close)')
    assert not editable_window('rank(close)')
    assert not editable_window('delay(close,0)')
    assert not editable_window(')')
    rows, parents, preview = iteration_references(tmp_path/'empty', 'static', 'all')
    assert rows == parents == preview['cases'] == []
    assert preview['scope']['universe'] == 'hs300_snapshot'
    assert preview['version'] != iteration_references(tmp_path/'empty', 'csmar', 'all')[2]['version']


def test_history_preview_distinguishes_design_interval_and_run(monkeypatch, tmp_path):
    from certalpha.branch_memory import iteration_references
    key = scope_key('csmar', 'hs300')
    def case(ident, direction=1, status='success', horizon=5, start='2020-01-01'):
        return dict(run_id=ident, finished_at=ident, comparison=key, family='test',
                    expression='ts_mean(close,20)', metrics={'rankic': .01}, status=status,
                    design={'direction':direction,'trading_design':{'horizon':horizon}},
                    label_available='2020-06-10', evaluated=True, context=dict(metric_start=start,metric_end='2020-06-01',
                    label_available='2020-06-10',data_source='csmar',universe='hs300',
                    phase='exploration',holdout_touched=False,feedback_allowed=True,exploration_cutoff='2020-06-30'))
    rows = [case('a'), case('b'), case('b'), case('c',-1,'rejected'),
            case('d',horizon=20), case('e',start='2020-03-01')]
    monkeypatch.setattr('certalpha.kb_indexer.build_profile', lambda **_: {'experiment_observations':rows})
    _, _, preview = iteration_references(tmp_path/'history', 'csmar','hs300',asof='2020-06-30')
    cases = preview['cases']
    assert sorted(c['run_id'] for c in cases) == list('bcde')
    by_id = {c['run_id']: c for c in cases}
    assert [(by_id[k]['direction'], by_id[k]['status']) for k in 'bc'] == [(1,'success'),(-1,'rejected')]
    assert by_id['d']['trading_design'] == {'horizon':20}
    assert by_id['e']['metric_start'] == '2020-03-01'
