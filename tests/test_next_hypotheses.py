from copy import deepcopy
import json
import pytest

from certalpha.next_hypotheses import next_round


def study(rows=(),attempts=()):
    return dict(id='dev-01',seal={name+'.json':str(i)*64 for i,name in enumerate(['plan','results','roster'])},
                plan=dict(candidates=[dict(run=r['run'],expression='rank('+r['run']+')') for r in rows],
                          increment_rules=dict(min_rankic=.003,min_bp=1.5,max_extra_turnover=.1,max_extra_drawdown=.02)),
                data=dict(thresholds=dict(min_abs_rankic=.02,min_icir=.3)),attempts=list(attempts),increments=list(rows))


def computed(name='x'):
    return dict(run=name,status='computed',attribution=dict(basis='B−A0',cost_driven=True,gross=-.02,saved=.03,net=.01),
                audit=dict(decision='证据不足',risk_ok=True,turnover_change=-2,
                           residual=dict(mean=.001,lower=-.03,upper=.032)))


def test_evidence_grouping_and_no_mutation():
    s=study([computed(),computed('y')])
    original=deepcopy(s)
    result=next_round(s)
    assert next_round(s)==result and s==original
    a,b=result['proposals']
    assert a['reason']=='matched_turnover' and b['reason']=='conditional'
    assert a['minimum']==1.5 and b['minimum']==.003
    assert [e['ref'] for e in a['evidence']]==['x','y']
    assert all(c['control'] and c['treatment'] and c['falsify'] and c['inconclusive'] for c in (a,b))
    assert '5%' in a['prerequisite']
    s['seal']['results.json']='4'*64
    assert next_round(s)['proposals'][0]['id']!=a['id']


def test_data_gaps_never_invent_a_mechanism():
    s=study([dict(run='blocked',status='blocked',reason='非整股',signals=dict()),
             dict(run='old',status='computed')],
             [dict(route='llm',seed=1,ordinal=0,status='generation_failed',error='timeout'),
              dict(route='llm',seed=2,ordinal=0,status='evaluation_failed',reason='missing')])
    result=next_round(s)
    assert not result['proposals']
    assert {g['reason'] for g in result['repairs']}=={'settlement','legacy','generation_failed','evaluation_failed'}


@pytest.mark.parametrize('changes',[{'gross':.01},{'net':.04},{'saved':float('nan')},{'cost_driven':False},{'basis':'B−A'}])
def test_mismatched_costs_do_not_generate_turnover_story(changes):
    r=computed()
    r['attribution'].update(changes)
    result=next_round(study([r]))
    assert [x['reason'] for x in result['proposals']]==['conditional']
    json.dumps(result,allow_nan=False)


def test_screen_canonical_duplicates_and_unknown():
    def rejected(seq,ic,fail):
        return dict(route='llm',seed=7,ordinal=seq,expression=str(ic),direction=1,
                    screen_ic=ic,screen_icir=.09,status='rejected',failures=[fail])
    s=study(attempts=[rejected(0,.04,'ICIR=.09'),rejected(1,.04,'ICIR=.09'),
                      rejected(2,-.1,'ICIR=-.09'),rejected(3,.01,'覆盖率不足')])
    report=next_round(s)
    assert [len(x['evidence']) for x in report['proposals']]==[1,1]
    assert '不得翻转方向' in report['proposals'][1]['treatment']
    assert report['repairs'][0]['reason']=='screen_data'


def test_do_not_undermine_pass_or_risk_failure():
    r=computed()
    r['audit']['decision']='review'
    assert not next_round(study([r]))['proposals']
    r['audit'].update(decision='未通过',risk_ok=False,turnover_change=2)
    assert [x['reason'] for x in next_round(study([r]))['proposals']]==['turnover_change']


def test_negative_control_and_cohort_selection():
    r=computed()
    r.pop('attribution')
    def interval(x):
        return dict(mean=x,lower=x-1,upper=x+1)
    r['audit'].update(net=interval(-1),scope=interval(2),total=interval(1),substitute=interval(-.5))
    assert {x['reason'] for x in next_round(study([r]))['proposals']}=={'conditional','selection','substitute'}


def test_bad_binding():
    s=study([computed()])
    s['plan']['candidates'][0]['run']='wrong'
    with pytest.raises(ValueError):
        next_round(s)
