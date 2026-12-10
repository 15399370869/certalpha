import json
import pandas as pd
import pytest
from certalpha.bounded_factor_research import Policy,run,compare
from certalpha.bounded_research_verify import verify
from certalpha.search_evidence_journal import digest

def evidence(gain=0,ic=.03,n=45):
    ix=pd.date_range('2019-01-01',periods=50)
    return dict(ic=pd.Series(ic,index=ix),net=pd.Series(gain,index=ix[:n]),schedule=ix)

def test_keeps_and_then_rolls_back():
    p=Policy(budget=4);events=[]
    samples={5:evidence(),8:evidence(.001),12:evidence(-.003),3:evidence(.004,ic=-.01),16:evidence(.002)}
    def ev(w):return samples.get(w,evidence(-1))
    final=run(p,ev,lambda k,d:events.append((k,d)),lambda a,b:f'{a}->{b}')
    decisions=[v for k,v in events if k=='decision']
    assert decisions[1]['status']=='keep'
    assert decisions[2]['parent']==8 and decisions[2]['status']=='discard'
    assert decisions[3]['parent']==8
    assert len(decisions)==5 and events[-1][1]['incumbent']==final

def test_engineering_failure_charged():
    events=[]
    def ev(w):
        if w==8:raise RuntimeError('bad input')
        return evidence()
    final=run(Policy(budget=2),ev,lambda k,d:events.append((k,d)),lambda a,b:str(b))
    assert [x['status'] for k,x in events if k=='decision']==['baseline','crash','discard']
    assert final==5

@pytest.mark.parametrize('child,expected',[(evidence(.10,n=35),'insufficient'),(evidence(.004,ic=.001),'discard'),
    (evidence(.004),'keep'),(evidence(0),'discard')])
def test_thresholds(child,expected):
    s,_,_=compare(Policy(),evidence(),evidence(),child)
    assert s==expected

def test_repeated_proposal_or_bad_scope_fails():
    with pytest.raises(ValueError):run(Policy(),lambda _:evidence(),lambda *x:None,lambda *x:'',proposer=lambda *x:5)
    c=evidence();c['schedule']=c['schedule'][:-1]
    with pytest.raises(ValueError):compare(Policy(),evidence(),evidence(),c)

def test_audit_and_tamper(tmp_path):
    from dataclasses import asdict
    p=Policy(budget=1);contract={'policy':asdict(p)};rows=[];tail=digest(contract)
    def write(kind,data):
        nonlocal tail
        row=dict(kind=kind,previous=tail,**data);tail=digest(row);rows.append(dict(row,sha256=tail))
    final=run(p,lambda w:evidence(),write,lambda p,w:'single edit')
    write('freeze',dict(incumbent=final));audit={'result':'historical'};write('audit',audit)
    (tmp_path/'protocol.json').write_text(json.dumps(contract))
    (tmp_path/'summary.json').write_text(json.dumps(dict(incumbent=final,tail_sha256=tail,spent=1,audit=audit,pool_admitted=False)))
    def save():(tmp_path/'events.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    save();assert verify(tmp_path)['verified']
    rows[1]['status']='keep';save()
    with pytest.raises(ValueError):verify(tmp_path)
def test_agent_interface_is_local_and_constrained():
    import io
    from certalpha.bounded_agent_proposer import AgentProposer
    obj=dict(parent=5,window=8,hypothesis='more persistence',falsifier='paired return worsens')
    out=io.StringIO();a=AgentProposer(io.StringIO(json.dumps(obj)+'\n'),out)
    a.record('decision',dict(trial=0,window=5,status='baseline',secret='unrelated'))
    assert a(Policy(),5,{5})==8
    assert 'secret' not in out.getvalue() and 'audit' not in out.getvalue()
    for bad in (dict(obj,parent=8),dict(obj,window=5),dict(obj,falsifier=''),dict(obj,expression='bad')):
        with pytest.raises(ValueError):AgentProposer(io.StringIO(json.dumps(bad)+'\n'),out)(Policy(),5,{5})
