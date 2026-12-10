import json
from types import SimpleNamespace
import pytest
from certalpha.parent_selection import parse_decision, choose, latest, verify_receipt

def answer(ix):
    return dict(selected_factor=ix,comparisons=["候选甲","候选乙"],rationale="研究价值",next_test="固定设计仅改窗口",falsifier="不改善排序")

@pytest.mark.parametrize("bad", [[True],[-1],[2],[0,1],"0"])
def test_fail_closed(bad):
    with pytest.raises(ValueError):
        parse_decision(answer(bad),2)

@pytest.mark.parametrize("ix", [[1],[]])
def test_actual_upstream_selection_and_binding(tmp_path,monkeypatch,ix):
    version="a"*64
    rows=[dict(run_id=k,expression=f'rank(delay(close,{n})/close)',design={'direction':1}) for k,n in [('experiment-A',5),('experiment-B',20)]]
    preview=dict(version=version,cutoff='2023-08-31',scope={'universe':'hs300'},cases=[
        dict(r,eligible_parent=True) for r in rows]+[dict(run_id='excluded',eligible_parent=False)])
    monkeypatch.setattr('certalpha.branch_memory.iteration_references',lambda *a:(rows,rows,preview))
    def chat(sys,prompt):
        assert all(r['run_id'] in prompt and r['expression'] in prompt for r in rows)
        assert 'excluded' not in prompt
        return json.dumps(answer(ix))
    monkeypatch.setattr('certalpha.task_llm.client',lambda *a,**k:SimpleNamespace(chat=chat,task=dict(task_id='t',identity=dict(requested_model='fixture'))))
    q=dict(source='csmar',universe='hs300',version=version)
    r=choose(None,tmp_path,q,dict(api_key='fixture'))
    assert r['engine'].endswith('scheduler.LLMSelect') and r['selected_parent']==('experiment-B' if ix else None)
    assert latest(tmp_path,version)==r
    if ix: assert verify_receipt(tmp_path,r['id'],version,'experiment-B')==r
    with pytest.raises(ValueError):verify_receipt(tmp_path,r['id'],version,'experiment-A')
    with pytest.raises(ValueError):choose(None,tmp_path,dict(q,version='changed'),{})
