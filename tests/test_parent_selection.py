import json
from types import SimpleNamespace
import pytest
from certalpha.parent_selection import parse_decision, choose, latest, verify_receipt

def answer(ix):
    return dict(selected_factor=ix,objective="rankic")

@pytest.mark.parametrize("bad", [[True],[-1],[2],[0,1],"0"])
def test_fail_closed(bad):
    with pytest.raises(ValueError):
        parse_decision(answer(bad),2)

@pytest.mark.parametrize("ix", [[1],[]])
def test_actual_upstream_selection_and_binding(tmp_path,monkeypatch,ix):
    version="a"*64
    rows=[dict(run_id=k,expression=f'rank(delay(close,{n})/close)',design={'direction':1}) for k,n in [('experiment-A',5),('experiment-B',20)]]
    for row in rows:
        write_snapshot(tmp_path, row)
    preview=dict(version=version,cutoff='2023-08-31',scope={'universe':'hs300'},cases=[
        dict(r,eligible_parent=True) for r in rows]+[dict(run_id='excluded',eligible_parent=False)])
    monkeypatch.setattr('certalpha.branch_memory.iteration_references',lambda *a:(rows,rows,preview))
    def chat(sys,prompt):
        assert all(r['run_id'] in prompt and r['expression'] in prompt for r in rows)
        assert "95.61%" in prompt and "-0.1827" in prompt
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


def write_snapshot(root, row):
    folder = root / row['run_id']
    folder.mkdir()
    snapshot = dict(runId=row['run_id'], kind='prescreen', status='rejected',
                    factor=dict(expression=row['expression']),
                    prescreen_selection=dict(thresholds=dict(min_icir=.3)),
                    metrics=dict(rankic=-.03372, icir=-.1827, coverage=.9561))
    path = folder / 'report_snapshot.json'
    path.write_text(json.dumps(snapshot), encoding='utf8')
    return path


def test_model_cannot_override_signed_facts_or_legacy_receipts(tmp_path):
    from certalpha.parent_selection import checked_receipt
    false_claim = "覆盖率 100%，ICIR 已达标且统计显著"
    for field in ('rationale','comparisons','next_test','falsifier','objective'):
        with pytest.raises(ValueError):
            parse_decision({**answer([0]), field:false_claim}, 1)
    row = dict(run_id='original',expression='rank(close)')
    old = dict(selected_parent='original', candidates=[row], rationale=false_claim,
               comparisons=[false_claim], next_test=false_claim, falsifier=false_claim)
    with pytest.raises(ValueError,match='快照已缺失'):
        checked_receipt(tmp_path,old)
    path = write_snapshot(tmp_path,row)
    clean = checked_receipt(tmp_path,old)
    assert false_claim not in str(clean)
    assert '覆盖率 95.61%' in clean['verified_note']
    assert '-0.1827（低于有符号 ICIR 门槛 0.3）' in clean['verified_note']
    path.write_text(path.read_text(encoding='utf8')+' ',encoding='utf8')
    with pytest.raises(ValueError,match='快照不一致'):
        checked_receipt(tmp_path,clean)
