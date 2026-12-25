import json
from types import SimpleNamespace

import pytest

from certalpha import chat_subagents as agent
from certalpha.factor_chat_context import evidence


def make_record(tmp_path, monkeypatch):
    # The second case deliberately exceeds the real serializer budget.
    cases = [
        dict(run_id="momentum-hs", name="短期动量", universe="hs300", rankic=-.021, icir=0,
             metric_start="2022-01-01", metric_end="2022-12-31", expression="rank(close)"),
        dict(run_id="momentum-zz", name="短期动量", universe="zz1000", rankic=.032, expression="x"*20000),
    ]
    refs = dict(scope={"universe":"hs300","source":"csmar"}, cutoff="2023-08-31", cases=cases)
    monkeypatch.setattr(agent.branch_memory, "iteration_references", lambda *args:([],[],refs))
    turn = agent.bind_factor_turn([],None,"解释动量")
    record = agent.freeze_materials(tmp_path,tmp_path/"history",[],{"text":"解释动量","factorTurn":turn})["record"]
    entry, = json.loads(record["payload"])["材料"]["证据索引"]["历史实验"]
    omitted = evidence("experiment",cases[1]["run_id"],refs["cutoff"],cases[1])[0]["id"]
    assert omitted == record["omitted"][0]["id"]
    item = dict(type="experiment", metric="rankic", scope="single_run", direction="negative", refs=[entry["id"]])
    return turn, record, item, omitted


def send(monkeypatch, turn, record, item):
    raw = json.dumps({"action":"reply","items":[item]})
    monkeypatch.setattr(agent.task_llm, "client", lambda *a,**kw:SimpleNamespace(last_model="mock", chat=lambda *a:raw))
    return agent.factor_turn("解释动量", {"api_key":"test"}, lambda:False, turn, record)


@pytest.mark.parametrize("failure,reason", [("omitted","未进入"),("sign","方向"),("cross_pool","单次实验"),("smuggled_text","历史判断")])
def test_invalid_judgment(tmp_path, monkeypatch, failure, reason):
    turn, record, item, omitted = make_record(tmp_path,monkeypatch)
    if failure=="omitted": item["refs"]=[omitted]
    elif failure=="sign": item["direction"]="positive"
    elif failure=="cross_pool": item["scope"]="cross_pool_stable"
    else: item["text"]="已证实跨股票池稳定有效"
    with pytest.raises(ValueError,match=reason):
        send(monkeypatch,turn,record,item)


def test_frozen_result_and_hypothesis(tmp_path,monkeypatch):
    turn, record, item, _ = make_record(tmp_path,monkeypatch)
    out=send(monkeypatch,turn,record,item)
    assert all(v in out["text"] for v in ["沪深300","2022-01-01","2022-12-31","-0.021","momentum-hs"])
    cited,=out["factorEvidence"]
    assert cited["id"]==item["refs"][0] and agent.content_hash(cited["row"])==cited["sha256"]
    assert "momentum-zz" not in str(out)
    item.update(metric="icir",direction="zero")
    assert "ICIR 为 0" in send(monkeypatch,turn,record,item)["text"]
    hypothesis=send(monkeypatch,turn,record,dict(type="hypothesis",mechanism="momentum",refs=[]))
    assert "研究假设" in hypothesis["text"] and not hypothesis["factorEvidence"]
    with pytest.raises(ValueError,match="机制"):
        send(monkeypatch,turn,record,dict(type="hypothesis",mechanism="已证实跨池有效",refs=[]))
