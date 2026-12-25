import json
from unittest.mock import Mock
import pytest

from certalpha import stock_ai_review as ai
from certalpha.observation_refs import archive

def make(root):
    chart=[{"date":"2026-12-09","close":float(i+1)} for i in range(20)]
    report=dict(name="保密名称",code="600001.SH",run="local-private-id",date="2026-12-09",chart=chart,
        sections=[dict(title="公告与事件",rows=[["新闻","保密内容"]]),dict(title="行情与区间表现",rows=[["开 / 高 / 低 / 收（元）","1/2/3/4"],["5 个交易观测日（2026-12-02 至 2026-12-09）","1.20%"]])])
    wrapped=archive(root,{"subagent":{"taskId":"1"*32,"parentRef":"parent"},"report":report})
    ref=wrapped["observationRef"]
    return dict(parentRef="parent",observation={k:ref[k] for k in ["taskId","snapshotSha256"]})

def test_only_derived_fields(tmp_path,monkeypatch):
    body=make(tmp_path)
    model=Mock(last_model="actual",task={"task_id":"receipt"})
    model.chat.return_value=json.dumps({"items":[{"refs":["E2"]}]*3})
    monkeypatch.setattr(ai,"client",lambda *a,**k:model)
    result=ai.interpret(tmp_path,body,{"api_key":"fixture"})
    system=model.chat.call_args.args[0]
    assert ai.response_style.FIELDS in system
    assert "严格三条" in system and "日频收盘" in system and "visual" not in system
    payload=model.chat.call_args.args[1]
    assert all(x not in payload for x in ("600001","保密","local-private-id","1/2/3/4","chart"))
    assert result["items"][0]["evidence"][0]["value"]=="1.20%"
    assert "1.20%" in result["items"][0]["text"]
    model.chat.return_value=json.dumps({"items":[{"text":"下跌 30%","refs":["E2"]}]*3})
    with pytest.raises(ValueError): ai.interpret(tmp_path,body,{"api_key":"fixture"})
    assert result["model"]=="actual"
    model.chat.return_value='{"items":[{"text":"无依据","refs":["E999"]}]}'
    with pytest.raises(ValueError): ai.interpret(tmp_path,body,{"api_key":"fixture"})

def test_no_key_and_mismatched_reference(tmp_path):
    body=make(tmp_path)
    with pytest.raises(ValueError,match="配置模型"): ai.interpret(tmp_path,body,{})
    body["parentRef"]="other"
    with pytest.raises(ValueError,match="不匹配"): ai.interpret(tmp_path,body,{})

