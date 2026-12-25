import json
from datetime import date, timedelta
from unittest.mock import Mock

import pytest

from certalpha import chat_quote, chat_subagents as chat, stock_ai_review as ai
from certalpha import observation_refs, stock_daily_review as daily
from certalpha.factor_chat_context import assemble
from certalpha.factor_revision import check_window, freeze_revision


@pytest.mark.parametrize("goal", [
    "把上一版反转因子的观察窗口缩短到 10 天", "把20日反转改成10日反转",
    "把上一版改成十天反转", "观察期减半", "参数从 20 调到 10", "将回看期改成10日，保持持有期不变",
])
def test_natural_window(goal):
    parent = "rank(delay(close,20)/close)"
    w = freeze_revision(goal, parent)["window"]
    assert w == dict(parent=parent, operator="delay", **{"from":20,"to":10})
    assert check_window(w,parent.replace("20","10"))["ok"]
    assert not check_window(w,parent.replace("20","30"))["ok"]
    assert not check_window(w,parent)["ok"]
    assert not check_window(w,"rank(delay(volume,10)/volume)")["ok"]


def test_holding_period_not_lookback():
    with pytest.raises(ValueError,match="类型"):
        freeze_revision("把20日反转改成10日动量","rank(delay(close,20)/close)")
    with pytest.raises(ValueError,match="持有期"):
        freeze_revision("持有期改成10天，观察期保持20天","rank(delay(close,20)/close)")
    with pytest.raises(ValueError):
        freeze_revision("观察期减半","ts_mean(close,5)")
    with pytest.raises(ValueError):
        freeze_revision("把20日反转改成10日反转","rank(delay(close,16)/close)")


def test_requested_references_and_cutoff():
    rows = [dict(run_id=f"ws_{i}",name=n,expression=f"rank(delay(close,{i})/close)",
                 trading_design={"common":"a"*550},status="rejected",eligible_parent=i!=3)
            for i,n in enumerate(["五日相对成交量","五日反转","二十日反转","十六日反转"])]
    msg = dict(text="以20日反转为父因子，比较16日、5日和相对成交量",
               factorTurn=dict(operation="revise",previousExpression=""))
    obs = [{"ref":{"asOf":t,"taskId":str(i)},"observation":"later"}
           for i,t in enumerate(["2026-01-01","UNKNOWN"])]
    enc,ctx,missed = assemble(msg,[],obs,dict(cutoff="2023-08-31",cases=rows))
    assert len(enc)<=4000 and len(ctx["历史实验"])==4
    assert "later" not in enc and len(missed)==2 and all(r["reason"]!="length" for r in missed)
    rows[-1]["expression"]="x"*5000
    with pytest.raises(ValueError,match="对照|指定"):
        assemble(msg,[],[],dict(cutoff="2023-08-31",cases=rows))


@pytest.fixture
def stock(monkeypatch,tmp_path):
    monkeypatch.setattr(chat_quote,"stock_catalog",lambda:[dict(name="贵州茅台",code="600519.SH")])
    monkeypatch.setattr(daily,"load",lambda *_:dict(run_id="local"))
    monkeypatch.setattr(daily,"archive",lambda *_:chat_quote.stock_catalog())
    monkeypatch.setattr("certalpha.web_market_data.snapshot",Mock(side_effect=ValueError("offline")))
    bars=[dict(date=str(date(2026,10,15)+timedelta(days=i)),close=200 if i==1 else 90 if i==59 else 100)
          for i in range(60)]
    report=dict(summary="日线",date=bars[-1]["date"],run="local",code="600519.SH",name="贵州茅台",chart=bars,
                sections=[dict(title=k,source=k+" 2026-09-01",rows=rows) for k,rows in [
                    ("风险与数据边界",[["近 60 个观测日内最大回撤","-55.00%"]]),
                    ("技术面",[[f"RSI{i}","50"] for i in range(6)]+[["布林带","102 / 98"]]),
                    ("基本面",[["净利润","已披露"]]),("估值",[["静态市盈率","12"]]),
                    ("行情与区间表现",[["5 个交易观测日","-10.00%"]])]])
    monkeypatch.setattr(daily,"review",lambda token: report)
    def ask(q,history=()):
        return chat.stock_turn(tmp_path,"s",q,list(history),{},lambda:False)
    return ask


def test_default_daily_and_mixed(stock):
    from certalpha.web_market_data import snapshot
    assert "-55.00%" in stock("分析贵州茅台最近的走势和回撤")["text"]
    snapshot.assert_not_called()
    mixed = stock("贵州茅台今天的最新价和过去60天回撤")["text"]
    assert chat_quote.NO_DATA in mixed and "-55.00%" in mixed
    snapshot.assert_called_once()
    assert "布林带" in stock("贵州茅台的RSI和布林带")["text"]


def test_date_and_window(stock):
    assert "-10.00%" in stock("600519 过去20日最大回撤")["text"]
    assert "-55.00%" not in stock("600519 上周最大回撤")["text"]
    assert "2026-12-12" in stock("600519 2026-12-12收盘价")["text"]
    assert "无法" in stock("600519 2026-12-12估值")["text"]
    assert "不足" in stock("600519 近90日最大回撤")["text"]


def test_asof_and_windows_are_explicit():
    from certalpha.stock_chat_plan import answer
    bars=[dict(date=str(date(2026,11,23)+timedelta(days=i)),close=80 if i==6 else 90 if i==9 else 100)
          for i in range(19)]
    report=dict(code="600519.SH",chart=bars)
    today=date(2026,12,12)
    week=answer(report,"上周的回撤",today=today)
    assert "2026-11-30 至 2026-12-06" in week and "-10.00%" in week
    assert "2026-12-11" in answer(report,"昨日收盘",today=today)
    assert "25.00%" in answer(report,"近12日走势",today=today)
    assert "无法" in answer(report,"上周和昨天的回撤",today=today)


def test_observation_boundary_blocks_future_before_models(tmp_path):
    obs=dict(taskId="late",asOf="2023-08-31T18:00:00+00:00")
    assert observation_refs.observation_boundary(obs,"2023-08-31")=="after_cutoff"
    observation_refs.require_research_time([dict(obs,asOf="2023-08-31T15:59:59Z")])
    msg=dict(text="修改",factorTurn=dict(operation="revise"),observationRefs=[obs])
    with pytest.raises(ValueError,match="挖掘截止日"):
        chat.freeze_materials(tmp_path,tmp_path/"no_history",[],msg)
    with pytest.raises(ValueError,match="挖掘截止日"):
        observation_refs.require_research_time([dict(obs,asOf="unknown")])


def test_real_developer_rejects_wrong_lookbacks():
    from certalpha.costeer_development import develop
    goal="把上一版反转因子的观察窗口缩短到 10 天"
    parent="rank(delay(close,20)/close)"
    client=Mock()
    client.chat.side_effect=[json.dumps({"expression":parent.replace("20",str(n))}) for n in (30,20,10)]
    result=develop(client,goal,"","csmar",revision=freeze_revision(goal,parent))
    assert result["accepted"] and result["expression"]==parent.replace("20","10")
    assert [r["ok"] for r in result["attempts"]]==[False,False,True]


@pytest.mark.parametrize("q,field",[("那它的基本面呢？","净利润"),("估值呢？","静态市盈率"),("给我看看近60日回撤","-55.00%")])
def test_quote_to_daily(stock,q,field):
    history=[dict(role="assistant",childRole="stock-inquiry",text=chat_quote.HEADER+"\n**600519.SH**")]
    assert field in stock(q,history)["text"]


def test_missing_quote_keeps_identity_but_not_prices(stock):
    first=stock("贵州茅台最新价")
    assert first["text"]==chat_quote.NO_DATA and first["stockCodes"]==["600519.SH"]
    history=[dict(first,role="assistant",childRole="stock-inquiry")]
    second=stock("那估值呢？",history)
    assert "静态市盈率" in second["text"] and "最新价" not in second["text"]
    history.append(dict(second,role="assistant",childRole="stock-inquiry"))
    assert stock("现在的价格呢",history)["stockCodes"]==["600519.SH"]
    assert "想分析哪只" in stock("换个标的",history)["text"]


def test_quote_followup_after_chat_restart(stock, monkeypatch, tmp_path):
    from scripts import workspace_server as ws
    from test_chat_subagent_modes import turn
    monkeypatch.setattr(ws,"WORKDIR",tmp_path)
    monkeypatch.setattr(ws,"CHAT_SESSIONS_FILE",tmp_path/"chat.json")
    sid, first=turn(ws.ChatManager(),"stock-inquiry","贵州茅台最新价")
    assert first["text"]==chat_quote.NO_DATA
    sid,second=turn(ws.ChatManager(),"stock-inquiry","那它的基本面呢？",sid)
    assert "净利润" in second["text"]
    ref=second["observationRefs"][0]
    assert observation_refs.summaries(tmp_path,[ref])[0]["observation"]==second["text"]


def test_mining_plan_rejects_new_observation(tmp_path):
    from certalpha.chat_workflow import ChatWorkflow, WorkflowError
    from test_chat_workflow import plan
    wf=ChatWorkflow(tmp_path/"flow","guard",strategies_dir=tmp_path/"strategies")
    proposal=plan()
    proposal["steps"][0]["command"]=dict(action="mine_factor",name="test",expression="rank(close)",
        hypothesis="反转",start_date="2020-01-01",end_date="2021-01-01",universe="fixed",direction=-1)
    with pytest.raises(WorkflowError,match="挖掘截止日"):
        wf.propose(proposal,[dict(taskId="late",asOf="2026-12-11")])
    assert wf.snapshot()["stage"]=="explore"


def test_invalid_stock_number(tmp_path,monkeypatch):
    ref=observation_refs.archive(tmp_path,dict(subagent={"taskId":"a"*32,"parentRef":"s"},
        report=dict(code="600519.SH",date="2026-01-01",run="test",sections=[])))["observationRef"]
    model=Mock(task={"task_id":"fake"})
    model.chat.return_value=json.dumps(dict(items=[dict(text="涨幅99999999%",refs=["E1"])]*3))
    monkeypatch.setattr(ai,"client",lambda *a,**kw:model)
    with pytest.raises(ValueError):
        ai.interpret(tmp_path,dict(parentRef="s",observation={k:ref[k] for k in ("taskId","snapshotSha256")}),{"api_key":"fake"})
