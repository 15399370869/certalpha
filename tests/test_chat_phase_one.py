"""Regression examples from the research chat audit, using synthetic local inputs."""
from datetime import date, timedelta
import statistics

import pandas as pd
import pytest

from certalpha import stock_chat_plan as plan, chat_charts, observation_refs
from certalpha.intent_probe import require_factor
from certalpha.factor_revision import freeze_revision


@pytest.mark.parametrize("q,expr", [
    ("选最近5日跌幅最大的股票，高分优先","rank(close/ts_mean(close,5)-1)"),
    ("近5日跌得越多得分越高","rank(close/delay(close,5))"),
    ("5日相对成交量，放量的股票排在前面","rank(ts_mean(volume,5)/volume)"),
    ("5日相对成交量","rank(volume/ts_mean(volume,60))"),
    ("5日相对成交量","rank(volume)"),
    ("5日相对成交额","rank(volume/ts_mean(volume,5))"),
])
def test_reject_misaligned(q,expr):
    with pytest.raises(ValueError):
        require_factor(dict(research_intent=q, expression=expr, expected_window=5))


def test_relative_volume():
    result = require_factor(dict(research_intent="五日相对成交量", expression="rank(volume/ts_mean(volume,5))"))
    assert result["window"]==result["direction"]=="pass"
    assert require_factor(dict(research_intent="5日相对成交量，缩量优先",
                               expression="rank(ts_mean(volume,5)/volume)"))["allowed"]


@pytest.mark.parametrize("q", ["把20日反转改成10日","把20日反转改成10日版本","将二十日反转缩短至十日反转"])
def test_short_forms(q):
    assert freeze_revision(q,"rank(delay(close,20)/close)")["window"]["to"]==10


@pytest.mark.parametrize("q",["把20日反转缩短到30日反转","把20日反转延长到10日", "把20日反转改成10日或12日"])
def test_conflicting(q):
    with pytest.raises(ValueError):
        freeze_revision(q,"rank(delay(close,20)/close)")


def bars(n=120):
    return [dict(date=str(date(2025,1,1)+timedelta(days=i)), close=100+i, volume=i+1, amount=10*(i+1))
            for i in range(n)]


def report(n=120):
    points=bars(n)
    return dict(name="股票", code="000001.SZ", chart=points, date=points[-1]["date"], run="local",
                sections=[], summary="当前摘要")


def test_window_statistics():
    r=report()
    assert '214.50' in plan.answer(r,"10日均线")
    assert '214.50' in plan.answer(r,"MA10")
    assert '2,210' in plan.answer(r,"近20日成交量")
    assert '22,100' in plan.answer(r,"近20日成交额")
    sd=statistics.stdev([(i+1)/i-1 for i in range(199,219)])
    assert f"{sd:.4%}" in plan.answer(r,"近20日波动率")
    assert '不足' in plan.answer(report(20),"近20日波动率")
    assert '不足' in plan.answer(r,"近120日收益率")
    assert '最大回撤' in plan.answer(r,"近120日最大回撤")
    assert plan.route("今年以来涨跌幅",[])==(False,True)


def test_charts_share_only_requested_dates(tmp_path):
    for question,expected in [("截至2025-03-01近20日走势",[20]),("近20日和60日走势对比",[20,60]),("近180日回撤",[])]:
        text, scoped=plan.analyze(report(),question)
        if expected:
            assert '无法' not in text
        else:
            assert '不足' in text
        ref=observation_refs.archive(tmp_path,dict(report=scoped,subagent=dict(
            taskId=f"{len(expected):032x}",parentRef="test")))["observationRef"]
        charts=chat_charts.select(tmp_path,[dict(role="user",text=question,childRole="stock-inquiry")],
                                  dict(text=text,observationRefs=[ref]))
        assert [len(c["rows"]) for c in charts if c["kind"]=="price"]==expected
        if "截至" in question:
            assert charts[0]["rows"][-1][0]=="2025-03-01"
            assert scoped["date"]=="2025-03-01" and "当前摘要" not in str(scoped)


def test_historical_ex_date(tmp_path):
    from certalpha.stock_daily_review import archive_prices
    p=tmp_path/"runs"/"local"
    p.mkdir(parents=True)
    dates=pd.date_range("2025-01-01",periods=4,tz="Asia/Shanghai")
    ms=[int(t.timestamp()*1000) for t in dates]
    df=pd.DataFrame(dict(thscode="000001.SZ",date_ms=ms,volume=123,turnover=321,
                         currency="CNY",interval="1d",adjusted="none",
                         **{k+"_price":[99.,100.,98.,97.] for k in ("open","high","low","close")}))
    df.to_parquet(p/"market_history.parquet")
    pd.DataFrame([dict(thscode="000001.SZ",ex_date_ms=ms[2],dividend_per_share=2.,
                       per_share_bonus=0.,allotment_ratio=0.,allotment_price=0.)]).to_parquet(p/"adjustment-factors.parquet")
    raw=archive_prices(p,"000001.SZ","2025-01-04")
    assert raw[1]["close"]==98 and raw[1]["raw_close"]==100
    past=archive_prices(p,"000001.SZ","2025-01-02")
    assert len(past)==2 and past[-1]["close"]==100
    assert "100.00" in plan.answer(dict(report(2),chart=past),"2025-01-02收盘价")


def test_all_candidates_share_the_same_security_days(tmp_path,monkeypatch):
    from certalpha import parent_sample as ps
    dates=pd.date_range("2022-01-01", periods=30)
    y=pd.DataFrame([list(range(15))]*30,index=dates,dtype=float)
    mask=y.copy()
    mask.iloc[:,0]=float("nan")
    panels={"a":(y,y), "b":(-mask.iloc[3:],y.iloc[3:]), "control":(y.iloc[:-2],y.iloc[:-2])}
    context=dict(data_source="csmar",universe="hs300",protocol_hash="p",data_version="d",
                 data_start="2022-01-01",data_end="2022-01-30",cost_assumption={"cost_hash":"fixed"})
    rows=[dict(run_id=k,design=dict(trading_design={"n":20}),comparison={"source":"csmar"},
               context=dict(context,code_version=k)) for k in panels]
    monkeypatch.setattr(ps,"_read",lambda root,row:panels[row["run_id"]])
    result=ps.compare_candidates(tmp_path/"history",rows)
    assert result["status"]=="diagnostic" and result["cells"]==25*14 and result["dates"]==25
    assert result["metrics"]["b"]["rankic"]==pytest.approx(-1.)
    for row in rows:
        row["context"]["code_version"]="same"
    assert ps.compare_candidates(tmp_path/"history",rows)["status"]=="aligned"
    rows[1]["context"]["data_version"]="other"
    assert ps.compare_candidates(tmp_path/"history",rows)["status"]=="insufficient"
    rows[1]["context"]["data_version"]="d"
    panels["a"]=(y,y+1)
    assert "收益标签" in ps.compare_candidates(tmp_path/"history",rows)["note"]


def test_window_only_non_price_and_no_clamping():
    with pytest.raises(ValueError,match="回看"):
        require_factor(dict(family="volume",expression="rank(ts_mean(volume,60))",expected_window=5))
    assert "不足" in plan.answer(report(),"近200日成交量")
    assert "不足" in plan.answer(report(),"今年以来收益率",today=date(2025,5,1))
    assert len(plan.analyze(report(),"近20、60日走势")[1]["windows"])==2
    assert plan.followup("它的波动率呢？")
    assert plan.followup("近20、60、120日走势呢？")
    assert [w["count"] for w in plan.analyze(report(),"近20、60、120日走势")[1]["windows"]]==[20,60,120]
    assert "无法" in plan.answer(report(),"截至2025-02-01和2025-02-10走势")


def test_scoped_observation_does_not_change_availability():
    r=report()
    r["as_of"]="2026-12-11T16:00:00+08:00"
    _,snapshot=plan.analyze(r,"截至2025-03-01 近20日收盘")
    assert snapshot["date"]=="2025-03-01"
    assert snapshot["as_of"]==r["as_of"]
    assert len(snapshot["chart"])==20


@pytest.mark.parametrize("status",["aligned","diagnostic","insufficient"])
def test_selector_only_gets_comparable_scores(tmp_path,monkeypatch,status):
    from types import SimpleNamespace
    import json
    from certalpha.parent_selection import choose
    row=dict(run_id="parent",expression="rank(close)",design={"direction":1})
    p=tmp_path/"parent"
    p.mkdir()
    snap=dict(runId="parent",kind="prescreen",status="success",factor={"expression":row["expression"]},
              metrics={"rankic":0.991,"coverage":0.995,"icir":0.666})
    (p/"report_snapshot.json").write_text(json.dumps(snap),encoding="utf8")
    sample={"status":status}
    if status!="insufficient":
        sample["metrics"]={"parent":{"rankic":0.1234,"icir":0.2345}}
    preview=dict(version="a"*64,cutoff="2023-06-08",scope={},common_sample=sample,
                 cases=[dict(row,eligible_parent=True),dict(run_id="control",eligible_parent=False)])
    monkeypatch.setattr("certalpha.branch_memory.iteration_references",lambda *a:([row],[row],preview))
    def worker(client,request,source):
        candidate,=request["parents"]
        assert candidate["expression"]==row["expression"]
        assert json.loads(request["scope"])["common_sample"]["status"]==status
        assert not {"rankic","icir","coverage","fact_note","status"}.intersection(candidate)
        if status=="aligned":
            assert candidate["common_sample"]==sample["metrics"]["parent"]
        else:
            assert "common_sample" not in candidate
        return dict(decision=dict(selected_factor=[0]),engine="fixture",version="fixture",wheelSha256="x")
    monkeypatch.setattr("certalpha.costeer_development.run_worker",worker)
    mock=SimpleNamespace(task=dict(task_id="t",identity=dict(requested_model="fixture")))
    monkeypatch.setattr("certalpha.task_llm.client",lambda *a,**kw:mock)
    receipt=choose(None,tmp_path,dict(source="csmar",universe="hs300",version=preview["version"]),{"api_key":"fixture"})
    assert receipt["common_sample"]==sample and receipt["candidates"][0]["rankic"]==0.991
