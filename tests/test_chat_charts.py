import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from certalpha import _paths, observation_refs
from certalpha.chat_charts import read_saved, select
from scripts import workspace_server as ws


def choose(root, question, **kwargs):
    return select(
        root,
        [{"role": "user", "text": question}],
        {"role": "assistant", "text": "分析"},
        **kwargs,
    )


def test_reply_prompt_and_visual_reach_chat_session(tmp_path):
    from certalpha.research_chat import ChatSession

    class Bridge:
        def skills_prompt(self):
            return ""

    class Client:
        def chat(self, system, prompt):
            self.system = system
            return json.dumps(
                {
                    "action": "reply",
                    "text": "两轮结果很接近。",
                    "visual": {"kind": "line"},
                }
            )

    s = ChatSession(Client(), bridge=Bridge(), notes_dir=str(tmp_path), verbose=False)
    q = "分析两轮变化\n轮次,RankIC\n2,0.01002\n1,0.01001"
    assert s.send(q) == "两轮结果很接近。"
    assert s.visual_hint == {"kind": "line"}
    final = [{}]
    s._step_prompt(final, final=True)
    for prompt in (s.client.system, final[0]["content"]):
        assert "图文配合" in prompt and "有效位" in prompt
        assert "数值列保留 3 位" not in prompt and "样式映射" not in prompt
    chart = choose(tmp_path, q, hint=s.visual_hint)[0]
    assert chart["rows"] == [[1, 0.01001], [2, 0.01002]]


def test_other_ai_outputs_share_style_without_chat_commands():
    from unittest.mock import Mock

    from certalpha import (
        hybrid_miner,
        independent_review,
        llm_adapter,
        llm_evolve,
        paper_miner,
        paper_reader,
        principles,
        research_chat,
        response_style,
    )

    client = Mock()
    client.chat.return_value = '{"seeds":[{"expression":"rank(close)","genes":[]}]}'
    hybrid_miner.LLMGeneBank.build(client, "价格")
    seed_prompt = client.chat.call_args.args[0]
    client.chat.return_value = '{"decision":"NO_HYPOTHESIS","reason":"缺少证据"}'
    doc = Mock(title="示例", authors=[], source_url="")
    assert paper_miner._extract_via_llm("测试材料", doc, client) == []
    extraction_prompt = client.chat.call_args.args[0]
    assert response_style.MARKDOWN in research_chat.CHAT_SYSTEM
    for system in (
        seed_prompt,
        extraction_prompt,
        ws._REVISE_SYSTEM,
        llm_adapter.build_system_prompt("csmar"),
        independent_review.SYSTEM,
        llm_evolve.build_evolution_messages("close", "volume")[0]["content"],
        llm_evolve._IDEA_POLISH_SYSTEM,
        principles.EXPLAIN_SYSTEM,
        principles.CRITIC_SYSTEM,
        paper_reader.PAGE_PROMPT,
        paper_reader.SYNTHESIS_PROMPT,
    ):
        assert system.count(response_style.FIELDS) == 1
        assert "visual" not in system and response_style.MARKDOWN not in system
    assert response_style.PLAIN in llm_evolve._EXPLAIN_SYSTEM
    assert "NOT_STATED" in paper_reader.SYNTHESIS_PROMPT
    assert "逐块翻译" in paper_reader.PAGE_PROMPT
    assert "逐字" in extraction_prompt


def test_principles_replay_with_current_design(tmp_path):
    from unittest.mock import Mock

    from certalpha import llm_adapter, principles, response_style

    proposal = {
        "hypothesis": "短期超跌后价格可能回升",
        "economic_rationale": "检验过度反应后的修复，持有五日并等权分散至二十只股票。",
        "mechanism": "行为偏差",
        "expression": "rank(close / delay(close, 21) - 1)",
        "params": {
            "window": 21,
            "family": "reversal",
            "direction": -1,
            "trading_design": {
                "schema": "trading-design/v2",
                "label_horizon_days": 5,
                "expected_holding_days": 5,
                "rebalance_days": 5,
                "signal_update_days": 1,
                "smoothing": {"method": "none", "window": 1},
                "buffer": {"method": "none"},
                "selection": {"method": "top_k", "top_n": 20, "weighting": "equal"},
                "cost_assumption_ref": "registered_execution_costs; unverified_until_ledger",
            },
        },
        "kb_docs": [],
    }
    client = Mock(model="fixture", task=None, identity={})
    client.chat.side_effect = [
        json.dumps(dict(proposal, expression="close - 5")),
        json.dumps(proposal),
        json.dumps(
            dict(
                mechanism="行为偏差",
                alignment=4,
                math_sanity=4,
                verdict="pass",
                issues=[],
            )
        ),
        json.dumps(
            dict(
                math="按区间收益排序。", econ="检验过度反应。", finance="观察反转风险。"
            )
        ),
    ]
    agent = llm_adapter.HypothesisAgent(client=client, notes_dir=str(tmp_path))
    spec = agent.propose([], seq=1, today="20260829")
    assert spec.params["principle"]["critic_used"] is True
    assert principles.explain_principles(spec, client)["source"] == "llm"
    prompts = [call.args[0] for call in client.chat.call_args_list]
    assert prompts[2:] == [principles.CRITIC_SYSTEM, principles.EXPLAIN_SYSTEM]
    assert all(response_style.FIELDS in prompt for prompt in prompts)


def test_prompt_preserves_values_and_unknowns():
    from unittest.mock import Mock
    import numpy as np
    import pandas as pd
    from certalpha.combination import (
        LLMCombinationSearch,
        explain_combined_expression,
        polish_combination_idea,
        render_combination_prompt,
    )
    from certalpha import response_style

    pool = [
        dict(expression="rank(close)", mean_rankic=0.000001, icir=0, coverage=0.00001),
        dict(expression="rank(volume)", icir=None, spread_t=np.nan, turnover=np.inf),
    ]
    client = Mock()
    client.chat.return_value = "检查组合"
    polish_combination_idea(client, pool)
    system, polished = client.chat.call_args.args
    assert response_style.MARKDOWN in system and "visual" not in system
    panels = {"a": pd.DataFrame([[1, 2]]), "b": pd.DataFrame([[2, 1]])}
    summary = render_combination_prompt(pool, panels)
    assert "覆盖=0.001%" in summary and "换手=待补全" in summary
    assert "spread_t=待补全" in summary and "低相关对(" not in summary
    panel = panels["a"]
    search = LLMCombinationSearch(client, panel, panel, pool)
    search._combine_one([f["expression"] for f in pool])
    system, generation = client.chat.call_args.args
    assert response_style.FACTOR_FIELDS in system and "Combined Alpha:" in system
    for text in (summary, polished, generation):
        assert "RankIC=0.000001  ICIR=0" in text
        assert "RankIC=待补全  ICIR=待补全" in text
    explain_combined_expression(client, "rank(close)")
    assert response_style.PLAIN in client.chat.call_args.args[0]


def test_explicit_format_and_axis_semantics(tmp_path):
    data = "\n日期,收盘价\n2025-01-02,12\n2025-01-01,11"
    models = "\n模型,RankIC\nA,.0221\nB,.0222"
    assert (
        choose(tmp_path, "用柱状图比较" + data, hint={"kind": "line"})[0]["kind"]
        == "bar"
    )
    assert (
        choose(tmp_path, "画折线图" + data, hint={"kind": "table"})[0]["rows"][0][1]
        == 11
    )
    assert choose(tmp_path, "比较" + models, hint={"kind": "line"})[0]["kind"] == "bar"
    assert (
        choose(tmp_path, "只要表格" + models, hint={"kind": "none"})[0]["kind"]
        == "table"
    )
    assert not choose(tmp_path, "纯文本分析" + data, hint={"kind": "bar"})
    assert not choose(tmp_path, "仅文字解读" + data)
    assert not choose(tmp_path, "收到" + data, hint={"kind": "svg"})
    assert choose(tmp_path, "画热力图" + models)[0]["kind"] == "table"
    assert choose(tmp_path, "看趋势\n轮次,IC\n10,.1\n2,0")[0]["rows"][0] == [2, 0]
    assert (
        choose(tmp_path, "走势\n日期,价格\n2025-02-30,1\n2025-03-01,2")[0]["kind"]
        == "table"
    )
    assert (
        choose(tmp_path, "对比\n模型,RankIC,ICIR\nA,.02,.7\nB,.03,.5")[0]["kind"]
        == "table"
    )


def test_flow_must_match_answer_and_question(tmp_path):
    hint = {"kind": "flow", "steps": ["提出假设", "检验假设"]}

    def flow(question, body):
        return select(
            tmp_path, [dict(role="user", text=question)], {"text": body}, hint=hint
        )[0]

    body = "先提出假设，再检验假设。"
    assert flow("画 GARCH 教学流程图", body)["kind"] == "flow"
    assert flow("画流程图", "先检验假设，再提出假设。")["kind"] == "missing"
    assert flow("画真实股价折线图", body)["kind"] == "missing"
    assert "日期" in flow("画真实股价折线图", body)["source"]
    assert choose(tmp_path, "画真实的 GARCH 波动率持续性图")[0]["kind"] == "missing"
    assert (
        choose(tmp_path, "画模型的 RankIC 对比图，A=0.21%, B=0.13%")[0]["kind"]
        == "missing"
    )


def test_chart_data_and_teaching_are_separate(tmp_path):
    data = "\n轮次,RankIC\n第10轮,0.019\n第2轮,0.024"
    chart = choose(
        tmp_path, "比较各轮表现" + data, hint={"kind": "line", "rows": [["第1轮", 9]]}
    )[0]
    assert chart["kind"] == "line" and chart["rows"] == [
        ["第2轮", 0.024],
        ["第10轮", 0.019],
    ]
    assert choose(tmp_path, "画净值回撤图")[0]["kind"] == "missing"
    assert choose(tmp_path, "画交易成本敏感性演示图")[0]["kind"] == "cost"
    assert choose(tmp_path, "用实际回测画交易成本敏感性图")[0]["kind"] == "missing"
    assert (
        choose(tmp_path, "画 RankIC 对比图，A=0.23，B=0.18，另有 ICIR")[0]["kind"]
        == "missing"
    )
    assert (
        choose(tmp_path, "画散点图\n波动,收益\n0.1,0.2\n0.2,0.3")[0]["kind"]
        == "scatter"
    )
    assert (
        choose(tmp_path, "画直方图\n序号,收益\n1,0.23\n2,0.21")[0]["kind"]
        == "histogram"
    )
    assert (
        choose(tmp_path, "画热力图\n行业,A,B\nA,1,0.1\nB,0.1,1")[0]["kind"] == "heatmap"
    )


def test_current_intent_and_data(tmp_path):
    previous = [{"role": "user", "text": "画 GARCH 持续性演示图"}]
    for question in ["证明 OLS 无偏性", "翻译下面这段话", "不要图，解释 GARCH 持续性"]:
        assert not select(
            tmp_path, previous + [{"role": "user", "text": question}], {"text": "证明"}
        )
    assert (
        choose(
            tmp_path,
            "画一张真实行情走势图",
            hint={"kind": "line", "rows": [["昨天", 42]]},
        )[0]["kind"]
        == "missing"
    )
    charts = choose(
        tmp_path,
        "请比较样本外 RankIC。以下仅用于展示。\nLasso 0.0836\nRF-PLS 0.0760\nOLS 0.0596\nRF-raw 0.0246",
    )
    assert charts[0]["kind"] == "bar"
    assert charts[0]["rows"][1] == ["RF-PLS", 0.076]
    assert "示例" in charts[0]["source"]


def test_empirical_limits(tmp_path):
    def table(q, data):
        return choose(tmp_path, q, attachments=[{"name": "结果.csv", "text": data}])[0]

    comparison = table(
        "比较股票和基准的相对走势",
        "日期,收盘价,基准指数\n2024-02-02,11,1800\n2024-02-01,10,2000",
    )
    assert comparison["rows"] == [["2024-02-01", 1, 1], ["2024-02-02", 1.1, 0.9]]
    ev = table(
        "绘制论文事件研究置信区间",
        "事件期,系数,下限,上限\n-1,-.1,-.2,.02\n0,.2,-.01,.4",
    )
    assert ev["kind"] == "event" and "结果.csv" in ev["source"]
    assert table("绘制论文置信区间", "变量,系数\n劳动,.4\n资本,.8")["kind"] == "table"
    assert (
        table("画净值与回撤图", "年份,年度收益\n2024,10%\n2025,-3%")["kind"] == "table"
    )
    assert table("请比较样本期不同的结果", "模型,RankIC\nA,.1\nB,.2")["kind"] == "table"
    assert (
        table("比较股票", "股票代码,EPS\n000001,1.2\n000002,1.3")["rows"][0][0]
        == "000001"
    )


def test_archived_observation_and_scoped_run(tmp_path):
    report = dict(
        name="测试股",
        code="000001",
        run="archive",
        date="2020-02-03",
        chart=[dict(date="2020-01-31", close=11), dict(date="2020-02-03", close=10)],
    )
    ref = observation_refs.archive(
        tmp_path, {"report": report, "subagent": {"taskId": "a" * 32, "parentRef": "p"}}
    )["observationRef"]
    history = [
        dict(role="user", text="看一下股价相对基准的走势", observationRefs=[ref])
    ]
    chart = select(tmp_path, history, {"text": "收盘"})[0]
    assert (
        chart["kind"] == "price"
        and chart["rows"][1][1] == 10
        and "缺同期基准" in chart["source"]
    )
    run = "ws_20200101_010101_abcdef"
    loc = tmp_path / run / "report_snapshot.json"
    loc.parent.mkdir()
    snap = dict(
        kind="prescreen",
        runId=run,
        evaluated=True,
        metrics={"group_means": [0.01, 0.02]},
        research_memory={
            "phase": "exploration",
            "holdout_touched": False,
            "feedback_allowed": True,
        },
    )
    loc.write_text(json.dumps(snap), encoding="utf8")
    assert choose(tmp_path, "画出分组图 " + run)[0]["kind"] == "bar"
    assert choose(tmp_path, "只要表格，分组表现 " + run)[0]["kind"] == "table"
    snap["research_memory"]["holdout_touched"] = True
    loc.write_text(json.dumps(snap), encoding="utf8")
    assert choose(tmp_path, "画出分组图 " + run)[0]["kind"] == "missing"


def test_saved_chat_streamlit_after_restart(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    monkeypatch.setattr(ws, "WORKDIR", root)
    monkeypatch.setattr(ws, "CHAT_SESSIONS_FILE", root / "chat_sessions.json")
    monkeypatch.setattr(_paths, "RUNS_DIR", str(tmp_path))
    cm = ws.ChatManager()
    sid, err = cm.start_turn("GARCH 持续性如何影响未来条件方差？", {})
    assert not err
    first = cm.snapshot(sid)["messages"][-1]
    assert first["charts"][0]["kind"] == "garch"
    cm.start_turn("证明 OLS 估计无偏", {}, sid=sid)
    restored = ws.ChatManager().snapshot(sid)["messages"]
    assert "charts" not in restored[-1]
    assert first["charts"] == read_saved(cm.store.path, sid, first["id"])
    assert read_saved(cm.store.path, sid, restored[-1]["id"]) == []
    app = AppTest.from_file(
        str(Path(ws.PKG_ROOT) / "scripts/simulation_dashboard/app.py"),
        default_timeout=30,
    )
    app.query_params.update(chat=sid, message=first["id"])
    app.run()
    assert (
        not app.exception
        and app.metric[0].value == "6.58 期"
        and app.metric[1].value == "2.162"
    )
    app.slider[0].set_value(0.5).run()
    assert (
        not app.exception
        and app.metric[0].value == "1.00 期"
        and app.metric[1].value == "1.006"
    )
