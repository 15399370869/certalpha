"""Dispatch only the tools assigned to each research subagent."""
import re
from uuid import uuid4

from . import strategy_agent


def unpack(role, body):
    key = {"factor-iteration": "factor", "stock-inquiry": "task"}.get(role)
    if not key or not isinstance(body, dict) or set(body) - ({"question"} if role == "stock-inquiry" else {"observationRefs"}) != {"parentRef", key}:
        raise ValueError("子任务参数不匹配")
    parent = body["parentRef"]
    if not isinstance(parent, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", parent):
        raise ValueError("主线引用无效")
    payload = body[key]
    if not isinstance(payload, dict):
        raise ValueError("缺少子任务范围")
    if role == "factor-iteration":
        allowed = {"id","name","expression","family","hypothesis","mechanism","model","data_source",
                   "universe","memory_mode","target_family","subfamily","reference_version","selected_parent","selection_receipt","research_intent","expected_window"}
        if set(payload) - allowed or payload.get("memory_mode") not in ("retrieve","branch"):
            raise ValueError("迭代仅支持检索历史实验或继承父实验")
        if "expected_window" in payload and (type(payload["expected_window"])!=int or not 1<=payload["expected_window"]<=1024):
            raise ValueError("回看窗口限 1–1024 日")
        if any(not isinstance(v, str) or len(v) > 256 for k,v in payload.items() if k!="expected_window"):
            raise ValueError("迭代参数无效")
    if role == "stock-inquiry":
        question = body.get("question", "")
        if not isinstance(question, str) or len(question) > 500:
            raise ValueError("问题限 500 字")
        payload = (payload, question.strip())
    return {"role": role, "parentRef": parent, "taskId": uuid4().hex}, payload


def propose_execution_revision(child, payload, *, verified_finding):
    """One permitted change. This child can propose, never execute, spend budget or publish."""
    from .external_factor_registry import translate_qlib_expression
    from .factor_search.canonicalize import canonicalize
    if (child.get('role')!='factor-iteration' or not child.get('taskId')
            or not re.fullmatch('[a-f0-9]{64}',child.get('parentRef',''))
            or not isinstance(verified_finding,dict) or verified_finding.get('kind')!='verified_execution_debit'
            or not verified_finding.get('cost_cents',0)>0 or not verified_finding.get('drag',0)<0
            or set(payload)!={'memory_mode','expression','selection_receipt','research_intent','data_source','universe'}
            or payload['selection_receipt']!=child['parentRef'] or payload['memory_mode']!='branch'
            or payload['research_intent']!='verified_execution_debit'
            or payload['data_source']!='csmar' or payload['universe']!='hs300'):
        raise ValueError('因子迭代只接收已按原账本复核的执行成本问题')
    translation=translate_qlib_expression(payload['expression'])
    if translation.get('status')!='TRANSLATABLE':
        raise ValueError('母因子尚无受支持的表达式映射，不能代换其他因子')
    expression=translation['translated_expression']
    return dict(role=child['role'],reason=verified_finding['kind'],expression=expression,
                canonical=canonicalize(expression),source_formula=payload['expression'],
                proposal='retention_buffer',buffer=5,budget=1,
                hypothesis='保留上次目标中仍位于前 35 名的股票，可能减少无效换手和成本。',
                falsifier='若换手与成本未同时降低、扣费收益不增加或回撤扩大，放弃本轮改动。',
                authority='development_only')


def observe_stock(child, payload, *, review=None):
    parameters, question = payload
    if parameters.get("kind") == "performance_attribution":
        # Only the dashboard can supply the locally verified report. Never trust
        # a posted report or use latest quotes to explain a historical interval.
        if (review is None or child.get("role") != "stock-inquiry" or question
                or review.get("kind") != "historical_replay"
                or parameters != {"kind":"performance_attribution", "report_sha256":review["report_sha256"]}
                or child["parentRef"] != review["report_sha256"]):
            raise ValueError("归因任务必须绑定当前复盘账本")
        from .stock_attribution import assess_report
        result = assess_report(review)
        return {"subagent":child, "result":result, "answer":"\n".join(n["text"] for n in result["notes"])}
    if parameters.get("kind") in ("daily_review", "resolve_name"):
        from .stock_daily_review import ROOT, archive, load, resolve, review
        if set(parameters) != {"kind", "symbol"} or not isinstance(parameters["symbol"], str) or question:
            raise ValueError("请提供股票名称或代码")
        if parameters["kind"] == "resolve_name":
            base = ROOT / "certalpha_runs/market_tools"
            item = resolve(parameters["symbol"], archive(base/"runs"/load(base/"active.json")["run_id"]))
            return {"code": item["code"].split(".")[0], "name": item["name"]}
        report = review(parameters["symbol"])
        return {"subagent": child, "report": report}
    task = strategy_agent.bind_task(parameters)
    strategy_agent.guard_question(task, question)
    if question:
        if re.search(r"估值|新闻|目标价|买入|卖出|下单|财报|市盈率|预测|涨停|主力|资金流", question):
            raise ValueError("此支线只能回答历史策略条件和行情证据，暂不支持该类问题。")
        rules = (("reversal_20", "反转|反弹"), ("low_volatility_60", "低波|波动"),
                 ("trend_ma20", "趋势|均线|走势"))
        selected = [k for k, pattern in rules if re.search(pattern, question)]
        if selected:
            task = strategy_agent.bind_task({**parameters, "strategies": selected})
        elif not re.search(r"条件|策略|证据|缺口|数据不足", question):
            raise ValueError("请指出想查看的策略，例如“是否高于 20 日均线？”")
    observation = strategy_agent.assess(task)
    return {"subagent": child, "result": observation,
            "answer": strategy_agent.render_observation(observation)}
