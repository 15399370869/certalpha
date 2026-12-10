"""Conversational entry points for the two workspace research subagents."""
import json
import re

from . import branch_memory, costeer_development, observation_refs, research_subagents, stock_ai_review, task_llm

ROLES = ("factor-iteration", "stock-inquiry")


def reply(text, model="本地工具", **extra):
    return {"text": text, "model": model, **extra}


def _symbol(question, history):
    from .stock_daily_review import ROOT, archive, load
    base = ROOT / "certalpha_runs/market_tools"
    stocks = archive(base / "runs" / load(base / "active.json")["run_id"])
    found = set(re.findall(r"(?<!\d)\d{6}(?!\d)", question))
    for stock in stocks:
        if stock["name"] and stock["name"].upper() in question.upper():
            found.add(stock["code"].split(".")[0])
    if len(found) == 1:
        return found.pop()
    if len(found) > 1:
        raise ValueError("这条消息包含多只股票，请先选一只进行分析。")
    if re.fullmatch(r"(?:那|再|看看|分析|请|继续|说说|它|这只股票|该股|的|呢|风险|走势|成交量|基本面|均线|估值|回撤|怎么样|如何|有什么|[，。？?\s])+", question):
        for m in reversed(history):
            if m.get("childRole") == "stock-inquiry" and m.get("role") == "assistant" and m.get("observationRefs"):
                return m["observationRefs"][0]["stocks"][0]
    raise ValueError("想分析哪只股票？请输入完整股票简称或六位代码，也可以一起写明想看的走势、风险或基本面。")


def stock_turn(root, sid, question, history, settings, stopped):
    if re.search(r"\d{4}[-/.年]|去年|上个月|上月|截至当时|回到当时", question):
        return reply("日频诊断使用最近一次本地归档。查询指定历史时点，请从「更多工具」进入历史策略条件，指定日期和股票。")
    try:
        symbol = _symbol(question, history)
        child, payload = research_subagents.unpack("stock-inquiry", {"parentRef": sid, "task": {"kind": "daily_review", "symbol": symbol}})
        observation = research_subagents.observe_stock(child, payload)
    except ValueError as exc:
        return reply(str(exc))
    record = observation_refs.archive(root, observation, "", payload[0])
    ref, report = record["observationRef"], record["report"]
    lines = [report["summary"]]
    for pattern, title in [(r"成交|量能|走势|行情","行情与区间表现"),(r"风险|回撤","风险与数据边界"),
                           (r"基本面|业绩|利润|营收|财报","基本面"), (r"估值","估值"), (r"公告|事件","公告与事件"),
                           (r"均线|技术|MACD","技术面"), (r"资金|融资|融券","资金面")]:
        if re.search(pattern, question):
            for section in report["sections"]:
                if title in section["title"]:
                    lines.append("**"+section["title"]+"**（"+section["source"]+"）\n"+"\n".join(f"- {k}：{v}" for k,v in section["rows"][:6]))
    model = "本地日频归档"
    if settings.get("api_key") and not stopped():
        request = {k:ref[k] for k in ("taskId","snapshotSha256")}
        try:
            # Each observation has a separate interpretation receipt under the same configured model.
            answer = stock_ai_review.interpret(root, {"parentRef":sid, "observation":request},
                                               {k:v for k,v in settings.items() if k!="llm_task"})
            model = answer["model"]
            for item in answer["items"]:
                cited = "、".join(f"{f['label']} {f['value']}" for f in item["evidence"])
                lines.append(item["text"]+"\n\n依据："+cited)
        except ValueError as exc:
            lines.append(str(exc)+" 本轮仅展示本地证据。")
    else:
        lines.append("本轮仅展示本地归档，未调用模型。")
    return reply("\n\n".join(lines), model, observationRefs=[ref])


def factor_turn(root, history_file, sid, question, history, refs, settings, stopped):
    _, scope = research_subagents.unpack("factor-iteration", {"parentRef":sid, "factor":{
        "data_source":"csmar", "universe":"hs300", "memory_mode":"retrieve"}})
    source = scope["data_source"]
    _, _, references = branch_memory.iteration_references(history_file, source, scope["universe"])
    header = f"参考范围为 CSMAR 沪深300，可用实验截至 {references['cutoff']}，同口径记录 {len(references['cases'])} 条。"
    if not settings.get("api_key"):
        return reply(header+"\n\n当前未配置模型，未生成表达式。可在对话设置中配置模型后重新发送。")
    previous = [m for m in history if m.get("childRole") != "stock-inquiry"]
    seed = next((m["costeer"]["expression"] for m in reversed(previous) if (m.get("costeer") or {}).get("expression")), "")
    context = {"对话": [str(m["text"])[:350] for m in previous[-3:]],
               "问股观察": observation_refs.summaries(root, refs), "历史实验":references["cases"]}
    client = task_llm.client(settings, "factor_iteration_chat", response_format={"type":"json_object"})
    if re.search(r"解释|为什么|为何|分析|比较|缺点|逻辑|风险|适用|思路|相关性", question) and not re.search(r"生成|改为|改成|缩短|延长|修改|设计|构造|实现", question):
        raw = client.chat("你是因子迭代子智能体。用简明中文回答当前研究问题，只使用给出的研究材料。区分假设与已验证的历史结果，不编造指标，不宣称启动回测。返回 JSON 对象，answer 字段是回答。",
                          json.dumps({"问题":question,"候选表达式":seed,"材料":context},ensure_ascii=False)[:16000])
        from .llm_adapter import _extract_json
        output = _extract_json(raw)
        if not isinstance(output, dict) or not isinstance(output.get("answer"), str) or not output["answer"].strip():
            raise ValueError("模型未返回有效的因子分析。")
        return reply(header+"\n\n"+output["answer"], client.last_model or client.model)
    # Co-STEER treats a supplied seed as a finished first attempt. Include
    # the parent in the task so revisions must actually request new code.
    if seed:
        context = {"上一版候选（根据当前要求修订）":seed, **context}
    draft = costeer_development.develop(client, question, "", source, context=json.dumps(context, ensure_ascii=False), cancelled=stopped)
    status = "通过" if draft["accepted"] else "未通过"
    return reply(f"{header}\n\n候选表达式\n\n```text\n{draft['expression']}\n```\n\n数据合同和语法检查{status}。本轮未启动预筛或回测。",
                 client.last_model or client.model, costeer=draft)


def run(role, root, history_file, sid, question, messages, settings, stopped):
    history = messages[:-1]
    if role == "stock-inquiry":
        return stock_turn(root, sid, question, history, settings, stopped)
    if role == "factor-iteration":
        return factor_turn(root, history_file, sid, question, history, messages[-1].get("observationRefs", []), settings, stopped)
    raise ValueError("未知研究子智能体")
