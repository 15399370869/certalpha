"""Conversational entry points for the two workspace research subagents."""
import json
import re

from . import branch_memory, costeer_development, observation_refs, research_subagents, stock_ai_review, task_llm

from .evaluation_protocol import content_hash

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


def bind_factor_turn(history, request, question, *, root=None):
    """Freeze a single turn before dispatch. Old clients get a read-only turn."""
    if request is None:
        request = {}
    if not isinstance(request, dict):
        raise ValueError("迭代操作参数无效")
    if "replayMessageId" in request:
        match = next((m for m in history if m.get("id") == request["replayMessageId"]
                      and m.get("role") == "user" and m.get("childRole") == "factor-iteration"
                      and m.get("text") == question), None)
        if set(request) != {"replayMessageId"} or not match or not request["replayMessageId"]:
            raise ValueError("找不到可重试的因子迭代轮次")
        replay_materials(match)
        return dict(match["factorTurn"])
    if set(request) - {"operation", "dataSource", "universe", "feedbackRunId"}:
        raise ValueError("迭代操作含未知字段")
    op = request.get("operation", "explain")
    source = request.get("dataSource", "csmar")
    universe = request.get("universe", "hs300")
    if op not in ("explain", "revise") or source not in ("static", "csmar") or universe not in ("hs300", "zz1000", "a500", "all") or (source == "static" and universe != "hs300"):
        raise ValueError("迭代操作、股票池或数据源无效")
    # A prohibition limited to other fields is compatible with revising a window.
    operation_text = re.sub(r"(?:不要|不用|无需|别|禁止|不能|不)(?:再)?(?:修改|改动|改写|更改|调整|改)"
                            r"(?:其他|其它|其余)(?:字段|参数|算子|部分|内容|条件|结构)", "", question)
    if op == "revise" and re.search(r"(?:不要|不用|无需|别|禁止|不必|不允许|不需要|不能|不)(?:再|做任何|进行|去)?(?:修改|改动|改写|改公式|更改|调整|生成)|(?:只需|仅需|只要|只|仅)(?:解释|分析|说明)", operation_text):
        raise ValueError("文字要求只解释或不修改，与本轮修改草稿冲突。请选择只解释，或澄清修改要求。")
    for m in reversed(history):
        if m.get("role") != "assistant" or m.get("childRole") != "factor-iteration":
            continue
        previous = m.get("factorTurn") or {}
        if (previous.get("dataSource","csmar"),previous.get("universe","hs300")) != (source, universe):
            continue
        receipt = m.get("costeer") or {}
        if receipt.get("expression") and receipt.get("accepted", True):
            seed = receipt["expression"]
            break
        if previous.get("feedbackRunId") and previous.get("previousExpression"):
            if root is None:
                continue
            try:
                _assert_feedback(root, previous)
            except ValueError:
                continue
            seed = previous["previousExpression"]
            break
    else:
        seed = ""
    turn = {"operation":op, "dataSource":source, "universe":universe, "previousExpression":seed}
    if "feedbackRunId" in request:
        from .branch_feedback import read_receipt
        feedback = read_receipt(root, request["feedbackRunId"], source, universe)
        turn.update(previousExpression=feedback["child_expression"], feedbackRunId=feedback["child_id"], branchFeedback=feedback)
    return turn


def replay_materials(message):
    snapshot = message.get("factorMaterials")
    if not snapshot:
        raise ValueError("此轮没有保存原始材料，请选择「按最新材料重新分析」。")
    if (not isinstance(snapshot, dict) or snapshot.get("version") != 1
            or not isinstance(snapshot.get("record"), dict)
            or content_hash(snapshot["record"]) != snapshot.get("sha256")):
        raise ValueError("此轮材料快照校验失败，请选择「按最新材料重新分析」。")
    return snapshot


def _assert_feedback(root, turn):
    from .branch_feedback import read_receipt
    feedback = turn.get("branchFeedback")
    if not feedback and not turn.get("feedbackRunId"):
        return
    try:
        live = read_receipt(root, turn.get("feedbackRunId"), turn["dataSource"], turn["universe"])
        if content_hash(live) == content_hash(feedback) and turn.get("previousExpression") == live["child_expression"]:
            return
    except (OSError, ValueError):
        pass
    raise ValueError("原轮父子比较已失效，请按最新材料重新分析。")


def _conversation_proofs(message):
    return [branch_memory.reference_proof(item["row"]) for item in message.get("factorEvidence", [])
            if item.get("scope", {}).get("protocol") or "evidence_sha256" in item["row"]]


def _validate_inputs(root, history_file, question, turn, record):
    """Revalidate eligibility without reranking or replacing the original provider bytes."""
    if record.get("turnHash") and record["turnHash"] != content_hash([question, turn]):
        raise ValueError("原轮操作或问题已变化，请按最新材料重新分析。")
    _assert_feedback(root, turn)
    if "branchFeedback" in record and record["branchFeedback"] != turn.get("branchFeedback"):
        raise ValueError("原轮比较与回执不一致，请按最新材料重新分析。")
    proofs = list(record.get("conversationExperiments", []))
    for dependency in record.get("conversationFeedback", []):
        _assert_feedback(root, dependency)
    if record.get("payload"):
        payload = json.loads(record["payload"])
        context = payload.get("材料", payload)
        if (context.get("本轮操作与范围") != turn
                or ("问题" in payload and payload["问题"] != question)):
            raise ValueError("原轮操作与快照不一致，请按最新材料重新分析。")
        for case in context["历史实验"]:
            if context.get("实验口径", {}).get("protocol") or "evidence_sha256" in case:
                proofs.append(branch_memory.reference_proof(case))
    branch_memory.check_references(history_file, turn["dataSource"], turn["universe"], proofs)


def eligible_dialogue(root, history_file, previous):
    """Check cited assistant claims once per scope, without changing the UI transcript."""
    blocked, groups = set(), {}
    for i, message in enumerate(previous):
        if message.get("role") != "assistant":
            continue
        turn = message.get("factorTurn") or {}
        if not isinstance(turn, dict):
            blocked.add(i)
            continue
        if not message.get("factorEvidence") and not turn.get("branchFeedback"):
            continue
        try:
            _assert_feedback(root, turn)
            proofs = _conversation_proofs(message)
            if proofs:
                key = (turn.get("dataSource", "csmar"), turn.get("universe", "hs300"))
                groups.setdefault(key, {})[i] = proofs
        except (KeyError, ValueError, TypeError, OSError, AttributeError):
            blocked.add(i)
    for (source, universe), group in groups.items():
        proofs = [p for entries in group.values() for p in entries]
        try:
            invalid = branch_memory.invalid_references(history_file, source, universe, proofs)
            blocked.update(i for i, entries in group.items() if any(p["version"] in invalid for p in entries))
        except (KeyError, ValueError, TypeError, OSError):
            blocked.update(group)
    return [m for i, m in enumerate(previous) if i not in blocked]


def freeze_materials(root, history_file, history, message):
    turn = message["factorTurn"]
    source, universe = turn["dataSource"], turn["universe"]
    turn_hash = content_hash([message["text"], turn])
    _assert_feedback(root, turn)
    if turn.get("branchFeedback") and turn["operation"] == "explain" and message["text"] == "相对父版本，这次修改验证了什么？":
        record = {"turnHash":turn_hash, "header":"本轮依据已归档的父子实验回执。","branchFeedback":turn["branchFeedback"],
                  "questionMessageId":message.get("id"),"question":message["text"]}
        return {"version":1,"sha256":content_hash(record),"record":record}
    _, _, references = branch_memory.iteration_references(history_file, source, universe)
    previous = [m for m in history if m.get("childRole") == "factor-iteration"
                and (m.get("factorTurn") or {}).get("dataSource","csmar") == source
                and (m.get("factorTurn") or {}).get("universe","hs300") == universe][-3:]
    previous = eligible_dialogue(root, history_file, previous)
    from .factor_chat_context import assemble
    observations = observation_refs.summaries(root, message.get("observationRefs", []), max_chars=None)
    encoded, sections, omitted = assemble(message, previous, observations, references)
    cases = sections["历史实验"]
    observations = sections["问股观察"]
    explain = turn["operation"] == "explain"
    pool = "沪深300静态快照" if source == "static" else {"hs300":"沪深300","zz1000":"中证1000","a500":"中证A500","all":"全市场"}[universe]
    header = f"参考范围为 {source.upper()} {pool}，可用实验截至 {references['cutoff']}，本轮采用 {len(cases)} 条同口径记录。"
    if omitted:
        header += f"另有 {len(omitted)} 条材料因长度省略，编号已记入本轮快照。"
    record = {"turnHash":turn_hash, "header":header, "payload":encoded, "omitted":omitted,
              "experimentSource":str(history_file),
              "messageIds":[entry["source"]["key"] for entry in sections["证据索引"]["对话"]],
              "questionMessageId":message.get("id"), "referenceVersion":references.get("version") or content_hash(references),
              "experiments":[{"runId":row["run_id"],"version":content_hash(row)} for row in cases],
              "observations":[{key:item["ref"][key] for key in ("taskId","snapshotSha256")} for item in observations]}
    included = [m for m in previous if m.get("id") in record["messageIds"]]
    record["conversationExperiments"] = [p for m in included for p in _conversation_proofs(m)]
    record["conversationFeedback"] = [m["factorTurn"] for m in included
                                      if m.get("role") == "assistant"
                                      and (m.get("factorTurn") or {}).get("branchFeedback")]
    if explain:
        from .chat_workflow import step_tools
        from .factor_chat_claims import PROMPT
        record["claimSchema"] = 1
        record["system"] = PROMPT + "\n" + step_tools("factor-iteration", turn["operation"]).prompt()
    else:
        from .factor_revision import freeze_revision
        record["revision"] = freeze_revision(message["text"], turn["previousExpression"])
    return {"version":1,"sha256":content_hash(record),"record":record}


def factor_turn(question, settings, stopped, turn, record):
    from .chat_workflow import step_tools
    policy = step_tools("factor-iteration", turn["operation"])
    header = record["header"]
    if turn.get("branchFeedback") and turn["operation"] == "explain":
        from .branch_feedback import explain
        header += "\n\n" + explain(record.get("branchFeedback",turn["branchFeedback"]))
        if question == "相对父版本，这次修改验证了什么？":
            return reply(header, "本地迭代回执")
    if not settings.get("api_key"):
        return reply(header+"\n\n当前未配置模型，未生成表达式。可在对话设置中配置模型后重新发送。")
    client = task_llm.client(settings, "factor_iteration_chat", response_format={"type":"json_object"})
    if turn["operation"] == "explain":
        from .factor_chat_claims import render
        if record.get("claimSchema") != 1:
            raise ValueError("此轮保留了旧版解释协议，请选择「按最新材料重新分析」以生成可核验判断。")
        raw = client.chat(record["system"], record["payload"])
        from .llm_adapter import _extract_json
        output = _extract_json(raw)
        if isinstance(output, dict):
            policy.require(output.get("action", "reply"))
        text, evidence = render(output, record["payload"])
        return reply(header+"\n\n"+text, client.last_model or client.model, factorEvidence=evidence)
    # Co-STEER treats a supplied seed as a finished first attempt. Include
    # the parent in the task so revisions must actually request new code.
    from .factor_revision import freeze_revision
    revision = record.get("revision") or freeze_revision(question, turn["previousExpression"])
    draft = policy.develop(client, revision["goal"], "", turn["dataSource"], context=record["payload"],
                           revision=revision, cancelled=stopped)
    status = "通过" if draft["accepted"] else "未通过"
    validation = "数据合同和语法检查"
    if revision.get("window") and draft.get("attempts"):
        validation = "单窗口修订检查"
        status += "。" + draft["attempts"][-1]["reason"].rstrip("。")
    last = draft["attempts"][-1] if draft.get("attempts") else {}
    reference = (last.get("intent_probe") or {}).get("reference")
    if reference:
        validation += "及合成行情参考评测"
        status += "。" + reference["reason"].rstrip("。")
        if reference["passed"]:
            case = reference["cases"][0]
            scores = "、".join(f"{stock} {score:.5g}" for stock, score in case["effective_scores"].items())
            status += f"。同起价样本的预期顺序为 {' > '.join(case['expected_order'])}，实际分数为 {scores}"
    return reply(f"{header}\n\n候选表达式\n\n```text\n{draft['expression']}\n```\n\n{validation}{status}。本轮未启动预筛或回测。",
                 client.last_model or client.model, costeer=draft)


def run(role, root, history_file, sid, question, messages, settings, stopped):
    history = messages[:-1]
    if role == "stock-inquiry":
        return stock_turn(root, sid, question, history, settings, stopped)
    if role == "factor-iteration":
        turn = messages[-1].get("factorTurn") or bind_factor_turn(history, None, question)
        current = messages[-1]
        snapshot = replay_materials(current) if "factorMaterials" in current else freeze_materials(
            root, history_file, history, {**current, "factorTurn":turn})
        _validate_inputs(root, history_file, question, turn, snapshot["record"])
        return {**factor_turn(question, settings, stopped, turn, snapshot["record"]), "factorTurn":turn}
    raise ValueError("未知研究子智能体")
