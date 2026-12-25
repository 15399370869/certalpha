"""Conversational entry points for the two workspace research subagents."""
import json
import re
from pathlib import Path

from . import branch_memory, chat_quote, costeer_development, observation_refs, research_subagents, task_llm, stock_chat_plan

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
    if stock_chat_plan.followup(question):
        prior = stock_chat_plan.previous_symbol(history)
        if prior:
            return prior
    raise ValueError("想分析哪只股票？请输入完整股票简称或六位代码，也可以一起写明想看的走势、风险或基本面。")


def stock_turn(root, sid, question, history, settings, stopped):
    history = [m for m in history if m.get("childRole")=="stock-inquiry"]
    quote, daily = stock_chat_plan.route(question,history)
    quote_text = ""
    requested_codes = []
    if quote:
        from .web_market_data import snapshot
        def fetch_quote(codes, day):
            requested_codes.extend(codes)
            if stopped():
                return "本轮查询已停止。"
            try:
                return chat_quote.render(snapshot(codes, day, output_dir=root / "stock_quote_evidence"))
            except (OSError, ValueError, TypeError, KeyError, ArithmeticError, AttributeError):
                return chat_quote.NO_DATA
        request = question
        if not chat_quote.CODE.search(question) and stock_chat_plan.followup(question):
            prior = stock_chat_plan.previous_symbol(history)
            if prior:
                request = prior+" "+question
        quote_text = chat_quote.request(request, history, fetch_quote)
        if not daily or stopped():
            return reply(quote_text, "同花顺行情查询", stockCodes=requested_codes, _visual_hint={"kind":"none"})
    try:
        symbol = _symbol(question, history)
        child, payload = research_subagents.unpack("stock-inquiry", {"parentRef": sid, "task": {"kind": "daily_review", "symbol": symbol}})
        observation = research_subagents.observe_stock(child, payload)
    except (ValueError, OSError, KeyError) as exc:
        reason = str(exc) if isinstance(exc,ValueError) else "本地日线归档暂不可用。"
        return reply((quote_text+"\n\n"+reason).strip(), stockCodes=requested_codes)
    text, scoped = stock_chat_plan.analyze(observation["report"], question)
    observation = {**observation, "report":scoped}
    record = observation_refs.archive(root, dict(observation,answer=text), question, payload[0])
    return reply((quote_text+"\n\n"+text).strip(), "同花顺行情查询与本地日频归档" if quote else "本地日频归档",
                 observationRefs=[record["observationRef"]])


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
        observation_refs.require_research_time(match.get("observationRefs", []))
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
    for i in range(len(history) - 1, -1, -1):
        m = history[i]
        if m.get("role") != "assistant" or m.get("childRole") != "factor-iteration":
            continue
        previous = m.get("factorTurn") or {}
        if (previous.get("dataSource","csmar"),previous.get("universe","hs300")) != (source, universe):
            continue
        receipt = m.get("costeer") or {}
        if receipt.get("expression") and receipt.get("accepted", True):
            original = history[i-1] if i and history[i-1].get("role") == "user" else {}
            record = (original.get("factorMaterials") or {}).get("record") or {}
            if record.get("experiments"):
                from .reference_policy import current_policy
                if record.get("referencePolicy") != current_policy():
                    continue
            seed = receipt["expression"]
            break
        if root and previous.get("feedbackRunId") and previous.get("previousExpression"):
            case = branch_memory.current_case(Path(root)/"history.jsonl", previous["feedbackRunId"])
            if case and case.get("branch_feedback") and case["branch_feedback"] == previous.get("branchFeedback"):
                seed = case["expression"]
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


def _recent_dialogue(history, references, source, universe):
    """Keep normal discussion, but don't re-import superseded evidence via an answer."""
    versions = {c["run_id"]:content_hash(c) for c in references["cases"]}
    selected = []
    skip_answer = False
    for m in history:
        turn = m.get("factorTurn") or {}
        if (m.get("childRole") != "factor-iteration" or turn.get("dataSource","csmar") != source
                or turn.get("universe","hs300") != universe):
            continue
        if m.get("role") == "user":
            record = (m.get("factorMaterials") or {}).get("record") or {}
            outside = any(observation_refs.observation_boundary(ref, references["cutoff"])
                          for ref in m.get("observationRefs", []))
            skip_answer = outside or "choiceV4" in record or bool(turn.get("feedbackRunId") or record.get("branchFeedback")) or any(
                not e.get("version") or versions.get(e.get("runId")) != e["version"]
                for e in record.get("experiments", []))
            if skip_answer:
                continue
        elif m.get("role") == "assistant":
            skip, skip_answer = skip_answer, False
            if skip or turn.get("feedbackRunId") or any(
                    versions.get((e.get("row") or {}).get("run_id")) != e.get("sha256")
                    for e in m.get("factorEvidence", [])):
                continue
        selected.append(m)
    return selected[-3:]


def freeze_materials(root, history_file, history, message):
    turn = message["factorTurn"]
    observation_refs.require_research_time(message.get("observationRefs", []))
    source, universe = turn["dataSource"], turn["universe"]
    if message["text"].startswith(("因子证据","约束生成")):
        from .factor_choice_chat import freeze
        try:
            choice = freeze(message["text"],turn,history)
        except (ValueError, OSError, KeyError, TypeError, StopIteration):
            choice = {"answer":"第四期开发记录缺失或校验未通过，未发送模型请求。"}
        record = {"header":"第四期研究","choiceV4":choice,"question":message["text"],
                  "operation":turn["operation"],"source":source,"universe":universe}
        return {"version":1,"sha256":content_hash(record),"record":record}
    if turn.get("branchFeedback") and turn["operation"] == "explain" and message["text"] == "相对父版本，这次修改验证了什么？":
        record = {"header":"本轮只读归档的父子实验回执。历史差值不自动带入新研究。","branchFeedback":turn["branchFeedback"],
                  "questionMessageId":message.get("id"),"question":message["text"]}
        return {"version":1,"sha256":content_hash(record),"record":record}
    eligible, _, references = branch_memory.iteration_references(history_file, source, universe)
    observation_refs.require_research_time(message.get("observationRefs", []), references["cutoff"])
    if turn.get("branchFeedback"):
        case = branch_memory.current_case(history_file, turn["feedbackRunId"])
        if not case or case["comparison"] != references["scope"] or case.get("branch_feedback") != turn["branchFeedback"]:
            raise ValueError("该父子回执不在当前可用参考范围。可查看归档回执，或按当前口径重新预筛。")
    previous = _recent_dialogue(history, references, source, universe)
    from .factor_chat_context import assemble
    observations = observation_refs.summaries(root, message.get("observationRefs", []), max_chars=None)
    encoded, sections, omitted = assemble(message, previous, observations, references)
    originals = {row["run_id"]:row for row in references["cases"]}
    cases = [originals[r["run_id"]] for r in sections["历史实验"]]
    observations = sections["问股观察"]
    explain = turn["operation"] == "explain"
    pool = "沪深300静态快照" if source == "static" else {"hs300":"沪深300","zz1000":"中证1000","a500":"中证A500","all":"全市场"}[universe]
    header = f"参考范围为 {source.upper()} {pool}，可用实验截至 {references['cutoff']}，本轮采用 {len(cases)} 条同口径记录。"
    header += references.get("notice", "")
    if omitted:
        header += f"另有 {len(omitted)} 条材料因长度省略，编号已记入本轮快照。"
    record = {"header":header, "payload":encoded, "omitted":omitted,
              "experimentSource":str(history_file), "referencePolicy":references.get("policy"),
              "messageIds":[entry["source"]["key"] for entry in sections["证据索引"]["对话"]],
              "questionMessageId":message.get("id"), "referenceVersion":references.get("version") or content_hash(references),
              "experiments":[{"runId":row["run_id"],"version":content_hash(row)} for row in cases],
              "observations":[{key:item["ref"][key] for key in ("taskId","snapshotSha256")} for item in observations]}
    if explain:
        from .chat_workflow import step_tools
        from .factor_chat_claims import PROMPT
        record["claimSchema"] = 1
        record["system"] = PROMPT + "\n" + step_tools("factor-iteration", turn["operation"]).prompt()
    else:
        from .factor_revision import freeze_revision
        from .proposal_review import revision_review
        record["revision"] = freeze_revision(message["text"], turn["previousExpression"])
        cited={r["run_id"] for r in cases}
        record["proposal_review"] = revision_review([r for r in eligible if r["run_id"] in cited],
                                                    turn,record["revision"])
    return {"version":1,"sha256":content_hash(record),"record":record}


def factor_turn(question, settings, stopped, turn, record):
    from .chat_workflow import step_tools
    policy = step_tools("factor-iteration", turn["operation"])
    header = record["header"]
    if "choiceV4" in record:
        from .factor_choice_chat import answer
        if (question,turn["operation"],turn["dataSource"],turn["universe"]) != (
                record["question"],record["operation"],record["source"],record["universe"]):
            raise ValueError("第四期请求与已冻结材料不符")
        choice = record["choiceV4"]
        client = None
        if "slot" in choice and settings.get("api_key") and not stopped():
            policy.require("costeer_factor")
            client = task_llm.client(settings, "factor_iteration_chat", response_format={"type":"json_object"})
        return reply(model=(client.model if client else "本地工具"),**answer(choice,client,policy,stopped))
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
    if record.get("proposal_review"):
        from .proposal_review import review_text
        header += "\n\n"+review_text(record["proposal_review"])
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
            status += f"。首组样本的预期顺序为 {' > '.join(case['expected_order'])}，实际分数为 {scores}"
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
        return {**factor_turn(question, settings, stopped, turn, snapshot["record"]), "factorTurn":turn}
    raise ValueError("未知研究子智能体")
