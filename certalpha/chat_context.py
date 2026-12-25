"""长对话上下文装配: 原文保留、结构化摘要、按需取回。

本模块只负责确定性的预算计算与装配; 摘要文本由调用方注入的 summarizer 生成。
摘要失败、缺字段或引用了不存在的消息时一律回退到原文范围, 并把失败原因显式
返回给调用方——不用推测内容补位, 也不把助手旧回答当作已验证事实。

预算参数(环境变量, 缺省值即可用):
    CERTALPHA_CHAT_CONTEXT_WINDOW       模型上下文窗口(默认 32768)
    CERTALPHA_CHAT_HISTORY_RATIO        历史占窗口比例(默认 0.4)
    CERTALPHA_CHAT_HISTORY_MAX_TOKENS   历史预算硬上限(默认 0, 表示不额外限制)
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Callable, Iterable, Sequence

SUMMARY_HEADINGS = (
    "任务目标",
    "用户明确要求和约束",
    "已确认的决定",
    "已完成的工作及证据",
    "尚未完成",
    "存在争议或不确定的事项",
    "下一步",
    "对应原始消息",
)

# 摘要覆盖单条消息时的截断长度: 保留开头与结尾, 避免把关键参数落在中间被截掉。
SUMMARY_SOURCE_CHARS = 1200
SUMMARY_SOURCE_TOTAL_CHARS = 24000
SUMMARY_MAX_CHARS = 4000

RECALL_HINT_RE = re.compile(
    r"之前|上次|上回|早先|先前|原文|原话|原样|答应|约定|记不记得|还记得|找出来|翻出来|那条")
MESSAGE_ID_RE = re.compile(r"\bm_[0-9a-f]{8,16}\b")
CJK_RE = re.compile(r"[\u3400-\u9fff]")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{2,}|\d{3,}")


# ---------------------------------------------------------------------------
# 预算与计量
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """保守估算 token: 中日韩字符按 ~1 token/字, 其余按 ~3.6 字符/token。

    只用于预算规划, 不用于计费; 宁可高估, 留出回答与工具结果的空间。
    """
    text = str(text or "")
    if not text:
        return 0
    cjk = len(CJK_RE.findall(text))
    other = len(text) - cjk
    return max(1, math.ceil(cjk + other / 3.6))


def message_tokens(message: dict) -> int:
    return 4 + estimate_tokens(str(message.get("text") or message.get("content") or ""))


def context_window() -> int:
    try:
        window = int(os.environ.get("CERTALPHA_CHAT_CONTEXT_WINDOW", "131072") or 0)
    except ValueError:
        window = 131072
    return window if window > 0 else 131072


def history_budget() -> int:
    window = context_window()
    try:
        ratio = float(os.environ.get("CERTALPHA_CHAT_HISTORY_RATIO", "0.6") or 0)
    except ValueError:
        ratio = 0.6
    try:
        cap = int(os.environ.get("CERTALPHA_CHAT_HISTORY_MAX_TOKENS", "0") or 0)
    except ValueError:
        cap = 0
    ratio = ratio if 0 < ratio <= 0.9 else 0.6
    budget = max(512, int(window * ratio))
    if cap > 0:
        budget = min(budget, cap)
    return budget


def recall_requested(query: str) -> bool:
    return bool(RECALL_HINT_RE.search(str(query or "")))


def _trim_to_tokens(text: str, budget: int) -> str:
    if budget <= 0:
        return ""
    if estimate_tokens(text) <= budget:
        return text
    # 逐字符收缩开销大, 用保守比例估计后截断, 再留标记。
    ratio = budget / max(1, estimate_tokens(text))
    keep = max(1, int(len(text) * ratio * 0.92))
    return text[:keep] + "\n…(本块因预算被截断)"


def to_history(messages: Iterable[dict]) -> list[dict]:
    out = []
    for m in messages:
        role = str(m.get("role") or "")
        if role not in ("user", "assistant"):
            continue
        out.append({"role": role, "content": str(m.get("text") or "")})
    return out


# ---------------------------------------------------------------------------
# 摘要: 提示词、校验、渲染
# ---------------------------------------------------------------------------

SUMMARY_SYSTEM = (
    "你是对话归档员。只依据给定消息生成结构化摘要, 不补充任何外部知识。"
    "规则: 助手提出的建议不得写成用户已批准的决定; 计划执行不得写成已完成; "
    "探索性观察不得写成正式结论; 金额、日期、实验ID、表达式、关键参数保留原文写法; "
    "每一项尽量标注来源消息ID, 格式为 (来源: m_xxxx)。"
    "若某节没有内容, 写“无”, 不要编造。"
)


def build_summary_prompt(messages: Sequence[dict], previous_summary: str = "") -> str:
    """构造摘要提示词; 消息按 ID 标注, 便于摘要回指原文。"""
    lines = []
    if previous_summary:
        lines.append("[已有摘要, 仅作参考, 不要重复已覆盖内容]\n" + previous_summary)
    lines.append("[待摘要的较早对话]")
    used = 0
    for m in messages:
        mid = str(m.get("id") or "(无ID)")
        role = str(m.get("role") or "")
        text = str(m.get("text") or "")
        if len(text) > SUMMARY_SOURCE_CHARS:
            text = text[:SUMMARY_SOURCE_CHARS // 2] + "\n…\n" + text[-SUMMARY_SOURCE_CHARS // 2:]
        block = f"--- {mid} [{role}] ---\n{text}"
        used += len(block)
        if used > SUMMARY_SOURCE_TOTAL_CHARS:
            lines.append("...(更早消息因长度未纳入本次摘要)")
            break
        lines.append(block)
    lines.append("[输出要求] 严格使用以下八个标题, 每节独立成段:")
    lines.extend(f"## {h}" for h in SUMMARY_HEADINGS)
    lines.append("最后在“对应原始消息”一节列出本次摘要覆盖的消息ID, 逗号分隔。")
    return "\n\n".join(lines)


def parse_summary(text: str, valid_ids: Iterable[str] = ()) -> dict | None:
    """解析并校验模型摘要。

    缺任一必需标题 → None(调用方回退原文)。引用了不存在的消息ID → 丢弃该引用,
    并记录 dropped_refs; 不因为引用问题保留伪造来源。
    """
    raw = str(text or "").strip()
    if not raw:
        return None
    # 兼容强制 JSON 输出的客户端: 模型可能把八节写成 JSON 对象
    try:
        loaded = json.loads(raw)
    except (ValueError, TypeError):
        loaded = None
    if isinstance(loaded, dict) and any(loaded.get(h) for h in SUMMARY_HEADINGS):
        sections = {h: str(loaded.get(h) or "无").strip() for h in SUMMARY_HEADINGS}
        valid_json = {str(i) for i in valid_ids if i}
        found = []
        for value in loaded.values():
            if isinstance(value, str):
                found.extend(MESSAGE_ID_RE.findall(value))
        refs = list(dict.fromkeys(found))
        dropped = [mid for mid in refs if valid_json and mid not in valid_json]
        return {"sections": sections,
                "refs": [mid for mid in refs if mid not in dropped],
                "dropped_refs": dropped, "chars": len(raw)}
    # 归一化标题行: 允许 #、**、序号、全角冒号等写法
    heading_positions = []
    for heading in SUMMARY_HEADINGS:
        pattern = re.compile(
            r"(?m)^\s*(?:#{1,4}\s*)?(?:\*\*)?\s*(?:\d+[.、)]\s*)?"
            + re.escape(heading) + r"\s*(?:\*\*)?\s*[:：]?\s*$")
        match = pattern.search(raw)
        if not match:
            return None
        heading_positions.append((match.start(), match.end(), heading))
    heading_positions.sort()
    sections: dict[str, str] = {}
    for idx, (_, end, heading) in enumerate(heading_positions):
        stop = heading_positions[idx + 1][0] if idx + 1 < len(heading_positions) else len(raw)
        body = raw[end:stop].strip()
        body = re.sub(r"^(?:\*\*)?\s*[:：]\s*", "", body).strip()
        sections[heading] = body
    valid = {str(i) for i in valid_ids if i}
    refs = []
    for mid in MESSAGE_ID_RE.findall(raw):
        if mid not in refs:
            refs.append(mid)
    dropped = [mid for mid in refs if valid and mid not in valid]
    kept = [mid for mid in refs if mid not in dropped]
    return {"sections": sections, "refs": kept, "dropped_refs": dropped,
            "chars": len(raw)}


def render_summary_block(summary: dict) -> str:
    """把摘要渲染成一条 system 消息; 明确声明它不是原文。"""
    sections = summary.get("sections") or {}
    version = summary.get("version", "?")
    lines = [f"[较早对话摘要 v{version} · 可核查, 不是原文]",
             "冲突时以原文为准; 需要细节时按消息ID取回原文, 不得用摘要补造事实。"]
    for heading in SUMMARY_HEADINGS:
        body = str(sections.get(heading) or "无").strip()
        lines.append(f"{heading}: {body}")
    refs = summary.get("refs") or []
    if refs:
        lines.append("可回查消息ID: " + ", ".join(refs))
    if summary.get("dropped_refs"):
        lines.append("已丢弃无效引用: " + ", ".join(summary["dropped_refs"]))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 按需取回
# ---------------------------------------------------------------------------

def _terms(text: str) -> set[str]:
    text = str(text or "")
    terms = {w.lower() for w in WORD_RE.findall(text)}
    cjk = "".join(CJK_RE.findall(text))
    terms.update(cjk[i:i + 2] for i in range(len(cjk) - 1))
    return {t for t in terms if len(t) >= 2}


def retrieve_older(messages: Sequence[dict], query: str, budget_tokens: int,
                   exclude_ids: Iterable[str] = ()) -> dict:
    """按关键词重合度取回更早的原文片段; 无命中时返回说明, 不返回空泛推测。"""
    if budget_tokens <= 0:
        return {"excerpts": [], "note": "检索预算为 0, 未取回更早原文"}
    wanted = _terms(query)
    exclude = {str(i) for i in exclude_ids if i}
    scored = []
    for m in messages:
        if str(m.get("id") or "") in exclude:
            continue
        if m.get("role") not in ("user", "assistant"):
            continue
        text = str(m.get("text") or "")
        score = len(wanted & _terms(text))
        if score:
            scored.append((score, m))
    if not scored:
        return {"excerpts": [],
                "note": "没有按关键词命中的更早原文; 如需指定范围请给出消息ID或时间"}
    scored.sort(key=lambda item: item[0], reverse=True)
    picked, used = [], 0
    for score, m in scored:
        cost = message_tokens(m)
        if used + cost > budget_tokens:
            continue
        picked.append(m)
        used += cost
        if used >= budget_tokens * 0.9:
            break
    picked.sort(key=lambda m: str(m.get("ts") or ""))
    return {"excerpts": picked, "note": "",
            "tokens": sum(message_tokens(m) for m in picked)}


def render_retrieval_block(result: dict) -> str:
    excerpts = result.get("excerpts") or []
    if not excerpts:
        return "[按需取回] " + str(result.get("note") or "无结果")
    lines = ["[按需取回的历史原文 · 仅作参考, 需与当前证据分开表述]"]
    for m in excerpts:
        lines.append(f"--- {m.get('id')} [{m.get('role')}] ---\n{str(m.get('text') or '')}")
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# 装配
# ---------------------------------------------------------------------------

def assemble(previous: Sequence[dict], *, session_id: str, budget_tokens: int,
             memory_items: Sequence[dict] = (), summary: dict | None = None,
             summarizer: Callable[[str], str] | None = None,
             query: str = "",
             memory_text: str = "") -> dict:
    """按“记忆 → 摘要 → 最近原文 → 按需取回”的顺序装配本轮历史。

    返回 history(直接赋给 ChatSession.history)、usage(本轮用量, 供页面展示)、
    new_summary(需要落库的新摘要)、error(摘要失败原因)。
    """
    messages = [m for m in previous if m.get("role") in ("user", "assistant")]
    original_tokens = sum(message_tokens(m) for m in messages)
    usage = {
        "session_id": session_id,
        "budget_tokens": int(budget_tokens),
        "original_tokens": original_tokens,
        "mode": "full",
        "sent_messages": len(messages),
        "summarized_messages": 0,
        "memory_ids": [str(m.get("id")) for m in memory_items],
        "summary_version": (summary or {}).get("version"),
        "recalled_ids": [],
        "error": "",
    }
    if original_tokens <= budget_tokens:
        history = []
        if memory_text:
            history.append({"role": "system", "content": memory_text})
        if summary:
            history.append({"role": "system", "content": render_summary_block(summary)})
        history.extend(to_history(messages))
        usage["sent_tokens"] = sum(message_tokens({"text": h["content"]}) for h in history)
        return {"history": history, "usage": usage, "new_summary": None, "error": ""}

    # 预算分配: 记忆 ≤20%, 摘要 ≤30%, 取回 ≤10%, 其余留给最近原文
    blocks: list[dict] = []
    mem_budget = int(budget_tokens * 0.2)
    summary_budget = int(budget_tokens * 0.3)
    recall_budget = int(budget_tokens * 0.1) if recall_requested(query) else 0
    if memory_text:
        blocks.append({"role": "system",
                       "content": _trim_to_tokens(memory_text, mem_budget)})

    # 从末尾保留最近原文, 至少保留最后一个来回(避免只剩半句助手回复)
    recent: list[dict] = []
    recent_tokens = 0
    recent_cap = int(budget_tokens * 0.6)
    min_recent = min(2, len(messages))
    for m in reversed(messages):
        cost = message_tokens(m)
        if len(recent) >= min_recent and (
                recent_tokens + cost > recent_cap or
                recent_tokens > budget_tokens * 0.75):
            break
        recent.append(m)
        recent_tokens += cost
    recent.reverse()
    older = messages[:len(messages) - len(recent)]

    covered = {str(i) for i in (summary or {}).get("covered_ids", []) if i}
    uncovered = [m for m in older if str(m.get("id") or "") not in covered]
    new_summary = None
    error = ""
    summary_block = render_summary_block(summary) if summary else ""
    if uncovered:
        if summarizer is None:
            error = "未配置摘要器, 较早原文未发送"
        else:
            prompt = build_summary_prompt(uncovered,
                                          previous_summary=summary_block)
            try:
                raw = summarizer(prompt)
            except Exception as exc:  # noqa: BLE001 — 失败必须显式降级
                raw = ""
                error = f"摘要生成失败: {type(exc).__name__}: {str(exc)[:160]}"
            parsed = parse_summary(raw, valid_ids=[str(m.get("id") or "") for m in older])
            if parsed is None:
                error = error or "摘要格式不合格(缺少必需字段), 已保留原文范围"
            else:
                new_summary = {
                    **parsed,
                    "covered_ids": [str(m.get("id") or "") for m in uncovered],
                    "source_chars": sum(len(str(m.get("text") or "")) for m in uncovered),
                }
                summary_block = render_summary_block(new_summary)
    if summary_block:
        blocks.append({"role": "system",
                       "content": _trim_to_tokens(summary_block, summary_budget)})

    history = list(blocks)
    history.extend(to_history(recent))

    recalled_ids: list[str] = []
    if recall_budget > 0 and older:
        found = retrieve_older(older, query, recall_budget,
                               exclude_ids=[m.get("id") for m in recent])
        if found["excerpts"]:
            history.append({"role": "system", "content": render_retrieval_block(found)})
            recalled_ids = [str(m.get("id") or "") for m in found["excerpts"]]
        else:
            history.append({"role": "system", "content": render_retrieval_block(found)})

    if error:
        history.insert(0, {"role": "system", "content":
            f"[上下文提示] {error}; 较早 {len(older)} 条消息未随本轮发送。"
            "如需其中细节, 请指明消息ID或时间范围取回原文; 不要凭摘要或记忆补造。"})
    usage.update({
        "mode": "degraded" if error else ("summarized" if new_summary or summary else "budgeted"),
        "sent_messages": len(recent),
        "summarized_messages": len(uncovered) if (new_summary or summary_block) else 0,
        "recalled_ids": recalled_ids,
        "dropped_older": len(older),
        "error": error,
        "sent_tokens": sum(message_tokens({"text": h["content"]}) for h in history),
    })
    if new_summary is not None:
        usage["summary_version"] = None   # 由存储层写入版本号后回填
    return {"history": history, "usage": usage, "new_summary": new_summary, "error": error}


def _fit_content(text: str, budget: int) -> str:
    """Fit a message including its envelope, even with mixed CJK and latin text."""
    remaining = budget - 4
    if remaining <= 0:
        return ""
    if estimate_tokens(text) <= remaining:
        return text
    marker = "…[节选]…"
    if estimate_tokens(marker) >= remaining:
        return ""
    # Keep the instruction at the start and the conclusion at the end.
    lo, hi = 0, min(len(text)-1, int(remaining * 3.6))
    def excerpt(n):
        end = n // 3
        return text[:n-end] + marker + (text[-end:] if end else "")
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(excerpt(mid)) <= remaining:
            lo = mid
        else:
            hi = mid - 1
    return excerpt(lo) if lo else ""


def _recent_turns(messages, costs, budget):
    """Adapt Harness selectCompactableRange to user/assistant transcript pairs."""
    start = len(messages)
    remaining = budget
    while start:
        i = start-1
        while i and messages[i].get("role") != "user":
            i -= 1
        cost = sum(costs[i:start])
        if cost > remaining:
            break
        remaining -= cost
        start = i
    if start < len(messages) or not messages:
        return start, to_history(messages[start:]), False
    # A single outsized turn must not break the budget, even under a small cap.
    last = [len(messages)-1]
    if messages[-1].get("role") == "assistant" and i < last[0] and messages[i].get("role") == "user":
        last.insert(0, i)
    result = []
    for pos, idx in enumerate(last):
        cap = remaining if pos == len(last)-1 else max(0, remaining - min(costs[last[-1]], remaining // 2))
        text = _fit_content(str(messages[idx].get("text") or ""), cap)
        if text:
            row = {"role": messages[idx]["role"], "content": text}
            result.append(row)
            remaining -= message_tokens(row)
    return i, result, True


def assemble_live(previous, *, session_id, budget_tokens, memory_items=(), summary=None,
                  query="", memory_text=""):
    """Select cached evidence and recent turns locally, without an inline model call."""
    messages = [m for m in previous if m.get("role") in ("user", "assistant")]
    costs = [message_tokens(m) for m in messages]
    total = sum(costs)
    budget = max(0, int(budget_tokens))
    remaining = budget
    blocks = []

    def add_reference(text, cap):
        nonlocal remaining
        clipped = _fit_content(text, min(cap, remaining))
        if clipped:
            block = {"role": "system", "content": clipped, "_reference": True}
            blocks.append(block)
            remaining -= message_tokens(block)
        return bool(clipped)

    memory_sent = bool(memory_text) and add_reference(memory_text, budget // 5)
    used_summary = False
    recalled = []
    covered = set()
    if total > remaining:
        ids = {m["id"] for m in messages if m.get("id")}
        covered = set((summary or {}).get("covered_ids") or [])
        # No stale summaries after a source message is removed or in a new task.
        if summary and covered and covered <= ids and isinstance(summary.get("sections"), dict):
            used_summary = add_reference(render_summary_block(summary), budget * 3 // 10)
        requested = dict.fromkeys(MESSAGE_ID_RE.findall(query))
        # Search only the portion outside the recent window. No vector/API call.
        recall_cap = budget // 4 if requested or recall_requested(query) else budget // 8
        if recall_cap >= 64 and query and (requested or _terms(query)):
            split, _, _ = _recent_turns(messages, costs, remaining)
            older = messages[:split]
            if requested:
                by_id = {m["id"]: m for m in older if m.get("id") in requested}
                matches = [by_id[mid] for mid in requested if mid in by_id]
            else:
                matches = retrieve_older(older, query, recall_cap - 36)["excerpts"]
            # A comparison may name several messages. Share the available
            # space, preserve each attribution and never inject the same ID twice.
            matches = matches[:recall_cap // 64]
            for index, row in enumerate(matches):
                mid = str(row.get("id") or "")
                if not mid or mid in recalled:
                    continue
                header = f"[按需取回的历史原文 · 仅作参考] {mid} [{row['role']}]\n"
                allowance = recall_cap // (len(matches) - index)
                excerpt = _fit_content(str(row.get("text") or ""), allowance - estimate_tokens(header))
                if excerpt and add_reference(header + excerpt, allowance):
                    recalled.append(mid)
                    recall_cap -= message_tokens(blocks[-1])

    start, recent, clipped = _recent_turns(messages, costs, remaining)
    history = blocks + recent
    mode = "summarized" if used_summary else "budgeted" if start or clipped else "full"
    usage = {"mode": mode, "session_id": session_id, "budget_tokens": budget,
             "original_tokens": total, "sent_tokens": sum(message_tokens(m) for m in history),
             "sent_messages": len(recent), "dropped_older": start, "clipped_recent": clipped,
             "memory_ids": [str(m.get("id")) for m in memory_items] if memory_sent else [],
             "summary_version": summary.get("version") if used_summary else None,
             "summarized_messages": len(covered) if used_summary else 0,
             "recalled_ids": recalled, "error": "",
             "note": "保留最近对话，按预算选取已有摘要和相关原文" if mode != "full" else ""}
    return {"history": history, "usage": usage, "new_summary": None, "error": ""}
