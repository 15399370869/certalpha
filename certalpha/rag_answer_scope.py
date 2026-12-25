"""Deterministic boundaries for bibliographic, extractive and empirical questions."""
import re


def retrieval_query(question):
    if question.startswith("查研报 "):
        return question[4:].strip()
    quoted = re.findall(r'“([^”\n]{32,400})”', question)
    return quoted[0] if len(quoted) == 1 else question


def bounded_answer(question, entries):
    if not entries:
        return None
    refs = "、".join("[" + e["evidence_id"] + "]" for e in entries)
    if all(e.get("retrieval_confidence") == "exact_fields" for e in entries):
        lines = [f"[{e['evidence_id']}] {e['doc']}\n{e['excerpt']}" for e in entries]
        if "等价公式" in question:
            return "以下原式在有效输入和非零分母下结构匹配，缺失值与实际算子口径仍需核验。\n\n" + "\n\n".join(lines)
        return "以下原文段落同时提及所查字段，实验条件和数值仍需核验。\n\n" + "\n\n".join(lines)
    if all(e.get("retrieval_confidence") in ("sample_title_only","sample_quote") for e in entries):
        parts = []
        for e in entries:
            size = e.get("sample_size") or {}
            unit = {"factors":"个因子","stocks":"只股票","firms":"家公司"}.get(size.get("unit"))
            if e["retrieval_confidence"] == "sample_quote" and unit:
                parts.append(f"[{e['evidence_id']}] 作者报告的样本包含 {size['value']} {unit}。原文：“{e['excerpt']}”")
            else:
                parts.append(f"[{e['evidence_id']}] {e['excerpt'].removeprefix('# 原始文献: ')}。已找到相关论文，但不能确认样本数量。")
        return "\n".join(parts)
    if all(e.get("retrieval_confidence") in ("exact_title","topic_title") for e in entries):
        details = "；".join(f"[{e['evidence_id']}] {e.get('excerpt','').removeprefix('# 原始文献: ')}（本库可得时间 {e.get('available_at','UNKNOWN')}）"
                           for e in entries)
        return f"已定位文献：{details}。本轮只有书目信息，尚无正文支持关于收益、成本、因果或显著性的结论。"
    # "In this market after costs" is a request for empirical generalization.
    # An exploratory receipt does not establish it, even with a valid citation.
    market = re.search(r"A\s*股|中国股票|沪深|中证|A[- ]shares?", question, re.I)
    effect = re.search(r"扣费|扣除.*成本|成本后|有效|显著|净收益|net return|after costs", question, re.I)
    asks_effect = re.search(r"能否|是否|能确认|能证明|有效吗|成立吗|推广|可以确认|能.*有效|does|confirm|generaliz", question, re.I)
    if market and effect and asks_effect and not any(e.get("permissions",{}).get("empirical_generalization") for e in entries):
        return f"已找到相关材料 {refs}。这些引文没有确证所问市场及成本口径下的效果，不能据此确认。"
    literal = next((e for e in entries if e.get("retrieval_confidence") == "exact_text"), None)
    if literal and re.search(r"原文|原句|原话|样本|引文|verbatim",question,re.I):
        return f"原文 [{literal['evidence_id']}]：“{literal['excerpt']}”。本轮定位到这段文字，其他样本条件仍需核对。"
    return None


def unsupported_empirical(reply, entries):
    from .rag_numeric_review import review_empirical
    return [i['sentence'] for i in review_empirical(reply, entries)[1]]
