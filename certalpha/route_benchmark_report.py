"""Descriptive reporting for the three-route development benchmark. No model or market data IO."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

ROUTES = {"llm": "llm", "random_dsl": "rnd", "template": "tpl"}
LABEL = {"llm": "LLM", "random_dsl": "随机 DSL", "template": "规则模板"}
OUTCOMES = {"generation_failed", "evaluation_failed", "needs_revision", "passed", "rejected"}


def encode(data):
    return (json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False) + "\n").encode("utf8")


def replace(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        tmp.write(data)
    try:
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def route_counts(route, rows, budget):
    # Legacy files use the same route-specific ordinals. A missing ordinal does
    # not prove a generation failure; an incomplete legacy run cannot be ranked.
    if not isinstance(rows, list) or len(rows) != budget:
        raise ValueError(f"{route} 尝试明细与预算不符，无法生成完整结论")
    expected = {f"{ROUTES[route]}_{i:02d}" for i in range(budget)}
    if {row.get("factor_id") for row in rows} != expected:
        raise ValueError(f"{route} 尝试编号重复、缺失或不匹配")
    statuses = Counter()
    expressions = []
    pre = []
    ics = []
    for row in rows:
        status = row["status"]
        if status not in OUTCOMES:
            raise ValueError(f"未知终态 {status}")
        statuses[status] += 1
        expr = row.get("expression")
        flag = row["pre_passed"]
        if status == "generation_failed":
            if expr is not None or flag is not None:
                raise ValueError("生成失败不能附带表达式或预筛结果")
            continue
        if not isinstance(expr, str) or not expr.strip():
            raise ValueError("已生成候选缺少表达式")
        expr = expr.strip()
        expressions.append(expr)
        if status == "evaluation_failed":
            if flag is not None:
                raise ValueError("评估异常没有可核查的预筛结果")
            continue
        if type(flag) is not bool:
            raise ValueError("缺少布尔预筛判定")
        if flag:
            pre.append(expr)
        ic = row.get("mean_rankic")
        if status == "passed" and ic is not None:
            if type(ic) not in (int, float) or not math.isfinite(ic):
                raise ValueError("无效的 RankIC")
            ics.append(ic)
    passed = statuses["passed"]
    return {
        "n_attempts": len(rows), "n_candidates": len(expressions),
        "generation_failed": statuses["generation_failed"], "evaluation_failed": statuses["evaluation_failed"],
        "unique_expressions": len(set(expressions)), "duplicate_attempts": len(expressions)-len(set(expressions)),
        "pre_screen_pass": len(pre), "pre_screen_unique_expressions": len(set(pre)),
        "pre_screen_rate": round(len(pre)/len(rows), 3), "needs_revision": statuses["needs_revision"],
        "rejected": statuses["rejected"], "passed": passed,
        "fullcheck_pass_or_revision": passed + statuses["needs_revision"], "survivors(passed)": passed,
        "survivor_rate": round(passed/len(rows), 3),
        "survivor_mean_ic": round(sum(ics)/len(ics), 4) if ics else None,
        "survivor_ic_list": [round(x, 4) for x in ics],
    }


def build_summary(raw, metadata):
    budget = metadata["budget_per_route"]
    if type(budget) is not int or budget <= 0:
        raise ValueError("预算必须是正整数")
    details = json.loads(raw)
    if set(details) != set(ROUTES):
        raise ValueError("必须提供且只提供三条路线的记录")
    stats = {k: route_counts(k, details[k], budget) for k in ROUTES}
    def compare(key):
        left, right = stats["template"][key], stats["llm"][key]
        delta = left - right
        return dict(metric=key, left="template", right="llm", left_value=left, right_value=right,
                    relation="gt" if delta > 0 else "lt" if delta < 0 else "eq", delta=delta)
    pre, unique = (compare(k) for k in ("pre_screen_pass", "pre_screen_unique_expressions"))
    ranks = "、".join(f"{LABEL[k]} {v['pre_screen_pass']}/{v['n_attempts']}" for k,v in stats.items())
    def describe(cmp, unit):
        a,b = cmp["left_value"], cmp["right_value"]
        if cmp["relation"] == "eq":
            return f"规则模板与 LLM 相同（各 {a} {unit}）"
        return f"规则模板比 LLM {'多' if a>b else '少'} {abs(a-b)} {unit}（{a} 对 {b}）"
    final = "、".join(f"{LABEL[k]} {v['passed']}" for k,v in stats.items())
    failure_notes = "；".join(
        f"{LABEL[k]} 生成失败 {v['generation_failed']} 次、评估失败 {v['evaluation_failed']} 次"
        for k,v in stats.items() if v["generation_failed"] or v["evaluation_failed"])
    failure_notes = f"失败尝试已计入分母（{failure_notes}）。" if failure_notes else ""
    conclusion = (f"本轮通过预筛的提案占全部尝试的比例为{ranks}。按通过预筛的提案数，"
                  f"{describe(pre, '条')}。按通过预筛的不同表达式数，{describe(unique, '个')}。"
                  f"最终状态为 passed 的候选数分别为{final}。{failure_notes}"
                  "本轮仅作开发期描述，未开启最终封存测试，不能据此判断 LLM 提高了因子质量。")
    return {**{k: metadata[k] for k in ("note","budget_per_route","llm_mode","profile","generated_at")},
            **({k:metadata[k] for k in ("llm_rag",) if k in metadata}),
            "report_schema": "route_benchmark/v2",
            "source": {"file":"benchmark_details.json","sha256_after_lf_normalization":sha256(raw.replace(b"\r\n", b"\n")).hexdigest()},
            "counting_rule": "通过率分母为全部尝试，含生成失败与重复。重复按同路线表达式文本去除首尾空白后计数，首次以后的出现均计重复，可与预筛及终态重叠。passed 仅为本开发协议的终态。",
            "stats": stats, "comparisons": [pre,unique], "conclusion": conclusion}


def rebuild(folder):
    summary_path = folder / "benchmark_summary.json"
    report = build_summary((folder/"benchmark_details.json").read_bytes(),
                           json.loads(summary_path.read_bytes()))
    replace(summary_path, encode(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="仅从已有逐候选记录重建摘要，保留原实验日期")
    parser.add_argument("folder", type=Path)
    print(rebuild(parser.parse_args().folder)["conclusion"])
