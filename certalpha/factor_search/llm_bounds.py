# -*- coding: utf-8 -*-
"""LLM 增强边界 (裁定顺序第8项)。

裁定原文: LLM 只生成带证据假设、解释机制、生成候选 DSL、总结失败模式、
生成测试草案 —— 不判定因子有效、不宣称论文结论已迁移、不读 outer/holdout
调搜索、不执行任意 Python、不绕闸门。

本模块把这五种允许贡献与四条硬禁令变成可执行代码 (fail-closed):
- kind 白名单 = 五种, 越界拒收;
- 载荷禁带有效性判定字段 (verdict/valid/passed/effective/outer/holdout...),
  规范化后也再查一遍 (防嵌套绕过);
- hypothesis/mechanism 必须带 evidence_anchor (带证据假设; 无锚拒收, 不降级);
- candidate_dsl 必须过 static_check 闸门 (同搜索侧白名单, 不执行任意 Python);
- 上下文只放行 mine/select 视图, outer/holdout 视图直接抛错。
LLM 文本内容本身不做语义审查 — 审查的是结构化字段与准入路径。
"""
import json
import re

from .static_checks import static_check

KINDS = ("hypothesis", "mechanism", "candidate_dsl", "failure_summary", "test_draft")

# 结构化判定字段禁令 (顶层与一层嵌套子字典全查; 文本字段内容不查)
_FORBIDDEN_KEY_RE = re.compile(
    r"(verdict|valid|effective|passed|approve|reject|outer|holdout|hold_out)",
    re.I)

ALLOWED_VIEWS = ("mine", "select")


class LLMBoundaryError(Exception):
    """LLM 载荷越界 — 调用方须拒收, 不得静默降级放行。"""


def _reject(reason: str) -> None:
    raise LLMBoundaryError(f"LLM 边界违规: {reason}")


def _scan_keys(payload: dict, where: str = "top") -> None:
    for k, v in payload.items():
        if _FORBIDDEN_KEY_RE.search(str(k)):
            _reject(f"载荷含判定/越界字段 {k!r} ({where}) — LLM 不判定因子有效、"
                    "不接触 outer/holdout")
        if isinstance(v, dict) and where == "top":     # 一层嵌套 (如 metrics/judgment)
            _scan_keys(v, where="nested")


def validate(payload: dict) -> dict:
    """校验并规范化一条 LLM 贡献; 违规抛 LLMBoundaryError。"""
    if not isinstance(payload, dict):
        _reject(f"载荷非 dict: {type(payload).__name__}")
    kind = payload.get("kind")
    if kind not in KINDS:
        _reject(f"kind={kind!r} 不在五种允许贡献 {KINDS}")
    _scan_keys(payload)
    view = payload.get("view", "mine")
    if view not in ALLOWED_VIEWS:
        _reject(f"view={view!r} 不可放行 (只准 {ALLOWED_VIEWS}; outer/holdout "
                "禁止进入 LLM 搜索上下文)")
    text = payload.get("content") or payload.get("text") or ""
    if not isinstance(text, str) or not text.strip():
        _reject(f"kind={kind} 缺 content 文本")
    out = {"kind": kind, "content": text.strip(), "view": view}
    if kind in ("hypothesis", "mechanism"):
        anchor = payload.get("evidence_anchor")
        if not isinstance(anchor, str) or not anchor.strip():
            _reject(f"{kind} 必须带 evidence_anchor (带证据假设; 无锚不得进入)")
        out["evidence_anchor"] = anchor.strip()
    if kind == "candidate_dsl":
        expr = payload.get("expression")
        if not isinstance(expr, str) or not expr.strip():
            _reject("candidate_dsl 缺 expression")
        sc = static_check(expr)
        if not sc.get("ok"):
            _reject(f"candidate_dsl 未过 static_check 闸门: {sc.get('reason')}")
        out["expression"] = expr
        out["canonical_hash"] = sc.get("canonical_hash")
    if kind == "failure_summary" and payload.get("steps"):
        out["steps"] = payload["steps"]
    return out


def build_context(view: str = "mine") -> dict:
    """构造给 LLM 的搜索上下文 — 白名单视图; 其余视图 fail-closed。

    只含搜索侧信息 (臂表/窗口/字段/闸门引用), 不含任何 outer/holdout 结果、
    样本外指标或可反推它们的字段。
    """
    if view not in ALLOWED_VIEWS:
        _reject(f"build_context(view={view!r}) 拒绝 — LLM 不读 outer/holdout 调搜索")
    from . import dsl
    return {
        "view": view,
        "arms": [{"index": i, "name": a["name"], "space": {
            k: list(v) for k, v in a["space"].items()}}
            for i, a in enumerate(dsl.ARMS)],
        "windows": list(dsl.W),
        "fields": ["close", "open", "high", "low", "volume", "amount"],
        "constraints": {
            "static_check": "depth/ops 上限, 越界即拒",
            "certify": "前视违规由 certify 判, LLM 无权改判",
            "allowed_kinds": list(KINDS),
        },
    }


def payload_to_proposal(payload: dict):
    """LLM candidate_dsl → 统一 evaluator 的 (arm_i, params, expr) 提案。

    arm_i 只作账本载体 (坐标系=模板0), 判定仍走同一 static→查重→certify→
    evaluate→gates_mine 路径 — LLM 不绕闸门。非 candidate_dsl 返回 None。
    """
    norm = validate(payload)
    if norm["kind"] != "candidate_dsl":
        return None
    params = {"direction": 1, "transform": "identity"}   # 表达式覆盖: 不二次包裹
    return 0, params, norm["expression"]


def to_json(norm: dict) -> str:
    """规范化载荷的稳定序列化 (测试/落盘用)。"""
    return json.dumps(norm, ensure_ascii=False, sort_keys=True, default=str)


__all__ = ["KINDS", "ALLOWED_VIEWS", "LLMBoundaryError", "validate",
           "build_context", "payload_to_proposal", "to_json"]
