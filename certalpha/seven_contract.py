"""七段结构化假设合同(方案 §3.2「七段假设改为结构化合同」——可信审计闭环升级 2026-10-15)。

模型按合同输出结构化对象, 页面据此生成自然语言; 校验是纯规则、零 LLM:
- validate():  七字段完整性 + 来源四要素 + 主张绑定(claim_id/source_url/locator/
  inference_type/support_status); 漏字段由调用方做**有限次**(≤1)格式修复,
  仍不完整 → status="draft"(草稿), 停止晋级;
- check_citations(): 引用必须来自本轮检索账本(§3.1 第 3 步), 未命中=疑似编造;
- theory_support(): 证据支持状态分「supported/contradicted/insufficient/background」
  (§4.1 来源身份 ≠ 内容支持); 摘要线索、自产/本地笔记一律不计原始支持。
"""
from __future__ import annotations

import re

SCHEMA = ("mechanism", "falsifiable_hypothesis", "observable_variable",
          "expression", "failure_scenarios", "validation_scope", "sources")
REQUIRED_TEXT = ("mechanism", "falsifiable_hypothesis", "observable_variable",
                 "expression", "failure_scenarios", "validation_scope")
# 与 research_chat.CHAT_SYSTEM 契约第 7 节枚举同源
EVIDENCE_LEVELS = ("论文原文PDF已下载并校验（须核对页码与语境）",
                   "网页原文摘录（须人工核验）",
                   "论文摘要检索线索（未完成原文核验）",
                   "无直接证据")
CLAIM_INFERENCE = ("direct", "indirect")
CLAIM_SUPPORT = ("supported", "contradicted", "background", "insufficient")
CLAIM_KEYS = ("claim_id", "source_url", "locator", "inference_type", "support_status")
_URL_RE = re.compile(r"^https?://\S+$")
# 本地自产文本(kb/知识库/笔记 .md 等) → 不算原始文献来源(§4.1 自生成笔记单列)
_LOCAL_RE = re.compile(r"(^file:|^notes?://|^kb://|知识库|knowledge base|\.md$)",
                       re.IGNORECASE)


def validate(contract, *, require_knowledge_model: bool = False,
             page_stores: dict | None = None,
             human_reviews: dict | None = None) -> dict:
    """七字段 + 来源 + 主张绑定完整性。返回 {ok, missing, errors, status}。"""
    missing: list[str] = []
    errors: list[str] = []
    if not isinstance(contract, dict):
        return {"ok": False, "missing": list(SCHEMA),
                "errors": ["contract_not_object"], "status": "draft"}
    for f in REQUIRED_TEXT:
        v = contract.get(f)
        if not isinstance(v, str) or not v.strip():
            missing.append(f)
    srcs = contract.get("sources")
    if not isinstance(srcs, list) or not srcs:
        missing.append("sources")
    else:
        for i, s in enumerate(srcs):
            if not isinstance(s, dict):
                errors.append(f"sources[{i}]_not_object")
                continue
            if not str(s.get("title", "")).strip():
                errors.append(f"sources[{i}].title_missing")
            url = str(s.get("url", "")).strip()
            if not _URL_RE.match(url):
                errors.append(f"sources[{i}].url_invalid")
            excerpt = str(s.get("excerpt", "")).strip()
            if not excerpt:
                errors.append(f"sources[{i}].excerpt_missing")
            elif len(excerpt) > 60:
                errors.append(f"sources[{i}].excerpt_over_60")
            if str(s.get("evidence_level", "")).strip() not in EVIDENCE_LEVELS:
                errors.append(f"sources[{i}].evidence_level_invalid")
    claims = contract.get("claims")
    if claims is not None:
        if not isinstance(claims, list):
            errors.append("claims_not_list")
        else:
            for i, c in enumerate(claims):
                if not isinstance(c, dict):
                    errors.append(f"claims[{i}]_not_object")
                    continue
                for k in CLAIM_KEYS:
                    if not str(c.get(k, "")).strip():
                        errors.append(f"claims[{i}].{k}_missing")
                if str(c.get("inference_type", "")).strip() not in CLAIM_INFERENCE:
                    errors.append(f"claims[{i}].inference_type_invalid")
                if str(c.get("support_status", "")).strip() not in CLAIM_SUPPORT:
                    errors.append(f"claims[{i}].support_status_invalid")
    knowledge_report = None
    if isinstance(contract.get('expression'), str) and contract['expression'].strip():
        from .formula_validation import validate_formula
        try:
            validate_formula(contract['expression'], required_fields=contract.get('observable_fields'))
        except ValueError as exc:
            errors.append('expression: ' + str(exc))
    knowledge = contract.get("knowledge_model") if isinstance(contract, dict) else None
    if require_knowledge_model and not isinstance(knowledge, dict):
        missing.append("knowledge_model")
    elif isinstance(knowledge, dict):
        from .knowledge_model import validate_knowledge_model
        knowledge_report = validate_knowledge_model(
            knowledge, expression=str(contract.get("expression") or ""),
            page_stores=page_stores or {}, human_reviews=human_reviews or {})
        errors.extend(f"knowledge_model.{err}"
                      for err in knowledge_report.get("errors", []))
    ok = not missing and not errors
    return {"ok": ok, "missing": missing, "errors": errors,
            "status": "complete" if ok else "draft",
            "knowledge_report": knowledge_report}


def check_citations(contract, ledger) -> dict:
    """URL 逐条比对本轮检索账本; 账本外 = 疑似编造引用(验收用例 2)。"""
    urls: set[str] = set()
    for s in (ledger or []):
        u = str((s or {}).get("url", "")).strip()
        if u:
            urls.add(u)
    fabricated: list[str] = []
    if isinstance(contract, dict):
        for s in (contract.get("sources") or []):
            if isinstance(s, dict):
                u = str(s.get("url", "")).strip()
                if u and u not in urls:
                    fabricated.append(u)
        for c in (contract.get("claims") or []):
            if isinstance(c, dict):
                u = str(c.get("source_url", "")).strip()
                if u and u not in urls:
                    fabricated.append(u)
    # 去重保序
    seen, uniq = set(), []
    for u in fabricated:
        if u not in seen:
            seen.add(u)
            uniq.append(u)
    return {"ok": not uniq, "fabricated": uniq}


def theory_support(contract, ledger=None) -> dict:
    """主张支持状态(§4.1)。

    已下载并校验的论文 PDF 与网页原文摘录可计原始支持；但“本地有 PDF”只证明
    证据可追溯，不自动证明主张成立，页码、语境与迁移推断仍需人工/合同逐项核对。
    """
    cites = check_citations(contract, ledger)
    ledger_by_url = {str((x or {}).get("url", "")).strip(): (x or {})
                     for x in (ledger or []) if isinstance(x, dict)}
    reasons: list[str] = []
    n_original = 0
    n_clue = 0
    unverified_pdf_claims = 0
    srcs = contract.get("sources") if isinstance(contract, dict) else None
    for s in (srcs or []):
        if not isinstance(s, dict):
            continue
        url = str(s.get("url", ""))
        title = str(s.get("title", ""))
        lvl = str(s.get("evidence_level", ""))
        if _LOCAL_RE.search(url) or _LOCAL_RE.search(title):
            reasons.append(f"自产/本地来源不计原始证据: {url or title}"[:90])
            continue
        if url and url in cites["fabricated"]:
            continue  # 编造嫌疑来源不计
        if lvl.startswith("论文原文PDF已下载并校验"):
            rec = ledger_by_url.get(url, {})
            if (rec.get("pdf_verified") and rec.get("pdf_sha256")
                    and int(rec.get("pdf_text_chars") or 0) > 0
                    and str(s.get("excerpt", "")).strip()):
                n_original += 1
            else:
                unverified_pdf_claims += 1
                reasons.append(f"论文 PDF 校验声明与工具账本不符: {title[:40]}")
        elif (lvl.startswith("网页原文摘录")
              and str(s.get("excerpt", "")).strip()):
            n_original += 1
        elif lvl.startswith("论文摘要检索线索"):
            n_clue += 1
            reasons.append(f"摘要级线索不构成支持: {title[:40]}")
        else:
            reasons.append(f"无直接证据: {title[:40]}")

    n_contradicted = 0
    for c in (contract.get("claims") or []) if isinstance(contract, dict) else []:
        if isinstance(c, dict) and str(c.get("support_status", "")) == "contradicted":
            n_contradicted += 1

    if n_contradicted:
        status = "contradicted"
        reasons.insert(0, f"{n_contradicted} 条主张存在反证")
    elif not cites["ok"]:
        status = "insufficient"
        reasons.insert(0, f"{len(cites['fabricated'])} 条引用未见于本轮检索记录(疑似编造)")
    elif unverified_pdf_claims:
        status = "insufficient"
        reasons.insert(0, f"{unverified_pdf_claims} 条 PDF 已校验声明未通过工具账本回读")
    elif n_original:
        status = "supported"
    else:
        status = "insufficient"
        reasons.append("无原始证据级来源(仅线索/自产笔记/无直接证据)")
    return {"status": status, "reasons": reasons, "n_original": n_original,
            "n_clue": n_clue, "citations_ok": cites["ok"]}


def repair_hint(missing, errors) -> str:
    """有限格式修复的回喂文案(调用方负责限次 ≤1)。"""
    parts = []
    if missing:
        parts.append("缺少字段: " + ", ".join(missing))
    if errors:
        parts.append("不合法: " + ", ".join(list(errors)[:6]))
    return ("(契约格式修复·仅重试 1 次: " + "; ".join(parts) +
            "。请重新给出 reply, 补全 contract 结构, 其余内容保持不变。)")
