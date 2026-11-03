# -*- coding: utf-8 -*-
"""hypothesis_evidence_gate — 文献驱动假设的证据闸门 (复审文档 §八 H1-H12)。

设计契约 (对应审计原文):
  * **纯确定性代码, 不调用 LLM** (§四.4: 字段与时间因果验证器不应由 LLM 判断);
    LLM 只出现在 paper_miner 的提取/反方审稿步骤, 本模块只复核其产物。
  * 输出两个状态 + 一个资格:
      evidence_status ∈ {VERIFIED_THEORY_CANDIDATE, EXPLORATORY_IDEA_ONLY,
                          NO_HYPOTHESIS}
      pool_status     ∈ {PASS, FAIL, NOT_RUN}     (H11 canonical 查重 / H12 相关性)
      mine_eligible   = evidence_status==VERIFIED 且 pool_status==PASS
    H11/H12 需要候选池上下文 (pool_ctx); 池不在场时如实标 NOT_RUN —
    **NOT_RUN ≠ PASS**, 不得凭此进正式 mine。
  * 理论分级 T0-T5 (§三): T4/T5 只能由外部流水线结果 (pipeline_ctx) 解锁,
    本闸门绝不自我宣称迁移/交易验证已通过。
  * fail-closed: 文本不在场 / quote 复核失败 / 静态检查失败 → 一律不通过。
  * 引文核验与公式语义支持独立：三层记录及确定性一致性检查完成后，
    仍须与当前公式、映射、时点和证据绑定的既有人工复核；缺失只入探索。

H1  paper_id/URL/原始文档 SHA 在场
H2  quote 是原文连续子串 (evidence_units.verify_quote + text_sha256 锚)
H3  引文带页码或字符定位
H4  ≥1 条 direct 或 ≥2 条独立 (不同 paper_id) indirect 证据
H5  expression 每个字段都有 field_mapping 映射 + 静态白名单 (static_check)
H6  字段 t 时点可得 (无负滞后/前视 — static_check + availability 文本禁词)
H7  明确 expected_sign / direction
H8  ≥2 个 falsification 条件
H9  market/frequency/transfer 风险说明在场
H10 非综述推断/二手转述/网页摘要支撑 (S5 禁入, direct 须 S1-S3)
H11 与已有候选不构成 canonical duplicate   (需 pool_ctx)
H12 相关性/重叠未超预设上限 (需 pool_ctx 由调用方预计算数值, 本闸门核验阈值)

CLI: python -m certalpha.hypothesis_evidence_gate --card c.json --evidence e.json \
         [--text-store texts.json] [--pool pool.json] [--pipeline pipe.json]
     exit 0=VERIFIED, 2=EXPLORATORY, 3=NO_HYPOTHESIS, 1=错误
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

from certalpha.evidence_units import (EvidenceUnit, SOURCE_TIERS, from_dict,
                                      sha256_text, verify_citation,
                                      verify_quote)
from certalpha.factor_search.static_checks import static_check

CHECK_IDS = [f"H{i}" for i in range(1, 13)]
_VALID_SIGN = {"positive", "negative", "1", -1, 1, "+1", "-1"}
_AVAIL_DENY = re.compile(r"(未来|前视|t\+|t\s*\+|next\s*day|tomorrow|future|"
                         r"next\s*bar|盘后未公布)", re.I)


class GateError(RuntimeError):
    """闸门输入不合法 (非候选失败, 而是调用方契约错误) fail-closed。"""


# ---------------------------------------------------------------------------
# 输入归一化
# ---------------------------------------------------------------------------

def ef_to_card(ef) -> dict:
    """paper_miner.ExtractedFactor → 闸门 card (薄卡旧格式同样兼容)。"""
    card = {
        "decision": getattr(ef, "decision", "PROPOSE") or "PROPOSE",
        "hypothesis_id": getattr(ef, "hypothesis_id", "") or "",
        "expression": ef.expression,
        "economic_mechanism": {
            "mechanism_type": getattr(ef, "mechanism_type", ""),
            "mechanism_statement": getattr(ef, "mechanism_statement", "")
                                    or ef.economic_rationale,
            "causal_chain": getattr(ef, "causal_chain", []),
            "alternative_explanations": getattr(ef, "alternative_explanations", []),
        },
        "field_mapping": getattr(ef, "field_mapping", []) or [],
        "expected_sign": getattr(ef, "expected_sign", ""),
        "falsification": {"must_fail_if": getattr(ef, "must_fail_if", []) or [],
                          "primary_prediction": getattr(ef, "primary_prediction", "")},
        "risk_and_scope": {"market_transfer_risk": getattr(ef, "market_transfer_risk", ""),
                           "known_confounds": getattr(ef, "known_confounds", []) or []},
        "holding_horizon": getattr(ef, "holding_horizon", ""),
        "adversarial_review": getattr(ef, "adversarial_review", ""),
        "market": getattr(ef, "market", ""),
        "frequency": getattr(ef, "frequency", ""),
        "formula_alignment": getattr(ef, "formula_alignment", {}) or {},
        # §七 标签分区 (供 label_integrity_check 复核)
        "labels": {"paper_fact": getattr(ef, "paper_fact", ""),
                   "model_inference": getattr(ef, "model_inference", ""),
                   "transfer_risk": getattr(ef, "transfer_risk", "")},
    }
    return card


def _get_expr(card: dict) -> str:
    return (card.get("expression")
            or (card.get("factor_spec") or {}).get("expression", "") or "").strip()


def _get_sign(card: dict):
    sign = card.get("expected_sign", "")
    if not sign:
        sign = (card.get("factor_spec") or {}).get("expected_sign", "")
    if not sign:
        sign = card.get("direction", "")
    if not sign:
        sign = (card.get("factor_spec") or {}).get("direction", "")
    return sign


def _get_falsify(card: dict) -> list:
    fz = card.get("falsification") or {}
    if isinstance(fz, list):
        items = fz
    else:
        items = list(fz.get("must_fail_if") or []) + list(fz.get("negative_controls") or [])
    return [x for x in items if str(x).strip()]


def _expr_fields(expr: str) -> set:
    """表达式中出现的字段名 (Name, 排除算子调用)。"""
    try:
        tree = ast.parse(expr)
    except SyntaxError:
        return set()
    fields = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            fields.add(n.id)
        elif isinstance(n, ast.Attribute):
            fields.add(n.attr)
    # 去掉算子函数名 (Call.func 的 Name 也进了 walk) — 以"是否被调用"区分
    called = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name):
                called.add(f.id)
            elif isinstance(f, ast.Attribute):
                called.add(f.attr)
    return fields - called


# ---------------------------------------------------------------------------
# §七 [论文事实]/[模型推断] 标签边界的确定性复核 (零 LLM, 不新增 H id)
#   规则: `labels.paper_fact` 中的可核数字必须能在原文 (texts[paper_id]) 中找到;
#   找不到 = 把模型自己的数字塞进"论文事实" (推断伪装成论文结论, §七红线) → 降级。
#   `model_inference` / `transfer_risk` 不受此约束 (模型可自算的数)。
#   无文本 → no_text 不判 (H2 已 fail-closed 兜住); 无可核数字 → no_number 不判。
#   已知边界: 同一数字的口径改写 (0.0189 vs 1.89%、五日 vs 5) 无法自动对应,
#   会误杀成 EXPLORATORY —— 失败方向安全 (宁可降级), 人工改 paper_fact 原文数字即可。
# ---------------------------------------------------------------------------
_NUM_TOKEN = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)"
                        r"(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _checkable_numbers(text: str) -> list[str]:
    """paper_fact 里**应当可在原文复核**的数字。

    带小数点 (IC/比率/百分比) 或 ≥3 位整数 (样本量/年份) 才核;
    5/20 这类窗口参数级小整数在散文里语义含混, 不核。
    """
    out = []
    for m in _NUM_TOKEN.finditer(text or ""):
        raw = m.group().replace(",", "")
        bare = raw.lstrip("+-")
        if "." in bare:                    # 比率 / IC / 百分比
            out.append(raw)
        elif bare.isdigit() and len(bare) >= 3:   # ≥3 位整数: 样本量 / 年份
            out.append(raw)
    return out


def _forms(tok: str) -> list[str]:
    """同一数字的合理书写形态 (千分位/符号/前导 0 已归一)。"""
    forms = [tok, tok.lstrip("+-")]
    if tok.startswith("+") or tok.startswith("-"):
        forms.append(tok[1:])
    bare = tok.lstrip("+-")
    if bare.startswith("0.") and "." in bare:          # 0.0189 ↔ .0189
        forms.append(tok.replace("0.", ".", 1))
    return [f for f in dict.fromkeys(forms) if f]


def label_integrity_check(card: dict, texts: dict | None) -> dict:
    """复核 `[论文事实]` 分区; 返回 {ok, status, checked, violations}。

    status ∈ {pass, violations, no_number, no_text, not_run};
    ok=False 仅在 violations 时出现 (调用方据此降级 EXPLORATORY)。
    """
    labels = card.get("labels") or {}
    fact = str(labels.get("paper_fact", "") or card.get("paper_fact", "") or "")
    nums = _checkable_numbers(fact)
    if not nums:
        return {"ok": True, "status": "no_number", "checked": [],
                "violations": []}
    corpus = [str(t).replace(",", "") for t in (texts or {}).values() if t]
    if not corpus:
        # 原文不在场: 不加罪 (H2 的 fail-closed 已经把候选挡在 EXPLORATORY)
        return {"ok": True, "status": "no_text", "checked": nums,
                "violations": []}
    missing = [t for t in nums
               if not any(f in c for c in corpus for f in _forms(t))]
    return {"ok": not missing, "status": "violations" if missing else "pass",
            "checked": nums, "violations": missing}


# ---------------------------------------------------------------------------
# 主评估
# ---------------------------------------------------------------------------

def evaluate_hypothesis(card: dict, evidence: list, texts: dict | None = None,
                        pool_ctx: dict | None = None,
                        pipeline_ctx: dict | None = None,
                        semantic_context: dict | None = None) -> dict:
    """执行 H1-H12, 返回报告 dict (含 checks/evidence_status/pool_status/
    mine_eligible/theory_tier/citation_status)。"""
    if not isinstance(card, dict):
        raise GateError("card 必须是 dict")
    decision = (card.get("decision") or "PROPOSE").strip()
    units: list[EvidenceUnit] = []
    for e in evidence or []:
        units.append(e if isinstance(e, EvidenceUnit) else from_dict(e))
    texts = texts or {}

    checks: list[dict] = []

    def put(cid: str, ok_, reason: str = ""):
        checks.append({"id": cid, "ok": bool(ok_), "reason": reason})

    # ---- NO_HYPOTHESIS: 合法输出, 不是失败候选 ----
    if decision == "NO_HYPOTHESIS":
        for cid in CHECK_IDS:
            put(cid, True, "NO_HYPOTHESIS (不参与评估)")
        return {
            "decision": "NO_HYPOTHESIS",
            "reason": card.get("reason", ""),
            "evidence_status": "NO_HYPOTHESIS",
            "pool_status": "NOT_RUN",
            "mine_eligible": False,
            "theory_tier": None,
            "citation_status": "n/a",
            "citation_check": {"ok": True, "status": "n/a",
                               "n_units": 0, "violations": []},
            "label_check": {"ok": True, "status": "not_run",
                            "checked": [], "violations": []},
            "checks": checks,
            "failed": [],
            "formula_alignment_check": {"structural_status":"NOT_RUN",
                "semantic_support_status":"NOT_APPLICABLE","semantic_support_verified":False},
        }

    expr = _get_expr(card)

    # H1 溯源三件套
    h1_bad = [u.evidence_id or f"#{i}" for i, u in enumerate(units)
              if not (u.paper_id and u.url and (u.paper_sha256 or u.text_sha256))]
    put("H1", units and not h1_bad,
        "" if (units and not h1_bad) else f"缺 paper_id/url/SHA: {h1_bad or '无证据'}")

    # H2 quote 连续子串 (逐条复核, 文本不在场 fail-closed)
    h2_bad = []
    for i, u in enumerate(units):
        text = texts.get(u.paper_id, "")
        ok, why = verify_quote(u, text)
        if not ok:
            h2_bad.append(f"{u.evidence_id or i}: {why}")
    put("H2", units and not h2_bad,
        "" if (units and not h2_bad) else "; ".join(h2_bad)[:300] or "无证据")

    # H3 定位
    h3_bad = [u.evidence_id or f"#{i}" for i, u in enumerate(units)
              if not u.locator_present()]
    put("H3", units and not h3_bad,
        "" if (units and not h3_bad) else f"缺页码/字符定位: {h3_bad}")

    # H4 证据强度结构
    usable = [u for u in units if u.evidence_strength in ("direct", "indirect")]
    direct_ok = any(u.evidence_strength == "direct" for u in usable)
    indirect_pids = {u.paper_id for u in usable if u.evidence_strength == "indirect"}
    h4_ok = direct_ok or len(indirect_pids) >= 2
    put("H4", h4_ok,
        "" if h4_ok else f"direct={sum(1 for u in usable if u.evidence_strength=='direct')} "
                          f"独立 indirect papers={len(indirect_pids)} (需 ≥1 direct 或 ≥2 独立)")

    # H5 字段映射 + 静态白名单
    sc = static_check(expr) if expr else {"ok": False, "reason": "表达式为空"}
    mappings = card.get("field_mapping") or []
    mapped = {str(m.get("project_field", "")).strip() for m in mappings if isinstance(m, dict)}
    mapped.discard("")
    fields = _expr_fields(expr) if expr else set()
    unmapped = sorted(fields - mapped)
    mapping_incomplete = [m for m in mappings if isinstance(m, dict)
                          and not all(str(m.get(k, "")).strip()
                                      for k in ("project_field", "transformation",
                                                "availability"))]
    h5_ok = bool(sc.get("ok")) and bool(expr) and not unmapped and not mapping_incomplete
    put("H5", h5_ok,
        "" if h5_ok else f"static={sc.get('reason') or 'ok'}; 未映射字段={unmapped}; "
                          f"映射不完整={len(mapping_incomplete)}; 需每字段一条 field_mapping")

    # H6 时间可得性 (static_check 管 AST 层负滞后/前视; 文本层管 availability 声明)
    avail_bad = [str(m.get("project_field")) for m in mappings if isinstance(m, dict)
                 and _AVAIL_DENY.search(str(m.get("availability", "")))]
    h6_ok = bool(sc.get("ok")) and not avail_bad
    put("H6", h6_ok,
        "" if h6_ok else f"static={sc.get('reason') or 'ok'}; availability 禁词字段={avail_bad}")

    # H7 方向
    sign = _get_sign(card)
    h7_ok = str(sign).strip() in _VALID_SIGN or (
        isinstance(sign, int) and sign in (1, -1))
    put("H7", h7_ok, "" if h7_ok else f"expected_sign/direction 缺失或非法: {sign!r}")

    # H8 可证伪条件 ≥2
    falsify = _get_falsify(card)
    put("H8", len(falsify) >= 2,
        "" if len(falsify) >= 2 else f"falsification 条件仅 {len(falsify)} 个 (需 ≥2)")

    # H9 迁移风险 + 证据市场/频率
    rns = card.get("risk_and_scope") or {}
    mkt_freq_bad = [u.evidence_id or "#" for i, u in enumerate(units)
                    if not (u.market and u.frequency)]
    h9_ok = bool(rns.get("market_transfer_risk")) and units and not mkt_freq_bad
    put("H9", h9_ok,
        "" if h9_ok else f"market_transfer_risk={'有' if rns.get('market_transfer_risk') else '缺'}; "
                          f"缺 market/frequency 的证据={mkt_freq_bad}")

    # H10 来源分级与声明类型
    h10_bad = []
    for u in units:
        if u.source_tier == "S5":
            h10_bad.append(f"{u.evidence_id}: S5 禁入")
        if u.evidence_strength == "direct" and (
                u.source_tier not in ("S1", "S2", "S3")
                or u.claim_type in ("review_secondhand", "web_summary")):
            h10_bad.append(f"{u.evidence_id}: direct 证据来源/声明不符 "
                           f"({u.source_tier}/{u.claim_type})")
    put("H10", units and not h10_bad,
        "" if (units and not h10_bad) else "; ".join(h10_bad)[:300] or "无证据")

    # ---- 池上下文 (H11/H12) ----
    pool_status = "NOT_RUN"
    if pool_ctx is not None:
        # H11 canonical 查重
        canon = sc.get("canonical_hash") if sc.get("ok") else None
        existing = set(pool_ctx.get("existing_canonical_hashes") or [])
        h11_ok = bool(canon) and canon not in existing
        put("H11", h11_ok,
            "" if h11_ok else (f"canonical 缺失 (static={sc.get('reason')})"
                               if not canon else f"canonical 重复: {canon}"))
        # H12 相关性阈值 (数值由调用方预计算, 闸门核验阈值与在场性)
        thr = pool_ctx.get("max_abs_corr")
        pairwise = pool_ctx.get("pairwise")
        if thr is None or pairwise is None:
            h12_ok = False
            h12_reason = "pool 声明了但缺 max_abs_corr/pairwise 预计算值 fail-closed"
        else:
            over = [p for p in pairwise
                    if abs(float(p.get("abs_corr", 0))) > float(thr)]
            h12_ok = not over
            h12_reason = "" if h12_ok else f"相关性超限: {over[:3]} > {thr}"
        put("H12", h12_ok, h12_reason)
        pool_status = "PASS" if (h11_ok and h12_ok) else "FAIL"
    else:
        put("H11", True, "not_run (候选池不在场)")
        put("H12", True, "not_run (候选池不在场)")

    # ---- 汇总 ----
    failed = [c["id"] for c in checks
              if not c["ok"] and c["id"] in [f"H{i}" for i in range(1, 11)]]
    pool_failed = [c["id"] for c in checks
                   if not c["ok"] and c["id"] in ("H11", "H12")]
    core_ok = not failed
    evidence_status = ("VERIFIED_THEORY_CANDIDATE" if core_ok
                       else "EXPLORATORY_IDEA_ONLY")

    # 反方审稿 (§四.3) — 结果由 paper_miner 写入 card, 此处只消费: downgrade → 降级
    review = (card.get("adversarial_review") or "").strip().lower()
    review_capped = review == "downgrade"
    if review_capped and evidence_status == "VERIFIED_THEORY_CANDIDATE":
        evidence_status = "EXPLORATORY_IDEA_ONLY"
        failed = failed + ["ADVERSARIAL_REVIEW"]

    # §七 标签边界确定性复核 (零 LLM; 与 ADVERSARIAL_REVIEW 同为非 H 降级令牌,
    # 不新增 H id —— 令文 H1-H12 面保持固定)。
    lab = label_integrity_check(card, texts)
    if not lab.get("ok") and evidence_status == "VERIFIED_THEORY_CANDIDATE":
        evidence_status = "EXPLORATORY_IDEA_ONLY"
        failed = failed + ["LABEL_INTEGRITY"]

    # 引文核验级别 —— 裁定第 2/3 项: 完整引用清单 (verify_citation 13 项);
    # 未通过 → 只能作探索性上下文 (显式降级, 不是"报错后偷偷进搜索")
    cite_reps = [verify_citation(u, texts.get(u.paper_id, "") or None)
                 for u in units]
    cite_all_ok = all(r["ok"] for r in cite_reps) if units else False
    citation_status = "machine_verified" if cite_all_ok else "needs_human_review"
    citation_check = {
        "ok": cite_all_ok,
        "status": citation_status,
        "n_units": len(units),
        "violations": sorted({f"{u.evidence_id or i}:{','.join(r['failed'])}"
                              for i, (u, r) in enumerate(zip(units, cite_reps))
                              if not r["ok"]}),
    }
    if units and not cite_all_ok and evidence_status == "VERIFIED_THEORY_CANDIDATE":
        evidence_status = "EXPLORATORY_IDEA_ONLY"
        failed = failed + ["CITATION_METADATA"]
    # 不以 S4/S5 材料作唯一证据 (裁定第 3 项末条; 非 H 令牌, 不新增 H id)
    if (units and not any(u.source_tier in ("S1", "S2", "S3") for u in units)
            and evidence_status == "VERIFIED_THEORY_CANDIDATE"):
        evidence_status = "EXPLORATORY_IDEA_ONLY"
        failed = failed + ["SOLE_S4_EVIDENCE"]

    # 引文真实不是公式受支持；复用既有金融偏离规则和签名人工复核记录。
    from .hypothesis_alignment import check_alignment
    alignment = check_alignment(card, units, semantic_context)
    if not alignment['semantic_support_verified']:
        evidence_status = 'EXPLORATORY_IDEA_ONLY'
        review_failure={'HUMAN_REJECTED':'SEMANTIC_REVIEW_REJECTED','NEEDS_REVISION':'SEMANTIC_REVIEW_NEEDS_REVISION'}.get(
            alignment['semantic_support_status'],'SEMANTIC_REVIEW_PENDING')
        failed = failed + (['FORMULA_ALIGNMENT'] if alignment['errors'] else []) + [review_failure]

    # 理论分级 T0-T5 (§三)
    mech = (card.get("economic_mechanism") or {}).get("mechanism_statement", "") \
        or card.get("economic_rationale", "")
    tier = _assign_tier(evidence_status, failed, units, mech,
                        pipeline_ctx or {}, review_capped)

    mine_eligible = (evidence_status == "VERIFIED_THEORY_CANDIDATE"
                     and pool_status == "PASS")

    return {
        "decision": decision,
        "hypothesis_id": card.get("hypothesis_id", ""),
        "evidence_status": evidence_status,
        "pool_status": pool_status,
        "mine_eligible": mine_eligible,
        "theory_tier": tier,
        "citation_status": citation_status,
        "citation_check": citation_check,
        "adversarial_review": review or "not_run",
        "label_check": lab,
        "formula_alignment_check": alignment,
        "hypothesis_card": card,
        "evidence_units": [vars(u) for u in units],
        "semantic_context": semantic_context or {},
        "failed": failed + pool_failed,
        "checks": checks,
    }


def _assign_tier(evidence_status: str, failed: list, units: list, mech: str,
                 pipe: dict, review_capped: bool) -> str:
    """T0 无理论 / T1 叙事 / T2 文献锚定 / T3 机制闭环 / T4 迁移验证 / T5 交易验证。

    T4/T5 只由 pipeline_ctx (select/outer/负对照/成本/容量的真实流水线结果) 解锁。
    """
    if evidence_status == "NO_HYPOTHESIS":
        return None  # type: ignore
    if review_capped:
        return "T2"                      # 反方审稿不通过 → 封顶 T2 (§四.3 自动降级)
    has_ev = bool(units)
    ev_verified = "H2" not in failed and "H1" not in failed
    if not has_ev and not mech:
        return "T0"
    if not has_ev or not ev_verified:
        return "T1"
    if failed:                            # 有证据但 H3-H10 有缺 → 文献锚定不完整
        return "T2"
    # H1-H10、三层一致性及绑定的人工语义复核均过，才可进入 T3 及以上。
    if pipe.get("outer_robust") and pipe.get("neg_control_pass") and \
            pipe.get("select_robust"):
        if pipe.get("cost_pass") and pipe.get("capacity_pass") and \
                pipe.get("incremental_pass"):
            return "T5"
        return "T4"
    return "T3"


# ---------------------------------------------------------------------------
# §九 搜索侧接线: 理论标签臂 + 两池预算隔离 + mine 准入 (确定性, 不调 LLM)
# ---------------------------------------------------------------------------
POOL_MINE = "VERIFIED_THEORY_CANDIDATE"
POOL_SANDBOX = "EXPLORATORY_IDEA_ONLY"
BUDGET_KEY_MINE = "mine"
BUDGET_KEY_SANDBOX = "sandbox"

MECHANISM_FAMILIES = ("underreaction", "overreaction", "liquidity",
                      "risk_compensation", "limits_to_arbitrage",
                      "information_diffusion", "behavioral", "microstructure")
_PRICE_FIELDS = {"open", "close", "high", "low", "vwap"}
_VOLUME_FIELDS = {"volume", "amount"}


def field_family(expr: str) -> str:
    """表达式字段族标签 (供搜索侧按字段族分配预算; 未映射 → other)。"""
    fields = _expr_fields(expr or "")
    has_p = bool(fields & _PRICE_FIELDS)
    has_v = bool(fields & _VOLUME_FIELDS)
    if has_p and has_v:
        return "price+volume"
    if has_p:
        return "price"
    if has_v:
        return "volume"
    return "other"


def mine_admits(row: dict) -> bool:
    """mine 准入 (§八 两池纪律): 只有证据 VERIFIED **且** 池检查 PASS
    (mine_eligible=True) 的候选可进正式 mine 预算; 其余一律沙盒。"""
    if not (row.get('mine_eligible') and row.get('evidence_status') == POOL_MINE):
        return False
    # Legacy labels or an LLM-provided verified flag are not review authority.
    from .hypothesis_alignment import check_alignment
    try:
        card=row['hypothesis_card']
        if _get_expr(card)!=row.get('expression'):return False
        units=[from_dict(u) for u in row['evidence_units']]
        return check_alignment(card,units,row.get('semantic_context'))['semantic_support_verified']
    except (KeyError,TypeError,ValueError):return False


def theory_seed_arms(rows, *, mine_budget: int = 20,
                     sandbox_budget: int = 50) -> dict:
    """hypothesis_registry 行 → 两池隔离的理论标签搜索臂 (§八/§九)。

    返回 {"arms": [...], "pools": {...}, "leak": [...], "dropped": [...]}:
      * mine 臂  需 mine_admits 为真, budget_key="mine"   (上限 mine_budget)
      * sandbox 臂 其余一切非 NO_HYPOTHESIS 候选, budget_key="sandbox"
      * 同一 hypothesis_id 若在同批里出现两种池归属 → 计入 leak 并保守归沙盒
      * NO_HYPOTHESIS / 无状态行丢弃 (记录在 dropped)
    本函数只做"标签与预算归属"的确定性分派, 不产生有效性结论 (§十)。
    """
    arms: list = []
    leak: list = []
    dropped: list = []
    seen: dict = {}
    pools = {
        BUDGET_KEY_MINE: {"budget": int(mine_budget), "n": 0,
                          "evidence_status": POOL_MINE},
        BUDGET_KEY_SANDBOX: {"budget": int(sandbox_budget), "n": 0,
                             "evidence_status": POOL_SANDBOX},
    }
    for r in rows or []:
        st = (r.get("evidence_status") or "").strip()
        hid = str(r.get("hypothesis_id") or "").strip()
        if st not in (POOL_MINE, POOL_SANDBOX):
            dropped.append({"hypothesis_id": hid, "evidence_status": st or "<空>",
                            "why": "NO_HYPOTHESIS/无状态, 不入任何池"})
            continue
        key = BUDGET_KEY_MINE if mine_admits(r) else BUDGET_KEY_SANDBOX
        if hid and hid in seen and seen[hid] != key:
            leak.append({"hypothesis_id": hid, "pools": sorted({seen[hid], key})})
            key = BUDGET_KEY_SANDBOX            # 冲突 → 保守归沙盒
        if hid:
            seen[hid] = key
        if pools[key]["n"] >= pools[key]["budget"]:
            dropped.append({"hypothesis_id": hid, "evidence_status": st,
                            "why": f"{key} 预算耗尽 ({pools[key]['budget']})"})
            continue
        expr = str(r.get("expression") or "")
        arm = {
            "arm_id": f"ARM-{'M' if key == BUDGET_KEY_MINE else 'S'}"
                      f"{pools[key]['n']:03d}",
            "hypothesis_id": hid,
            "budget_key": key,
            "evidence_status": st,
            "theory_tier": r.get("theory_tier") or "",
            "mechanism_type": r.get("mechanism_type") or "",
            "mechanism_family": (r.get("mechanism_type")
                                 if r.get("mechanism_type") in MECHANISM_FAMILIES
                                 else "unspecified"),
            "field_family": field_family(expr),
            "expression": expr,
            "expected_sign": r.get("expected_sign") or "",
            "citation_status": r.get("citation_status") or "",
        }
        pools[key]["n"] += 1
        arms.append(arm)
    return {"arms": arms, "pools": pools, "leak": leak, "dropped": dropped}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="文献假设证据闸门 (H1-H12)")
    ap.add_argument("--card", required=True, help="假设卡 JSON 文件")
    ap.add_argument("--evidence", required=True, help="证据单元 JSON (list) 文件")
    ap.add_argument("--text-store", default="", help="paper_id→提取正文 JSON")
    ap.add_argument("--pool", default="", help="候选池上下文 JSON (H11/H12)")
    ap.add_argument("--pipeline", default="", help="流水线结果 JSON (T4/T5 解锁)")
    ap.add_argument("--semantic-context", default="", help="既有主张、页级原文与人工复核账本引用 JSON")
    ap.add_argument("--out", default="", help="报告写入路径")
    args = ap.parse_args(argv)

    try:
        card = json.loads(Path(args.card).read_text(encoding="utf-8"))
        ev = json.loads(Path(args.evidence).read_text(encoding="utf-8"))
        texts = json.loads(Path(args.text_store).read_text(encoding="utf-8")) \
            if args.text_store else {}
        pool = json.loads(Path(args.pool).read_text(encoding="utf-8")) \
            if args.pool else None
        pipe = json.loads(Path(args.pipeline).read_text(encoding="utf-8")) \
            if args.pipeline else {}
        rep = evaluate_hypothesis(card, ev, texts=texts, pool_ctx=pool,
                                  pipeline_ctx=pipe, semantic_context=(json.loads(
                                      Path(args.semantic_context).read_text(encoding='utf-8'))
                                      if args.semantic_context else None))
    except (GateError, OSError, json.JSONDecodeError) as e:
        print(f"[gate] 输入错误 fail-closed: {e}", file=sys.stderr)
        return 1
    out = json.dumps(rep, ensure_ascii=False, indent=1)
    print(out)
    if args.out:
        Path(args.out).write_text(out, encoding="utf-8")
    st = rep["evidence_status"]
    return {"VERIFIED_THEORY_CANDIDATE": 0, "EXPLORATORY_IDEA_ONLY": 2,
            "NO_HYPOTHESIS": 3}.get(st, 1)


if __name__ == "__main__":
    sys.exit(main())
