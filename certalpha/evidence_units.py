# -*- coding: utf-8 -*-
"""EvidenceUnit — 论文证据单元 (复审文档 §一: 证据单元入库, 不是文本入库)。

设计要点 (对应审计原文):
  * quote 必须是"已抽取正文的连续片段" — make/verify 均按原文切片核验;
    仅允许空白符折叠差异 (PDF 提取的换行/空格), 其余逐字相等, 否则拒绝。
  * 每条证据携带 paper_sha256 (原件) / text_sha256 (被验证文本) / 页码或字符区间,
    结论、市场、频率、样本期、限制条件显式结构化。
  * 不允许"LLM 对论文的总结"充当证据 — claim_type 显式区分实证发现/作者猜测/
    综述转述/网页摘要 (§六 来源分级 S1-S5 联动)。

fail-closed: 定位失败的 quote 返回 reason, 调用方必须按"未验证"处理 (降级,
不得当作 direct 证据)。
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field

# §六 来源分级
SOURCE_TIERS = {
    "S1": "原始同行评审论文/官方working paper/原始数据论文",
    "S2": "高质量综述/教科书/正式研究报告",
    "S3": "arXiv未审稿论文/机构研究报告",
    "S4": "博客/媒体/网页摘要/二手解读(仅检索线索, 不可作理论依据)",
    "S5": "无法取得全文或出处不明(禁止进入正式假设链)",
}
CLAIM_TYPES = ("empirical_finding", "design", "author_conjecture",
               "review_secondhand", "web_summary")
EVIDENCE_STRENGTHS = ("direct", "indirect", "review_only")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_map(text: str) -> tuple:
    """空白折叠规范化 → (norm_text, orig_pos[i])。

    仅折叠空白 (连续空白→单空格), 其余字符逐位保留, 以便把规范化坐标
    映射回原文精确切片。
    """
    chars: list[str] = []
    pos: list[int] = []
    prev_ws = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if not prev_ws and chars:          # 丢弃开头空白, 折叠内部空白
                chars.append(" ")
                pos.append(i)
            prev_ws = True
        else:
            chars.append(ch)
            pos.append(i)
            prev_ws = False
    return "".join(chars), pos


@dataclass
class EvidenceUnit:
    """一条可审计的原文证据 (§一 JSON 契约的 dataclass 形态)。"""
    evidence_id: str = ""
    paper_id: str = ""
    paper_sha256: str = ""        # PDF 原件 sha256 (可空则调用方须降级说明)
    url: str = ""
    title: str = ""
    source_tier: str = "S3"       # S1..S5
    text_source: str = "fulltext"  # fulltext | abstract
    text_sha256: str = ""         # 被验证文本 (提取正文) 的 sha256
    page: int | None = None
    section: str = ""
    char_start: int = -1
    char_end: int = -1
    quote: str = ""
    quote_verify: str = ""        # strict | whitespace_normalized | FAILED:...
    claim_type: str = "empirical_finding"
    evidence_strength: str = "direct"
    market: str = ""
    frequency: str = ""
    sample_period: str = ""
    population: str = ""
    outcome: str = ""
    limitations: list = field(default_factory=list)

    def locator_present(self) -> bool:
        return self.page is not None or (self.char_start >= 0 and self.char_end > self.char_start)


def _fail_unit(**kw) -> EvidenceUnit:
    u = EvidenceUnit(**kw)
    return u


def make_evidence_unit(text: str, *, paper_id: str, quote: str, title: str = "",
                       url: str = "", source_tier: str = "S3",
                       text_source: str = "fulltext", paper_sha256: str = "",
                       page: int | None = None, section: str = "",
                       claim_type: str = "empirical_finding",
                       evidence_strength: str = "direct", market: str = "",
                       frequency: str = "", sample_period: str = "",
                       population: str = "", outcome: str = "",
                       limitations: list | None = None) -> tuple:
    """在已抽取正文 text 中定位 quote, 返回 (EvidenceUnit, reason)。

    reason == "" 表示验证通过 (strict 或 whitespace_normalized, 记于
    unit.quote_verify); 非空 = 定位失败 → unit.quote_verify = "FAILED:..." ,
    调用方必须按未验证处理 (不得作为 direct 证据, 闸门 H2 会复核)。
    """
    quote = (quote or "").strip()
    if not quote or len(quote) < 8:
        u = _fail_unit(paper_id=paper_id, title=title, url=url,
                       source_tier=source_tier, text_source=text_source,
                       paper_sha256=paper_sha256, quote=quote,
                       claim_type=claim_type, evidence_strength=evidence_strength,
                       market=market, frequency=frequency,
                       sample_period=sample_period, population=population,
                       outcome=outcome, limitations=list(limitations or []),
                       page=page, section=section,
                       text_sha256=sha256_text(text) if text else "")
        u.quote_verify = "FAILED:quote 空或过短(<8字)"
        return u, "quote 空或过短"

    text = text or ""
    tsha = sha256_text(text)
    base = dict(paper_id=paper_id, title=title, url=url, source_tier=source_tier,
                text_source=text_source, text_sha256=tsha, paper_sha256=paper_sha256,
                quote=quote, page=page, section=section, claim_type=claim_type,
                evidence_strength=evidence_strength, market=market,
                frequency=frequency, sample_period=sample_period,
                population=population, outcome=outcome,
                limitations=list(limitations or []))

    # 1) 严格连续子串
    pos = text.find(quote)
    if pos >= 0:
        u = _fail_unit(char_start=pos, char_end=pos + len(quote),
                       quote_verify="strict", **base)
        u.evidence_id = _mk_id(u)
        return u, ""

    # 2) 空白折叠后定位, 映射回原文精确切片 (切片本身仍是原文连续区间)
    tnorm, tpos = _norm_map(text)
    qnorm, _ = _norm_map(quote)
    npos = tnorm.find(qnorm)
    if npos < 0:
        u = _fail_unit(quote_verify="FAILED:quote 非原文连续子串", **base)
        return u, "quote 非原文连续子串"
    start = tpos[npos]
    end = tpos[npos + len(qnorm) - 1] + 1
    if text[start:end].isspace() or not text[start:end].strip():
        u = _fail_unit(quote_verify="FAILED:切片为空白", **base)
        return u, "定位切片为空白"
    u = _fail_unit(char_start=start, char_end=end,
                   quote_verify="whitespace_normalized", **base)
    u.evidence_id = _mk_id(u)
    return u, ""


def _mk_id(u: EvidenceUnit) -> str:
    pid = re.sub(r"[^0-9a-zA-Z_\-\.]", "_", u.paper_id or "unknown")[:40]
    loc = f"p{u.page}" if u.page is not None else f"c{u.char_start}"
    return f"{pid}_{loc}"


def verify_quote(unit: EvidenceUnit | dict, text: str) -> tuple:
    """闸门侧独立复核: 切片连续 + 与 quote 逐字 (仅空白折叠差异) + 文本 sha 锚。

    返回 (ok, reason)。
    """
    if not isinstance(unit, EvidenceUnit):
        unit = EvidenceUnit(**{k: v for k, v in unit.items()
                               if k in EvidenceUnit.__dataclass_fields__})
    if not text:
        return False, "验证文本不在场 fail-closed"
    if unit.text_sha256 and sha256_text(text) != unit.text_sha256:
        return False, "text_sha256 不匹配 (被验证文本已被更换)"
    if unit.char_start < 0 or unit.char_end <= unit.char_start:
        return False, "字符区间缺失"
    if unit.char_end > len(text):
        return False, "字符区间越界"
    slice_ = text[unit.char_start:unit.char_end]
    if not slice_.strip():
        return False, "切片为空白"
    # 连续性: slice_ 是原文 [start,end) 原生切片 (无跳取) — 结构上已保证;
    # 逐字核验 (仅空白折叠差异):
    a, _ = _norm_map(slice_)
    b, _ = _norm_map(unit.quote or "")
    if a != b:
        return False, f"切片与 quote 不一致 (slice={a[:40]!r}… quote={b[:40]!r}…)"
    return True, ""


# ---------------------------------------------------------------------------
# 逐字引用验证 (令文/裁定顺序第 2 项): 引用必须通过完整清单才可作正式证据
#   quote 连续子串 + 页码或字符区间 + 原文文件 SHA + URL/DOI/arXiv/本地来源
#   + 市场/样本期/频率/股票池 + 主张类型与局限条件
#   任一未通过 → 只能作探索性上下文 (machine_verified 之外一律降级)
# ---------------------------------------------------------------------------
CITATION_CHECKS = ("quote_located", "quote_verified", "text_source", "locator",
                   "source_sha", "source_url", "market", "frequency",
                   "sample_period", "population", "claim_type", "limitations",
                   "tier_eligible")
# 软缺 (可补 → needs_human_review) vs 硬坏 (结构已破 → failed)
_CITE_SOFT = ("locator", "source_sha", "source_url", "market", "frequency",
              "sample_period", "population", "limitations",
              "quote_verified", "text_source")


def _ok(cid: str, ok: bool, reason: str = "") -> dict:
    return {"id": cid, "ok": bool(ok), "reason": "" if ok else (reason or cid)}


def verify_citation(unit: EvidenceUnit | dict, text: str | None = None) -> dict:
    """完整引用清单核验 → {ok, citation_status, checks, failed}。

    citation_status:
      machine_verified      全清单通过, 可作正式理论证据 (仍受 source_tier 约束)
      needs_human_review    结构可定位但元数据缺项 → 按令文只能作探索性上下文
      failed                quote 未落在原文 / 来源 S5 / 主张类型非法 → 不得作证据
    text 在场时追加 sha 锚 + 切片逐字复核 (verify_quote); 不在场 → 该项 not_pass
    (needs_human_review), 绝不默认通过。
    """
    if not isinstance(unit, EvidenceUnit):
        unit = from_dict(unit)
    checks = []
    hard_ids: set = set()          # 结构已破 → failed (非软缺)

    # 1) quote 落位 (make/verify 阶段结论)
    located = unit.quote_verify in ("strict", "whitespace_normalized")
    checks.append(_ok("quote_located", located,
                      f"quote_verify={unit.quote_verify or '空'}"))
    if not located:
        hard_ids.add("quote_located")
    # 2) 原文复核 (sha 锚 + 连续切片)
    if located and text:
        q_ok, q_reason = verify_quote(unit, text)
        checks.append(_ok("quote_verified", q_ok, q_reason))
    else:
        checks.append(_ok("quote_verified", False,
                          "验证文本不在场 fail-closed" if located
                          else "quote 未定位, 不复核"))
    # 3) 全文而非摘要冒充 (摘要级 → 只能人工复核)
    checks.append(_ok("text_source", unit.text_source == "fulltext",
                      f"text_source={unit.text_source or '空'} (摘要冒充全文)"))
    # 4) 页码或字符区间
    checks.append(_ok("locator", unit.locator_present(), "缺页码与字符区间"))
    # 4) 原文哈希锚 (两级, 均64hex):
    #    a) paper_sha256 —— PDF/原件文件哈希 (强锚, 优先)
    #    b) 兜底: text_sha256(全文内容哈希) + url(可回溯) + text_source=fulltext
    #       —— 网页/文本类原件无 PDF 时的可审计锚; 两者皆缺 → 缺原文文件 SHA
    sha = (unit.paper_sha256 or "").strip()
    tsha = (unit.text_sha256 or "").strip()
    hex64 = lambda x: len(x) == 64 and all(c in "0123456789abcdef" for c in x)  # noqa: E731
    anchor_ok = hex64(sha) or (hex64(tsha) and bool((unit.url or "").strip())
                               and unit.text_source == "fulltext")
    checks.append(_ok("source_sha", anchor_ok,
                      "缺原文文件 SHA (paper_sha256) 且无 全文哈希+URL 内容锚"))
    # 5) URL / DOI / arXiv / 本地来源
    checks.append(_ok("source_url", bool((unit.url or "").strip()), "缺 URL/DOI/本地来源"))
    # 6-9) 市场/频率/样本期/股票池
    for cid, val in (("market", unit.market), ("frequency", unit.frequency),
                     ("sample_period", unit.sample_period),
                     ("population", unit.population)):
        checks.append(_ok(cid, bool(str(val or "").strip()), f"缺 {cid}"))
    # 10) 主张类型白名单 (非法枚举 = 结构已破 → failed)
    ct = (unit.claim_type or "").strip()
    if not ct:
        checks.append(_ok("claim_type", False, "缺 claim_type"))
    else:
        valid_ct = ct in CLAIM_TYPES
        checks.append(_ok("claim_type", valid_ct, f"claim_type 非法: {ct}"))
        if not valid_ct:
            hard_ids.add("claim_type")
    # 11) 局限条件 ≥1
    lim = [x for x in (unit.limitations or []) if str(x).strip()]
    checks.append(_ok("limitations", len(lim) >= 1, "缺局限条件 (limitations 空)"))
    # 12) 来源级 (S5 禁入)
    tier_ok = unit.source_tier != "S5"
    checks.append(_ok("tier_eligible", tier_ok, "S5 出处不明, 禁止作证据"))
    if not tier_ok:
        hard_ids.add("tier_eligible")

    failed_hard = [c for c in checks if not c["ok"] and c["id"] in hard_ids]
    if failed_hard:
        status = "failed"
    elif any(not c["ok"] for c in checks):
        status = "needs_human_review"
    else:
        status = "machine_verified"
    return {"ok": status == "machine_verified",
            "citation_status": status,
            "checks": checks,
            "failed": [c["id"] for c in checks if not c["ok"]]}


def to_dict(u: EvidenceUnit) -> dict:
    return asdict(u)


def from_dict(d: dict) -> EvidenceUnit:
    return EvidenceUnit(**{k: v for k, v in d.items()
                           if k in EvidenceUnit.__dataclass_fields__})


def append_jsonl(path: str, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> list:
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    except FileNotFoundError:
        return []
    return rows


__all__ = ["EvidenceUnit", "SOURCE_TIERS", "CLAIM_TYPES", "EVIDENCE_STRENGTHS",
           "CITATION_CHECKS", "make_evidence_unit", "verify_quote",
           "verify_citation", "sha256_text", "sha256_file",
           "to_dict", "from_dict", "append_jsonl", "read_jsonl"]
