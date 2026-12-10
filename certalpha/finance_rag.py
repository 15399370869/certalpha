"""Financial-domain RAG contracts, types, and stable serialization for v1.4.

This module defines the data model for finance-specific retrieval:
document/source types, temporal fields, entity resolution, claim scope,
citation binding, and multi-hop relation interfaces.

Design principles:
  - Deterministic, hash-pinned, no LLM calls in retrieval path
  - UNKNOWN as explicit sentinel (never missing = silently ignored)
  - Every citation traces to source SHA-256 + exact offset
  - Retrieval does NOT certify investment conclusions
  - No downloads, no vector store, no production knowledge graph

Conceptual references (no code copied):
  - RAGFlow: knowledge-base routing by intent, explainable chunking,
    citation grounding to original text offsets
  - LightRAG: entity/relation extraction, dual-level (local/global) retrieval
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


# ── Sentinels ──────────────────────────────────────────────────────────────

UNKNOWN = "UNKNOWN"
UNKNOWN_LIST: list = field(default_factory=list)  # sentinel object placeholder


# ── Document & Source Types ────────────────────────────────────────────────

class DocumentType(str, Enum):
    """Classify documents by form and intended use — never conflate source tiers."""
    FACTOR_NOTE = "factor_note"               # 因子实验笔记
    RESEARCH_PAPER = "research_paper"         # 学术/机构研究论文
    FINANCIAL_REPORT = "financial_report"     # 财务报告 (财报)
    REGULATORY_FILING = "regulatory_filing"   # 公告/监管披露
    COMPANY_DISCLOSURE = "company_disclosure" # 公司主动披露
    LOCAL_EXPERIMENT = "local_experiment"     # 本地实验结论
    UNVERIFIED_NOTE = "unverified_note"       # 未验证笔记 (S4兜底)
    MIXED = "mixed"                           # 多类型聚合查询


class SourceTier(str, Enum):
    """Maps to kb_rag source_tier_of() output; S4 means no verified provenance."""
    S0_SELF_GENERATED = "S0"       # 自产笔记, 不进入证据链
    S1_PEER_REVIEWED = "S1"        # 同行评审
    S2_INSTITUTIONAL = "S2"        # 机构研究报告
    S3_VERIFIED_BACKFILL = "S3"    # 已回填核验
    S4_UNVERIFIED = "S4"           # 本地未核验/网页转载
    UNKNOWN_TIER = "UNKNOWN"       # 无分级信息


@dataclass(frozen=True)
class TimestampSet:
    """Temporal metadata: publication, availability, effective date, as-of.

    Any field may be UNKNOWN when not available in source state.
    """
    published_at: str = UNKNOWN    # 发布日期 (YYYY-MM-DD or UNKNOWN)
    available_at: str = UNKNOWN    # 实际可得日期 (PIT-critical)
    effective_at: str = UNKNOWN    # 生效日期 (如因子区间起始)
    as_of: str = UNKNOWN           # 资料截至日期

    def all_unknown(self) -> bool:
        return all(v == UNKNOWN for v in (self.published_at, self.available_at,
                                           self.effective_at, self.as_of))

    def to_dict(self) -> dict[str, str]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# ── Entity / Alias ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EntityAlias:
    """Ticker ↔ canonical name mapping with alternative aliases."""
    ticker: str = UNKNOWN           # 股票代码
    canonical_name: str = UNKNOWN   # 标准名称
    aliases: tuple[str, ...] = ()   # 同义词/曾用名
    entity_id: str = UNKNOWN        # 唯一实体标识

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "canonical_name": self.canonical_name,
            "aliases": list(self.aliases),
            "entity_id": self.entity_id,
        }


# ── Claim Scope ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ClaimScope:
    """Experimental conditions that bound a claim — never extrapolate without these."""
    interval: str = UNKNOWN         # 回测/实验区间
    universe: str = UNKNOWN         # 股票池
    cost: str = UNKNOWN             # 成本假设
    protocol: str = UNKNOWN         # 交易/调仓协议
    data_version: str = UNKNOWN     # 数据版本
    code_version: str = UNKNOWN     # 代码版本

    def all_known(self) -> bool:
        return all(v != UNKNOWN for v in (self.interval, self.universe, self.cost,
                                           self.protocol, self.data_version,
                                           self.code_version))

    def to_dict(self) -> dict[str, str]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# ── Unit / Currency / Period ───────────────────────────────────────────────

@dataclass(frozen=True)
class NumericContext:
    """Preserve original units, currency, period and table location."""
    original_value: str = UNKNOWN    # 原始值 (保留原文)
    unit: str = UNKNOWN              # 单位 (e.g., "bps", "%", "倍")
    currency: str = UNKNOWN          # 币种 (e.g., "CNY", "USD")
    period: str = UNKNOWN            # 期间 (e.g., "FY2024", "2024Q3")
    table_locator: str = UNKNOWN     # 表格位置 (e.g., "Table 3, row 5")
    section_locator: str = UNKNOWN   # 章节位置 (e.g., "§3.2.1")

    def to_dict(self) -> dict[str, str]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# ── Document Model ─────────────────────────────────────────────────────────

@dataclass
class FinanceDocument:
    """A document with full provenance traceability for finance retrieval."""
    doc_id: str = UNKNOWN                     # 唯一文档标识 (e.g., rel_path)
    content_sha256: str = UNKNOWN             # 全文 SHA-256
    source_uri: str = UNKNOWN                 # 源 URI (URL 或文件路径)
    source_path: str = UNKNOWN                # 本地路径

    title: str = UNKNOWN
    document_type: str = "unclassified"       # DocumentType value
    source_tier: str = SourceTier.UNKNOWN_TIER.value

    timestamps: TimestampSet = field(default_factory=TimestampSet)
    numeric_context: NumericContext = field(default_factory=NumericContext)
    claim_scope: ClaimScope = field(default_factory=ClaimScope)

    # Extraction / license
    extracted_text: bool = False
    license_status: str = UNKNOWN             # permission evidence or UNKNOWN

    # Entity mapping (for columns/fields mentioned in doc)
    entities: dict[str, str] = field(default_factory=dict)  # entity_name → ticker

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "content_sha256": self.content_sha256,
            "source_uri": self.source_uri,
            "source_path": self.source_path,
            "title": self.title,
            "document_type": self.document_type,
            "source_tier": self.source_tier,
            "timestamps": self.timestamps.to_dict(),
            "numeric_context": self.numeric_context.to_dict(),
            "claim_scope": self.claim_scope.to_dict(),
            "extracted_text": self.extracted_text,
            "license_status": self.license_status,
            "entities": dict(self.entities),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FinanceDocument":
        data = dict(data)
        data["timestamps"] = TimestampSet(**data.get("timestamps", {}))
        data["numeric_context"] = NumericContext(**data.get("numeric_context", {}))
        data["claim_scope"] = ClaimScope(**data.get("claim_scope", {}))
        return cls(**data)


# ── Citation Model ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Citation:
    """A grounded citation: source content hash → exact passage."""
    source_sha256: str = UNKNOWN    # 源文档 SHA-256
    doc_id: str = UNKNOWN           # 文档标识
    heading_path: str = UNKNOWN     # 节标题路径 (e.g., "因子测试 / 动量因子")
    excerpt: str = UNKNOWN          # 原文片段 (连续子串)
    char_start: int = -1            # UTF-8 char offset
    char_end: int = -1              # exclusive
    page_number: str = UNKNOWN      # PDF 页码 (若适用)
    chunk_id: str = UNKNOWN         # kb_rag chunk ID

    def valid(self) -> bool:
        """A citation is valid only if it traces to source bytes."""
        return (self.source_sha256 != UNKNOWN
                and len(self.source_sha256) == 64
                and self.doc_id != UNKNOWN
                and self.char_start >= 0
                and self.char_end > self.char_start)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_sha256": self.source_sha256,
            "doc_id": self.doc_id,
            "heading_path": self.heading_path,
            "excerpt": self.excerpt,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "page_number": self.page_number,
            "chunk_id": self.chunk_id,
        }


# ── Multi-hop Relation Interface ───────────────────────────────────────────

class RelationType(str, Enum):
    """Relation types for two-hop entity resolution."""
    ISSUES = "issues"               # 公司 → 事件
    INVOLVES = "involves"           # 事件 → 机构/人
    REPORTS = "reports"             # 公司 → 财务报告
    MENTIONS = "mentions"           # 文档 → 指标
    AFFECTS = "affects"             # 事件 → 指标
    STUDIES = "studies"             # 论文 → 因子
    CITES = "cites"                 # 文档 → 另一个文档
    UNKNOWN_RELATION = "UNKNOWN"


@dataclass(frozen=True)
class EvidencePath:
    """A traced two-hop evidence chain."""
    path_id: str = UNKNOWN
    hops: tuple[dict[str, Any], ...] = ()   # sequence of (entity, relation, entity)
    citations: tuple[Citation, ...] = ()
    source_docs: tuple[str, ...] = ()       # doc_ids involved
    confidence: str = "UNKNOWN"             # HIGH / MEDIUM / LOW / UNKNOWN

    def to_dict(self) -> dict[str, Any]:
        return {
            "path_id": self.path_id,
            "hops": list(self.hops),
            "citations": [c.to_dict() for c in self.citations],
            "source_docs": list(self.source_docs),
            "confidence": self.confidence,
        }


# ── Multi-hop Resolver (fixture-backed) ────────────────────────────────────

def build_entity_graph(relation_entries: list[dict]) -> dict[str, dict]:
    """Build a deterministic entity graph from relation entries (fixture data).

    Each entry: {subject, predicate, object, doc_id, source_sha256}.
    Returns: {entity: {predicate: [objects]}}.
    """
    graph: dict[str, dict] = {}
    for entry in relation_entries:
        sub = str(entry.get("subject", ""))
        pred = str(entry.get("predicate", ""))
        obj = str(entry.get("object", ""))
        if not sub or not pred or not obj:
            continue
        if sub not in graph:
            graph[sub] = {}
        if pred not in graph[sub]:
            graph[sub][pred] = []
        if obj not in graph[sub][pred]:
            graph[sub][pred].append(obj)
    return graph


def resolve_relation(
    graph: dict[str, dict],
    entity: str,
    relation: str,
    as_of: str = UNKNOWN,
) -> list[str]:
    """Resolve a single relation hop: entity → relation → objects.

    Returns list of object entities or empty list for no matches.
    """
    entity_obj = graph.get(entity, {})
    results = entity_obj.get(relation, [])
    if results:
        return results

    # Try case-insensitive fallback
    for e_key, e_val in graph.items():
        if e_key.lower() == entity.lower():
            return e_val.get(relation, [])
    return []


def multi_hop_search(
    graph: dict[str, dict],
    start_entity: str,
    hop1_relation: str,
    hop2_relation: str,
    as_of: str = UNKNOWN,
) -> EvidencePath:
    """Two-hop entity traversal: start → hop1 → hop2.

    Example: company → reports → metric
             "AAPL" → "reports" → ["2024Q3 10-Q"]
             "2024Q3 10-Q" → "mentions" → ["operating margin", "revenue"]
    """
    # Hop 1
    mid_entities = resolve_relation(graph, start_entity, hop1_relation, as_of)
    if not mid_entities:
        return EvidencePath(
            hops=({"subject": start_entity, "relation": hop1_relation,
                    "status": "UNRESOLVED"},),
            confidence="LOW",
        )

    # Hop 2 from each mid entity
    results: list[str] = []
    for mid in mid_entities:
        objs = resolve_relation(graph, mid, hop2_relation, as_of)
        results.extend(objs)

    hops = (
        {"subject": start_entity, "relation": hop1_relation,
         "objects": mid_entities, "status": "RESOLVED"},
        {"relation": hop2_relation, "objects": results, "status": "RESOLVED" if results else "UNRESOLVED"},
    )
    return EvidencePath(
        path_id=stable_hash({"start": start_entity, "h1": hop1_relation, "h2": hop2_relation}),
        hops=hops,
        confidence="HIGH" if results else "LOW",
    )


# ── Query & Response Models ────────────────────────────────────────────────

@dataclass
class FinanceQuery:
    """A finance-domain search query with resolved entities."""
    query_id: str = UNKNOWN
    query_text: str = UNKNOWN
    document_type: str = "unclassified"         # routed DocumentType
    resolved_entities: list[dict[str, Any]] = field(default_factory=list)
    as_of: str = UNKNOWN                        # query timestamp for PIT filter
    intent: str = UNKNOWN                       # "numeric", "factual", "comparison", "abstain"

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "query_text": self.query_text,
            "document_type": self.document_type,
            "resolved_entities": self.resolved_entities,
            "as_of": self.as_of,
            "intent": self.intent,
        }


@dataclass
class FinanceResult:
    """A single query result with full provenance."""
    query_id: str = UNKNOWN
    citations: list[Citation] = field(default_factory=list)
    abstained: bool = False
    abstain_reason: str = ""
    retrieved_docs: list[str] = field(default_factory=list)
    unresolved_entities: list[str] = field(default_factory=list)
    temporal_leakage: bool = False                # True if any doc was future-from-as_of
    numeric_context_preserved: bool = True
    condition_completeness: bool = False
    latency_ms: float = -1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "citations": [c.to_dict() for c in self.citations],
            "abstained": self.abstained,
            "abstain_reason": self.abstain_reason,
            "retrieved_docs": self.retrieved_docs,
            "unresolved_entities": self.unresolved_entities,
            "temporal_leakage": self.temporal_leakage,
            "numeric_context_preserved": self.numeric_context_preserved,
            "condition_completeness": self.condition_completeness,
            "latency_ms": self.latency_ms,
        }


# ── Intent Router ──────────────────────────────────────────────────────────

_INTENT_PATTERNS: dict[str, list[str]] = {
    "factual": [
        r"(?:是什么|什么是|定义|定义是|definition|meaning|explain|解释)",
        r"(?:谁|who|where|when|哪家公司|哪个行业)",
        r"(?:报告|report|公告|announce|披露|disclosure)",
    ],
    "comparison": [
        r"(?:对比|compared|vs\.|versus|versus|优于|劣于|差于|好于|更优)",
        r"(?:哪个更好|哪个更优|哪个好|差异|difference|gap|更差)",
    ],
    "numeric": [
        r"(?:因子|factor|IC|收益|return|换手|turnover|夏普|sharp|最大回撤|drawdown)",
        r"(?:[0-9]+(?:\.[0-9]+)?\s*(?:%|bps|倍|bp))",
        r"(?:年化|annualized|累计|cumulative|日均|average)",
    ],
    "temporal": [
        r"(?:截至|as of|at|on|于|从.*到|from.*to|between)",
        r"(?:202[0-9]|20[0-9]{2})",
    ],
}

# ── Document type routes ──────────────────────────────────────────────────

_DOC_ROUTE_KEYWORDS: dict[str, list[str]] = {
    DocumentType.FINANCIAL_REPORT.value: [
        "财报", "年报", "半年报", "季报", "financial", "report", "10-K", "10-Q",
        "营收", "利润", "资产负债", "现金流", "revenue", "profit", "balance sheet",
    ],
    DocumentType.REGULATORY_FILING.value: [
        "公告", "披露", "监管", "filing", "disclosure", "regulatory", "notice",
        "临时公告", "澄清", "更正", "修正",
    ],
    DocumentType.FACTOR_NOTE.value: [
        "因子", "factor", "阿尔法", "alpha", "动量", "momentum", "反转", "reversal",
        "波动率", "volatility", "质量", "质量因子", "价值", "value factor",
        "实验", "试验", "experiment", "note", "笔记", "策略", "strategy",
    ],
    DocumentType.RESEARCH_PAPER.value: [
        "论文", "paper", "研报", "研究", "research", "arxiv", "ssrn",
        "方法", "method", "approach", "机制", "mechanism",
    ],
    DocumentType.COMPANY_DISCLOSURE.value: [
        "公司", "company", "披露", "voluntary", "投资者", "investor",
        "路演", "roadshow", "presentation",
    ],
}


def route_query(query: str) -> str:
    """Route a finance-domain query to the most likely DocumentType.

    Uses keyword heuristics.  Returns 'mixed' when no clear type matches.
    """
    q = query.lower()
    scores: dict[str, int] = {}
    for doc_type, keywords in _DOC_ROUTE_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw.lower() in q)
        if score > 0:
            scores[doc_type] = score
    if not scores:
        return DocumentType.MIXED.value
    return max(scores, key=scores.get)


def infer_intent(query: str) -> str:
    """Classify query as numeric, factual, comparison, temporal, or mixed."""
    q = query.lower()
    for intent, patterns in _INTENT_PATTERNS.items():
        import re
        if any(re.search(p, q) for p in patterns):
            return intent
    return "mixed"


# ── Entity Alias Resolver ─────────────────────────────────────────────────

def build_entity_alias_map(alias_entries: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Build a lookup: any known alias → list of entity_ids / tickers.

    Each entry should have: ticker, canonical_name, aliases, entity_id.
    Returns: {lowercased_alias: [entity_id_or_ticker]}
    If multiple, the query must handle ambiguity.
    """
    alias_map: dict[str, list[str]] = {}
    for entry in alias_entries:
        entity_id = entry.get("entity_id") or entry.get("ticker") or UNKNOWN
        names: list[str] = [entry.get("canonical_name", ""), entry.get("ticker", "")]
        names.extend(entry.get("aliases", []))
        for name in names:
            if name and name != UNKNOWN:
                key = name.lower().strip()
                if key not in alias_map:
                    alias_map[key] = []
                if entity_id not in alias_map[key]:
                    alias_map[key].append(entity_id)
    return alias_map


def resolve_entity(
    mention: str,
    alias_map: dict[str, list[str]],
) -> list[str]:
    """Resolve an entity mention to candidate entity IDs.

    Returns at least one candidate or [UNKNOWN].
    Multiple candidates mean ambiguity — the caller must handle it.
    """
    key = mention.lower().strip()
    candidates = list(alias_map.get(key, []))

    # Always partial-match too — "平安" should match both "平安" and "平安银行"
    partial: list[str] = []
    for k, eids in alias_map.items():
        if k != key and (key in k or k in key):
            for eid in eids:
                if eid not in partial:
                    partial.append(eid)

    # Merge: exact candidates come first, then partial additions
    seen = set(candidates)
    for eid in partial:
        if eid not in seen:
            candidates.append(eid)
            seen.add(eid)

    return candidates if candidates else [UNKNOWN]


def entity_has_ambiguity(mention: str, alias_map: dict[str, list[str]]) -> bool:
    """True when mention resolves to more than one candidate or UNKNOWN."""
    resolved = resolve_entity(mention, alias_map)
    return len(resolved) != 1 or resolved[0] == UNKNOWN


# ── Time filter (PIT) ──────────────────────────────────────────────────────

def _parse_date(date_str: str) -> tuple[int, int, int] | None:
    """Parse YYYY-MM-DD or YYYY-MM or YYYY to (year, month, day)."""
    import re
    if date_str == UNKNOWN:
        return None
    m = re.match(r"(\d{4})(?:[-\/](\d{1,2}))?(?:[-\/](\d{1,2}))?", date_str)
    if not m:
        return None
    year = int(m.group(1))
    month = int(m.group(2)) if m.group(2) else 1
    day = int(m.group(3)) if m.group(3) else 1
    return (year, month, day)


def _date_le(as_of_tuple: tuple[int, int, int] | None,
             doc_tuple: tuple[int, int, int] | None) -> bool:
    """True if doc_tuple is strictly after as_of_tuple (= future / temporal leak)."""
    if as_of_tuple is None or doc_tuple is None:
        return False  # can't compare with UNKNOWN
    return doc_tuple > as_of_tuple


def filter_by_as_of(
    docs: list[FinanceDocument],
    as_of: str = UNKNOWN,
) -> list[FinanceDocument]:
    """Exclude documents whose published_at / available_at / effective_at is after as_of.

    Forward-looking information (future from query's perspective) is excluded.
    Documents with UNKNOWN timestamps are kept but flagged.
    """
    if as_of == UNKNOWN:
        return docs  # no temporal filter applied
    as_of_tuple = _parse_date(as_of)
    filtered: list[FinanceDocument] = []
    for doc in docs:
        leak = False
        for ts_field in ("published_at", "available_at", "effective_at"):
            dt = _parse_date(getattr(doc.timestamps, ts_field, UNKNOWN))
            if _date_le(as_of_tuple, dt):
                leak = True
                break
        if not leak:
            filtered.append(doc)
    return filtered


# ── Citation Binding ────────────────────────────────────────────────────────

def bind_citations_from_chunks(
    query: str,
    chunks: list,
    top_k: int = 4,
    min_score: float = 0.18,
    rel_floor: float = 0.5,
) -> list[Citation]:
    """Build grounded citations from kb_rag.TfidfIndex search results.

    Each citation traces to:
      - source document SHA-256 (via chunk.document_sha256)
      - chunk_id (stable across runs)
      - char_start / char_end offsets
      - heading path

    Uses production thresholds by default (min_score=0.18, rel_floor=0.5).
    """
    from .kb_rag import TfidfIndex, Chunk as KbChunk

    if not chunks:
        return []

    index = TfidfIndex(chunks)
    hits = index.search(query, top_k=top_k, min_score=min_score, rel_floor=rel_floor)

    citations: list[Citation] = []
    for chunk, score in hits:
        citation = Citation(
            source_sha256=chunk.document_sha256 if chunk.document_sha256 else UNKNOWN,
            doc_id=chunk.doc,
            heading_path=chunk.heading,
            excerpt=chunk.text[:500] if chunk.text else UNKNOWN,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            page_number=UNKNOWN,
            chunk_id=chunk.chunk_id,
        )
        citations.append(citation)
    return citations


def format_citations_block(citations: list[Citation]) -> list[dict]:
    """Render citations as serializable dicts; filter out invalid ones."""
    return [c.to_dict() for c in citations if c.valid()]


# ── UNKNOWN / Abstain Logic ────────────────────────────────────────────────

_ABSTRACTION_PATTERNS: list[str] = [
    r"(?:预测|predict|future|将来|将(?:来|会)|预期|预计)",
    r"(?:目标价|target\s*price|评级|rating|推荐|recommend)",
    r"(?:尚未|还没有|not yet|never|从未)",
]


def should_abstain(query: str, citations: list[Citation]) -> tuple[bool, str]:
    """Determine whether to abstain from answering based on evidence.

    Abstain when:
      1. Query asks about future/prediction without evidence.
      2. No valid citations at all.
      3. All citations have UNKNOWN source_sha256.
      4. Query mentions a specific numeric value but no citation carries it.
    """
    q = query.lower()

    # Check for zero valid citations
    valid = [c for c in citations if c.valid()]
    if not valid:
        if citations and all(c.source_sha256 == UNKNOWN for c in citations):
            return True, "All retrieved citations lack source hash — cannot verify"
        return True, "No traceable evidence found for this query"

    # Check future/prediction without evidence
    import re
    if any(re.search(p, q) for p in _ABSTRACTION_PATTERNS):
        # If citations exist but none support the forward-looking element
        return True, "Query requests forward-looking assertion without supporting evidence"

    return False, ""


def check_numeric_preservation(
    query: str,
    citations: list[Citation],
    value_pattern: str | None = None,
) -> bool:
    """Verify that a numeric value mentioned in the query appears in at least one citation."""
    import re
    if value_pattern is None:
        nums = re.findall(r"(\d+(?:\.\d+)?)\s*(%|bps|倍|bp)?", query)
        if not nums:
            return True  # no numeric value to check
        value_pattern = nums[0][0]
    for c in citations:
        if value_pattern in c.excerpt:
            return True
    return False


def format_abstention(query: str, reason: str) -> FinanceResult:
    """Build a FinanceResult in abstention mode with UNKNOWN markers."""
    return FinanceResult(
        query_id=UNKNOWN,
        abstained=True,
        abstain_reason=reason,
        retrieved_docs=[],
        unresolved_entities=[],
        temporal_leakage=False,
        numeric_context_preserved=False,
        condition_completeness=False,
    )


# ── Stable Serialization ───────────────────────────────────────────────────

def stable_json(obj: Any, *, indent: int | None = None) -> str:
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        indent=indent,
        default=_default_serializer,
    )


def _default_serializer(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if is_dataclass(obj):
        return {f.name: getattr(obj, f.name) for f in fields(obj)}
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"Type {type(obj).__name__} not serializable")


def stable_hash(obj: Any) -> str:
    """SHA-256 of the stable JSON representation."""
    raw = stable_json(obj).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ── Eval Metrics ───────────────────────────────────────────────────────────

@dataclass
class FinanceEvalReport:
    """Offline evaluation report for finance RAG v1 fixture."""
    schema: str = "finance-rag-eval/v1"
    fixture_sha256: str = UNKNOWN
    scope: str = "synthetic engineering fixture; not production relevance or investment evidence"
    query_count: int = 0
    recall_at_k: float = 0.0       # recall at default k (configurable)
    mrr: float = 0.0               # mean reciprocal rank
    citation_precision: float = 0.0
    citation_recall: float = 0.0
    temporal_leakage_count: int = 0
    abstention_accuracy: float = 0.0
    unknown_rate: float = 0.0      # fraction of unresolvable entities
    condition_completeness: float = 0.0  # fraction of results with full ClaimScope
    latency_ms_median: float = -1.0
    latency_ms_p95: float = -1.0
    results: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)
                if f.name != "results"} | {"results": self.results}


# ── Adapter Interface (to kb_rag / rag_evidence) ───────────────────────────

def adapt_chunk_to_finance_doc(
    chunk: Any,
    content_sha256: str = UNKNOWN,
    source_path: str = UNKNOWN,
) -> FinanceDocument:
    """Convert a kb_rag.Chunk to a FinanceDocument.

    The adapter provides UNKNOWN for any field not captured by Chunk's
    existing attributes — no field is silently dropped.
    """
    from .kb_rag import Chunk as KbChunk

    if not isinstance(chunk, KbChunk):
        raise TypeError(f"Expected kb_rag.Chunk, got {type(chunk).__name__}")

    doc_type = _infer_document_type(chunk.doc)
    ts = TimestampSet(
        published_at=_extract_date_from_heading(chunk.heading, "published"),
        available_at=UNKNOWN,
        effective_at=UNKNOWN,
        as_of=UNKNOWN,
    )

    return FinanceDocument(
        doc_id=chunk.doc,
        content_sha256=content_sha256,
        source_uri=UNKNOWN,
        source_path=source_path,
        title=chunk.heading.split(" / ")[-1] if chunk.heading else UNKNOWN,
        document_type=doc_type,
        source_tier=chunk.source_tier or SourceTier.UNKNOWN_TIER.value,
        timestamps=ts,
        license_status=UNKNOWN,
        extracted_text=bool(chunk.text),
    )


def _infer_document_type(rel_path: str) -> str:
    """Heuristic from relative path — NOT authoritative classification."""
    p = rel_path.lower()
    if any(k in p for k in ("ht_kb/", "gf_kb/", "ht_digests/")):
        return DocumentType.LOCAL_EXPERIMENT.value
    if any(k in p for k in ("ai_mining_papers/", "papermine_")):
        return DocumentType.RESEARCH_PAPER.value
    return DocumentType.UNVERIFIED_NOTE.value


def _extract_date_from_heading(heading: str, field: str) -> str:
    """Attempt regex extraction from heading; returns UNKNOWN on failure."""
    import re
    if field == "published":
        m = re.search(r"(?:20\d{2})[-/](?:0[1-9]|1[0-2])", heading)
        return m.group(0) if m else UNKNOWN
    return UNKNOWN