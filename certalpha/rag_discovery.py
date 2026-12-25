"""Bilingual concept embeddings and diversity selection for exploratory literature only."""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np

from .rag_fusion import FusedHit, _TERMS, fused_candidates
from .rag_policy import STRONG, has_shared_span, query_script

VERSION = "finance-concept-v1.1"
# Longest alias wins. Do not equate illiquidity with liquidity or negate a signal.
_GROUPS = (
    ("低波动", "低波异象", "低风险异象", "low volatility", "low-volatility", "low risk anomaly"),
    ("短期反转", "短期反转效应", "短线反转", "short-term reversal", "short term reversal"),
    ("非流动性", "非流动性指标", "illiquidity", "amihud"),
    ("成交量收缩", "缩量", "量能萎缩", "volume contraction", "shrinking volume"),
    ("成交量", "交易量", "trading volume"),
    ("交易冲击", "价格冲击", "市场冲击", "market impact", "price impact"),
    ("因子拥挤", "交易拥挤", "拥挤度", "factor crowding", "crowded trades"),
    ("因子衰减", "信号衰减", "alpha decay", "signal decay", "factor decay"),
    ("风格暴露", "风格敞口", "style exposure", "style exposures"),
    ("行业中性化", "行业中性", "行业调整", "industry neutralization", "industry neutral"),
    ("市值中性化", "市值中性", "规模中性", "size neutralization", "size neutral"),
    ("动量", "趋势延续", "价格延续", "momentum"),
    ("因子动量", "factor momentum"),
    ("股票动量", "stock momentum"),
    ("信息系数", "rankic", "rank ic", "information coefficient"),
    ("样本外", "样本外检验", "out-of-sample", "out of sample", "oos"),
    ("回测过拟合", "回测过拟合概率", "backtest overfitting", "pbo", "cscv"),
    ("多重检验", "多重假设检验", "multiple testing", "multiple comparisons"),
    ("错误发现率", "false discovery rate", "fdr"),
    ("交叉验证", "时序交叉验证", "时序cv", "cross validation", "cross-validation"),
    ("遗传规划", "遗传编程", "genetic programming"),
    ("因果推断", "因果识别", "causal inference"),
    ("互信息", "mutual information"),
    ("高频", "high-frequency", "high frequency"),
    ("卷积神经网络", "cnn", "convolutional neural network"),
    ("循环神经网络", "rnn", "recurrent neural network"),
    ("强化学习", "reinforcement learning"),
    ("交易成本", "交易费用", "transaction cost", "transaction costs", "trading costs"),
    ("换手率", "换手", "turnover"),
    ("价值", "价值因子", "value factor"),
)
_GENERIC = {"因子", "选股", "回测", "异象", "标签", "失效", "规模", "价值", "波动"}
_ALIASES = {term: zh for zh, en in _TERMS if zh not in _GENERIC for term in (zh, en)}
_ALIASES.update({term: group[0] for group in _GROUPS for term in group})
_NAMES = sorted(set(_ALIASES.values()))
_POS = {name: i for i, name in enumerate(_NAMES)}
_ZH = re.compile("|".join(re.escape(t) for t in sorted(_ALIASES, key=len, reverse=True)
                          if not t.isascii()))
_EN = re.compile(r"(?<![a-z0-9])(?:" + "|".join(
    re.escape(t) for t in sorted(_ALIASES, key=len, reverse=True) if t.isascii()) + r")(?![a-z0-9])")
_CAUTION = re.compile(
    r"失效|不显著|未通过|弱化|无法复现|衰减|反向|表现不佳|显著下降|过拟合风险|"
    r"成本后为负|扣费后亏损|样本外下降|消失|不稳健|"
    r"\b(?:insignificant|not significant|disappears?|fails? to|underperform\w*|decays?)\b", re.I)


def concepts(text):
    normalized = text.lower()
    return {_ALIASES[term] for term in _ZH.findall(normalized) + _EN.findall(normalized)}


def caution_sentence(text, wanted):
    """The warning and a queried concept must occur together in an original sentence."""
    for sentence in re.split(r"[。！？；;\n]|(?<=[.!?])\s+", text):
        if sentence.lstrip(" #*-\t").startswith("风险提示"):
            continue
        if len(sentence) <= 280 and _CAUTION.search(sentence) and wanted.intersection(concepts(sentence)):
            return sentence.strip()
    return ""


def _normalize(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-8)


class ConceptIndex:
    """Embed concepts using positive pointwise mutual information in this snapshot."""
    def __init__(self, chunks):
        indicators = np.zeros((len(chunks), len(_NAMES)), dtype=np.float32)
        self.titles = np.zeros_like(indicators)
        for i, chunk in enumerate(chunks):
            for term in concepts(chunk.text):
                indicators[i, _POS[term]] = 1
            if chunk.heading != chunk.doc:
                for term in concepts(chunk.heading.split(" / ", 1)[0]):
                    self.titles[i, _POS[term]] = indicators[i, _POS[term]]
        df = indicators.sum(axis=0)
        joint = indicators.T @ indicators
        expected = np.outer(df, df) / max(1, len(chunks))
        associations = np.log(np.maximum(1, joint / np.maximum(expected, 1e-8)))
        associations[joint < 3] = 0
        np.fill_diagonal(associations, 0)
        self.basis = np.eye(len(df), dtype=np.float32) + .3 * _normalize(associations)
        self.weights = 1 + np.log((1 + len(chunks)) / (1 + df))
        self.indicators = indicators
        self.vectors = _normalize((indicators * self.weights) @ self.basis)

    def similarities(self, wanted):
        cols = [_POS[term] for term in sorted(wanted)]
        vector = (self.weights[cols, None] * self.basis[cols]).sum(axis=0)
        scores = self.vectors @ (vector / max(1e-8, np.linalg.norm(vector)))
        # Co-occurrence alone cannot admit a passage about a different mechanism.
        scores[~self.indicators[:, cols].any(axis=1)] = 0
        return scores, self.titles[:, cols].mean(axis=1)


@dataclass
class Candidate:
    hit: FusedHit
    relevance: float
    similarity: float = 0.
    semantic_only: bool = False
    caution: str = ""
    require_concept: bool = False


def source_family(doc):
    """Known companion cards/transcripts of a single report share one selection slot."""
    matched = re.match(r"^(?:ht_kb|ht_digests|ht_texts|gf_kb|gf_texts)/(ht|gf)0*(\d+)(?:[_.])", doc)
    return matched[1] + matched[2] if matched else doc


def _supported(query, text, score, policy):
    if policy.classify(query, text, score) == STRONG:
        return True
    # A weak lead needs a substantive phrase or an exact short query.
    width = 4 if query_script(query) == "cjk" else 5
    return len(query.strip()) >= 2 and has_shared_span(query, text, min(width, len(query.strip())))


def _split_match(query, text):
    """Short Chinese compounds can appear in reverse order, e.g. 拐点 and 反转."""
    if not re.fullmatch(r"[\u3400-\u9fff]{4,8}", query):
        return False
    return any(query[:i] in text and query[i:] in text
               for i in range(2, len(query)-1)
               if query[:i] in _ALIASES or query[i:] in _ALIASES)


def _diverse(candidates, limit):
    """Greedy MMR over original passage shingles, with at most one reserved caution slot."""
    selected = []
    remaining = sorted(candidates, key=lambda c: -c.relevance)
    redundancy = {c.hit.chunk.doc: 0. for c in remaining}
    # Integer hashes keep the temporary shingle sets small on long reports.
    shingles = {}

    def features(chunk):
        if chunk.doc not in shingles:
            text = re.sub(r"\s+", "", chunk.text.casefold())
            shingles[chunk.doc] = {hash(text[i:i+3]) for i in range(max(1, len(text)-2))}
        return shingles[chunk.doc]
    while remaining and len(selected) < limit:
        pool = remaining
        if len(selected) == 1 and not selected[0].caution:
            pool = [c for c in remaining if c.caution] or remaining
        best = max(pool, key=lambda c: .7 * c.relevance - .3 * redundancy[c.hit.chunk.doc])
        family = source_family(best.hit.chunk.doc)
        remaining = [c for c in remaining if source_family(c.hit.chunk.doc) != family]
        selected.append(best)
        left = features(best.hit.chunk)
        for other in remaining:
            doc = other.hit.chunk.doc
            right = features(other.hit.chunk)
            common = len(left & right)
            overlap = common / max(1, len(left) + len(right) - common)
            redundancy[doc] = max(redundancy[doc], overlap)
    return selected


def discover(index, query, policy, limit, candidate_k):
    """Add concept matches before truncation, preserving the best supported direct hit."""
    if not query.strip() or not index.chunks:
        return []
    base = fused_candidates(index, query, policy=policy, top_k=min(50, max(16, limit*4)),
                            candidate_k=candidate_k)
    wanted = concepts(query)
    # E.g. "recurrent neural network" must not be satisfied by just "network".
    specific_term = len(wanted) == 1 and (query.lower().strip() in _ALIASES
                                         or query_script(query) == "latin")
    candidates = {}
    champion = None
    for rank, hit in enumerate(base):
        direct = hit.variant == query and not hit.via_summary
        if specific_term and not wanted.intersection(concepts(hit.chunk.text)):
            continue
        split = direct and _split_match(query, hit.chunk.text)
        if not split and not _supported(hit.variant, hit.chunk.text, hit.raw_score, policy):
            continue
        strength = policy.classify(query, hit.chunk.text, hit.raw_score)
        relevance = 1 / (1 + .09 * rank)
        if not direct or (strength != STRONG and not split):
            relevance *= .65
        elif rank == 0:
            champion = hit.chunk.doc
        candidates[hit.chunk.doc] = Candidate(hit, relevance, require_concept=specific_term)
    if wanted:
        scores, titles = index.concept_index.similarities(wanted)
        for candidate in candidates.values():
            pos = index.positions[candidate.hit.chunk.chunk_id]
            candidate.similarity = float(scores[pos])
            candidate.relevance += .28 * candidate.similarity + .55 * float(titles[pos])
            candidate.caution = caution_sentence(candidate.hit.chunk.text, wanted)
        # Rank titles before truncation. A matching title still needs body evidence.
        relevance = .78 * scores + .75 * titles
        for pos in np.argsort(-relevance, kind="stable")[:candidate_k]:
            similarity = float(scores[pos])
            if not similarity:
                break
            if similarity < .35 and not titles[pos]:
                continue
            chunk = index.chunks[pos]
            if chunk.doc == champion or (chunk.doc in candidates and candidates[chunk.doc].relevance >= relevance[pos]):
                continue
            hit = FusedHit(chunk, 0., 0., query)
            candidates[chunk.doc] = Candidate(
                hit, float(relevance[pos]), similarity, semantic_only=True,
                caution=caution_sentence(chunk.text, wanted), require_concept=True)
    if champion:
        candidates[champion].relevance = 2.
    return _diverse(candidates.values(), limit)


def discovery_answer(packet):
    """Quote only complete, located lines. Never synthesize a research verdict."""
    sections = []
    query = packet["query"]
    wanted = concepts(query)
    for entry in packet["entries"]:
        lines = [f["text"] for f in entry["fragments"]]
        if not lines or not entry["permissions"]["model_excerpt"]:
            continue
        caution = entry["caution_excerpt"]
        # A PDF filename or page-directory link is rarely an informative quotation.
        prose = [line for line in lines if not re.search(r"\.pdf\b|页图库|源文件", line, re.I)]
        if not caution and any(wanted.intersection(concepts(line)) for line in prose):
            lines = prose
        fragment = max(lines, key=lambda line: (
            bool(caution and caution in line), query.casefold() in line.casefold(),
            _split_match(query, line), len(wanted & concepts(line)),
            sum(word in line.casefold() for word in query.casefold().split()),
            has_shared_span(query, line, 4), not line.startswith("#")))
        label = "概念匹配" if entry["score_kind"] == "concept" else "词面匹配"
        if entry["retrieval_confidence"] == "weak":
            label += "，弱线索"
        if caution:
            label += "，含风险或失效表述"
        sections.append(f"[{entry['evidence_id']}] {entry['doc']} · {label}\n{fragment}")
    if not sections:
        return "知识库中未找到足够相关的原文段落。"
    return "以下为研报检索线索，实验条件及结论待核验。\n\n" + "\n\n".join(sections)
