"""Registered literature corpus, versioned Markdown chunks and lexical TF-IDF.

Structured context/permissions live in rag_evidence. This module's legacy tuple
digest API delegates to that policy. Search scores are corpus-dependent; neither
a hit nor a source tier proves an empirical claim. No factor trial runs here.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np

from ._paths import NOTES_DIR as DEFAULT_NOTES_DIR
# §六 单一来源分级表: paper_miner 的 SOURCE_TIER_MAP (arxiv/local_pdf/local_text) 不复制
from .paper_miner import tier_for_source
_EXCLUDE_HINTS = ("gh_paper_search_results", "exp_", ".csv", "knowledge_cards")

# ---------------------------------------------------------------------------
# 语料注册表 (R16 优化 #1: 子目录知识库 ht_kb/gf_kb/ht_digests 等纳入检索)
# 仅枚举 data/kb_corpus.json 登记的目录，缺失或无效时报错。
# 注册表比盲目 **/*.md 更可控——data/ 下有中间产物目录(如 gf_pdf_text)不该全收。
# ---------------------------------------------------------------------------
_REGISTRY_NAME = "kb_corpus.json"


def _load_registry(notes_dir: str) -> list[dict]:
    """读语料注册表; 返回 [{dir, include, exclude}](dir 相对 notes_dir)。"""
    reg = os.path.join(notes_dir, _REGISTRY_NAME)
    with open(reg, encoding="utf-8") as f:
        j = json.load(f)
    if not isinstance(j, dict) or not isinstance(j.get("dirs"), list):
        raise ValueError("Invalid RAG corpus registry")
    entries = []
    root = Path(notes_dir).resolve()
    for row in j["dirs"]:
        if not isinstance(row, dict) or not isinstance(row.get("dir"), str) or not row["dir"].strip():
            raise ValueError("Invalid RAG registry directory")
        (root / row["dir"]).resolve().relative_to(root)
        inc, exc = row.get("include", ["*.md"]), row.get("exclude", [])
        if not all(isinstance(x, list) and all(isinstance(p, str) and p for p in x) for x in (inc, exc)):
            raise ValueError("Invalid RAG registry patterns")
        if any(Path(p).anchor or ".." in Path(p).parts for p in inc):
            raise ValueError("RAG registry pattern outside corpus")
        entries.append(dict(dir=row["dir"], include=inc, exclude=exc))
    return entries


def _iter_corpus_files(notes_dir: str, *, purpose="local_index", usage=None) -> list[str]:
    """Enumerate only explicitly registered scopes. An empty registry admits nothing."""
    from .literature_library import hidden_documents
    entries = _load_registry(notes_dir)
    if not entries:
        return []
    from .rag_usage import Usage
    usage = usage or Usage(notes_dir)
    hidden = hidden_documents(notes_dir, usage=usage)
    root = Path(notes_dir).resolve()
    files: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        base = os.path.normpath(os.path.join(notes_dir, entry["dir"]))
        for pat in entry["include"]:
            for path in sorted(glob.glob(os.path.join(base, "**", pat), recursive=True)):
                path = os.path.normpath(path)
                Path(path).resolve().relative_to(root)
                if path in seen:
                    continue
                rel = os.path.relpath(path, notes_dir)
                if not usage.allows(rel, purpose):
                    continue
                if rel.replace("\\", "/") in hidden:
                    continue
                if any(h in rel for h in _EXCLUDE_HINTS):
                    continue
                if any(h in rel for h in entry["exclude"]):
                    continue
                seen.add(path)
                files.append(path)
    return files


# ---------------------------------------------------------------------------
# 语料切分: markdown -> 节级 chunk
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    chunk_id: str          # 文档版本 + 标题路径 + 精确位置的 SHA-256
    doc: str               # 文件名(引用溯源用)
    heading: str           # 所在节的完整标题路径
    text: str              # 节正文(含标题行)
    evidence: str = ""     # 证据级(R16 #8): 从卡片头"证据等级/证据级/评级"解析
    source_tier: str = ""  # §六 来源级 S1..S5; 自产笔记为空
    tier_status: str = ""  # SELF_GENERATED | DECLARED_SOURCE | WEB_REPOST |
                           # LOCAL_UNVERIFIED_RESEARCH | INSTITUTIONAL_RESEARCH_VERIFIED
    evidence_eligible: bool = False   # 能否作正式理论证据 (S4/S5 恒 False)

    document_sha256: str = ""
    char_start: int = 0     # decoded UTF-8 text character offsets, NOT PDF offsets
    char_end: int = 0
    context_sections: list[dict] = field(default_factory=list)

    def cite(self) -> str:
        return f"{self.doc}::{self.heading}"


# ---------------------------------------------------------------------------
# §六 来源分级 (KB 检索面) — 用户裁定 2026-10-10: S4/LOCAL_UNVERIFIED_RESEARCH 兜底
#   裁定原文要点:
#     * ht_kb/gf_kb 等研究底稿, **无来源行/URL/发布机构/发布日期/原件哈希** →
#       source_tier=S4, source_status=LOCAL_UNVERIFIED_RESEARCH, evidence_eligible=false;
#     * 允许: RAG 检索 / 显式标注的探索性灵感上下文 / 生成 EXPLORATORY_IDEA_ONLY;
#     * 禁止: 单独支撑可信理论 / 进 VERIFIED / 用于实证数字·结论·引文 / 作正式卡唯一理论依据;
#     * 升级: 只能由**回填记录**升 S3 INSTITUTIONAL_RESEARCH_VERIFIED;
#       **不因"路径像研报"或"文件里出现机构名"自动升**(方案A 的路径→S3 规则按裁定撤除)。
#   轴分离: 不读卡片"证据级/证据等级"(研究质量轴), 两轴并列, 禁止互相升级。
# ---------------------------------------------------------------------------
ST_SELF = "SELF_GENERATED"
ST_DECL = "DECLARED_SOURCE"
ST_WEB = "WEB_REPOST"
ST_LOCAL = "LOCAL_UNVERIFIED_RESEARCH"
ST_VERIFIED = "INSTITUTIONAL_RESEARCH_VERIFIED"
TIER_ELIGIBLE = ("S1", "S2", "S3")          # evidence_eligible 判据 (S4/S5 永不 eligible)

_SOURCE_LINE = re.compile(r"^(?:>\s*)?[-*]?\s*\*{0,2}(来源|出处|源文件|source)\*{0,2}"
                          r"\s*[:：]\s*(.+)$", re.M | re.I)
_SELF_PREFIX = ("learning_", "diagnosis_", "experiment_", "exp_summary_",
                "reading_notes_chat", "lesson_", "meta_", "test_", "repro_")
_SELF_DIRS = ("knowledge_cards/", "ht_pages/")
_SELF_DECL = re.compile(r"对话式研究助手")
_WEB_DECL = re.compile(r"(公众号|知乎|微信|博客|网页|转载|媒体|微博|新闻|"
                       r"腾讯云|雪球|东方财富|同花顺|量化投资与机器学习|"
                       r"BigQuant|zhuanlan|baidu|csdn)", re.I)
_PEER_DECL = re.compile(r"(同行评审|peer[- ]?review|doi\s*[:：]|ssci|期刊)", re.I)
_ARXIV_DECL = re.compile(r"(arxiv|arxiv\.org)", re.I)


def _evidence_eligible(tier: str) -> bool:
    """能否作正式理论证据 (令文 H10 同口径: S4/S5 永不可)。"""
    return tier in TIER_ELIGIBLE


def source_tier_of(doc: str, head: str = "",
                   backfill: dict | None = None) -> tuple[str, str]:
    """(source_tier, source_status)。

    优先级: 回填记录 > 自产 > 声明行 > **兜底 S4/LOCAL_UNVERIFIED_RESEARCH**。
    fail-closed: 出处无法证明 → S4, 不因路径/机构名自动升级。
    """
    rel = (doc or "").replace("\\", "/")
    base = rel.rsplit("/", 1)[-1]
    # ① 回填记录 (用户裁定: 只有可审计回填才允许 S4→S3)
    if backfill and _valid_backfill(backfill):
        return str(backfill.get("source_tier") or "S3"), ST_VERIFIED
    # ② 自产笔记 (不是文献, 不入 S 表)
    if (base.startswith(_SELF_PREFIX)
            or any(rel.startswith(d) or f"/{d}" in rel for d in _SELF_DIRS)
            or _SELF_DECL.search(head or "")):
        return "", ST_SELF
    # ③ 笔记声明的来源行
    m = _SOURCE_LINE.search(head or "")
    if m:
        decl = m.group(2).strip()
        if _WEB_DECL.search(decl):
            return "S4", ST_WEB
        if _PEER_DECL.search(decl):
            return "S1", ST_DECL
        if _ARXIV_DECL.search(decl):
            return "S3", ST_DECL
        # papermine 格式 "arxiv — url" / "local_pdf — path" (复用 paper_miner 单一映射表)
        src = re.split(r"[—–-]{1,3}http|—|–", decl)[0].strip().lower()
        return tier_for_source(src), ST_DECL
    # ④ 无来源元数据 → 用户裁定兜底
    return "S4", ST_LOCAL


def _valid_backfill(rec: dict) -> bool:
    """回填记录合法性: 必须能指回原始出处 (机构 + URL 或原件 SHA)。"""
    if not isinstance(rec, dict):
        return False
    if str(rec.get("source_tier") or "") != "S3":
        return False
    has_origin = bool(str(rec.get("url") or "").strip()
                      or str(rec.get("document_sha256") or "").strip())
    return bool(str(rec.get("publisher") or "").strip()) and has_origin


def tier_label(tier: str, status: str) -> str:
    """Chunk → digest 行内标注 (裁定要求"作为灵感上下文时必须显式标注")。"""
    if status == ST_SELF:
        return ", 自产笔记(不入S表)"
    if not tier:
        return ""
    if status == ST_LOCAL:
        return f", 来源级{tier}·本地未核验(不可作理论证据)"
    if status == ST_WEB:
        return f", 来源级{tier}·网页转载(仅线索)"
    if status == ST_VERIFIED:
        return f", 来源级{tier}·已回填核验"
    return f", 来源级{tier}"


# ---------------------------------------------------------------------------
# §12.3-1 全库统一来源元数据 (裁定字段集) + 回填记录读取
# ---------------------------------------------------------------------------
BACKFILL_NAME = "kb_source_backfills.jsonl"
META_NAME = "kb_source_meta.json"
_PUB_DATE_RE = re.compile(
    r"(?:发布日期|日期|published|publication\s*date)\*{0,2}\s*[:：]\s*"
    r"([0-9]{4}[-–/年][0-9]{1,2}(?:[-–/月][0-9]{1,2}日?)?)", re.I)
_PDF_RE = re.compile(r"\*{0,2}(?:PDF|源文件)\*{0,2}\s*[:：]\s*`?([^`\n]+)`?")
_PUBLISHER_RE = re.compile(
    r"(华泰证券|华泰|广发证券|广发|国盛证券|国盛|中信建投|中信|招商证券|招商|"
    r"海通证券|海通|申万宏源|申万|兴业证券|兴业|长江证券|长江|天风证券|天风|"
    r"arXiv|SSRN|NBER)", re.I)


def load_backfills(notes_dir: str = DEFAULT_NOTES_DIR) -> dict:
    """读回填记录 {doc: record}; 无文件/坏行 fail-closed 丢弃, 不猜。"""
    p = os.path.join(notes_dir, BACKFILL_NAME)
    out: dict = {}
    if not os.path.exists(p):
        return out
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                doc = str(r.get("doc") or "").replace("\\", "/")
                if doc:
                    out[doc] = r
    except OSError:
        return {}
    return out


def doc_meta(path: str, rel: str, head: str,
             backfill: dict | None = None) -> dict:
    """单文档统一元数据 (裁定字段集)。document_sha256 = 文件字节哈希。"""
    try:
        with open(path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
    except OSError:
        sha = ""
    bf = (backfill or {}).get(rel)
    tier, status = source_tier_of(rel, head, backfill=bf)
    dm_date = _PUB_DATE_RE.search(head or "")
    dm_pdf = _PDF_RE.search(head or "")
    dm_pub = _PUBLISHER_RE.search(head or "")
    url_m = re.search(r"https?://[^\s)\"'`]+", head or "")
    return {
        "doc": rel,
        "source_tier": tier,
        "source_status": status,
        "source_url": (str(bf.get("url") or "") if bf else "") or (url_m.group(0) if url_m else ""),
        "local_origin": rel,
        "publisher": (str(bf.get("publisher") or "") if bf else "") or (dm_pub.group(1) if dm_pub else ""),
        "publication_date": (str(bf.get("publication_date") or "") if bf else "") or (dm_date.group(1) if dm_date else ""),
        "document_sha256": sha,
        "evidence_eligible": _evidence_eligible(tier),
        "backfill": bool(bf and _valid_backfill(bf)),
        "backfill_hint": {"pdf_or_source_file": dm_pdf.group(1).strip() if dm_pdf else "",
                          "publisher_seen": dm_pub.group(1) if dm_pub else "",
                          "url_seen": url_m.group(0) if url_m else ""},
    }


def build_source_meta(notes_dir: str = DEFAULT_NOTES_DIR) -> dict:
    """全库统一来源元数据 → {doc: meta}; 另含 _summary。"""
    backfills = load_backfills(notes_dir)
    metas: dict = {}
    for path in _iter_corpus_files(notes_dir):
        rel = os.path.relpath(path, notes_dir).replace("\\", "/")
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                head = f.read(800)
        except OSError:
            head = ""
        metas[rel] = doc_meta(path, rel, head, backfills)
    dist: dict = {}
    for m in metas.values():
        k = f"{m['source_tier'] or '-'}|{m['source_status']}"
        dist[k] = dist.get(k, 0) + 1
    return {"generated_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
            "notes_dir": notes_dir,
            "n_docs": len(metas),
            "n_backfills": len(backfills),
            "distribution": dict(sorted(dist.items(), key=lambda kv: -kv[1])),
            "n_evidence_eligible": sum(1 for m in metas.values() if m["evidence_eligible"]),
            "docs": metas}


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.M)
# 证据级解析: ht卡片"**证据等级**: A(全文实证)" / gf卡片"**证据级**: B⁺(...)" /
# R9笔记"**评级**: A⁻" / 实验笔记"评级: B⁺"
_EVIDENCE_RE = re.compile(
    r"(?:证据等级|证据级|评级)\*?\*?\s*[:：]\s*\*?\*?\s*"
    r"([ABCD][⁺⁻±+\-]?(?:\([^)\n]{0,14}\))?)")


def split_markdown(text: str, doc: str, max_chars: int = 1200,
                   backfill: dict | None = None, *,
                   document_sha256: str = "") -> list[Chunk]:
    """Versioned chunks with exact decoded-text offsets and ancestor context.

    PDF page numbers cannot be inferred from Markdown headings. Claim validation
    remains the responsibility of knowledge_model and its hash-pinned page store.
    """
    if max_chars < 40:
        raise ValueError("max_chars must be at least 40")
    version = document_sha256 or hashlib.sha256(text.encode("utf-8")).hexdigest()
    # Ignore heading-like lines inside fenced formula/code blocks.
    matches, fence, pos = [], "", 0
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        marker = re.match(r"(`{3,}|~{3,})", stripped)
        if marker:
            token = marker.group(1)
            if not fence:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = ""
        elif not fence:
            m = _HEADING_RE.match(line.rstrip("\r\n"))
            if m:
                matches.append((pos, len(m.group(1)), m.group(2).strip()))
        pos += len(line)
    spans, parents = [], []
    if not matches or matches[0][0] > 0:
        spans.append(dict(start=0, end=matches[0][0] if matches else len(text),
                          heading=doc, ancestors=[]))
    preamble = list(spans)
    for i, (start, level, title) in enumerate(matches):
        while parents and parents[-1][0] >= level:
            parents.pop()
        heading = " / ".join([p[1] for p in parents] + [title])
        section = dict(start=start, end=matches[i+1][0] if i+1 < len(matches) else len(text),
                       heading=heading, ancestors=preamble + [p[2] for p in parents])
        spans.append(section)
        parents.append((level, title, section))
    tier, tstat = source_tier_of(doc, text[:800], backfill=backfill)
    out = []
    for section in spans:
        # Keep the ancestor metadata, but don't rank an empty heading as evidence.
        section_body = text[section['start']:section['end']]
        if not _HEADING_RE.sub('', section_body).strip():
            continue
        contexts = [dict(heading=a['heading'], char_start=a['start'],
                         char_end=a['end'], text=text[a['start']:a['end']])
                    for a in section['ancestors'] + [section]]
        start, end, part = section['start'], section['end'], 0
        while start < end:
            stop = min(start + max_chars, end)
            if stop < end:
                boundary = text.rfind("\n", start + max_chars // 2, stop)
                if boundary > start:
                    stop = boundary + 1
            left = start + len(text[start:stop]) - len(text[start:stop].lstrip())
            right = stop - (len(text[start:stop]) - len(text[start:stop].rstrip()))
            body = text[left:right]
            start = stop
            if not body:
                continue
            part += 1
            heading = section['heading']
            if section['end'] - section['start'] > max_chars:
                heading += f" (part{part})"
            identity = json.dumps(["chunk/v2", doc, version, heading, left, right], ensure_ascii=False)
            cid = hashlib.sha256(identity.encode()).hexdigest()
            m = _EVIDENCE_RE.search(body) or _EVIDENCE_RE.search(text[:400])
            out.append(Chunk(cid, doc, heading, body,
                             evidence=m.group(1) if m else "", source_tier=tier,
                             tier_status=tstat, evidence_eligible=_evidence_eligible(tier),
                             document_sha256=version, char_start=left, char_end=right,
                             context_sections=contexts))
    return out


def load_corpus(notes_dir: str = DEFAULT_NOTES_DIR, *, purpose="model_excerpt") -> list[Chunk]:
    """按语料注册表加载全部笔记并切块(缺省含 ht_kb/gf_kb/gf_texts/ht_digests 子库)。

    doc 字段用相对 notes_dir 的路径(如 "ht_kb/ht01.md"), 溯源可直达子目录。
    """
    all_chunks: list[Chunk] = []
    backfills = load_backfills(notes_dir)
    for path in _iter_corpus_files(notes_dir, purpose=purpose):
        rel = os.path.relpath(path, notes_dir).replace("\\", "/")
        try:
            with open(path, "rb") as f:
                raw = f.read()
            text = raw.decode("utf-8", errors="replace")
        except OSError:
            continue
        for ch in split_markdown(text, rel, backfill=backfills.get(rel),
                                 document_sha256=hashlib.sha256(raw).hexdigest()):
            all_chunks.append(ch)
    return all_chunks


# ---------------------------------------------------------------------------
# TF-IDF (字符 1-3 gram, 纯 numpy)
# ---------------------------------------------------------------------------

def _char_ngrams(text: str, low: int = 1, high: int = 3) -> list[str]:
    t = re.sub(r"\s+", "", text.lower())
    grams: list[str] = []
    for n_ in range(low, high + 1):
        grams.extend(t[i:i + n_] for i in range(len(t) - n_ + 1))
    return grams


class TfidfIndex:
    def __init__(self, chunks: list[Chunk], max_features: int = 60000):
        self.chunks = chunks
        self._build(max_features)

    # ------------------------------------------------------------------
    def _build(self, max_features: int) -> None:
        docs_grams = [_char_ngrams(c.text[:2000]) for c in self.chunks]
        df_counts: dict[str, int] = {}
        for grams in docs_grams:
            for g in set(grams):
                df_counts[g] = df_counts.get(g, 0) + 1
        N = len(docs_grams)
        # R5 修复: 保留全部 gram(含仅出现在一篇笔记的单文档专有术语), 不再用
        # df>=2 过滤——后者会把"只出现在一篇研报"的专有名词整体丢弃, 导致该方向
        # 无法被召回(检索缺陷)。当 gram 总数超过 max_features 时按文档频率**降序**
        # 截断(高频信号词优先保留); 升序截断会丢信号词(旧 bug, 已修)。
        items = sorted(df_counts.items(), key=lambda kv: kv[1], reverse=True)
        if max_features and len(items) > max_features:
            items = items[:max_features]
        vocab_items = items
        self.vocab = {g: i for i, (g, _) in enumerate(vocab_items)}
        self.idf = np.zeros(len(self.vocab), dtype=np.float32)
        for g, i in self.vocab.items():
            self.idf[i] = np.log((1.0 + N) / (1.0 + df_counts[g])) + 1.0

        # R16 优化: 稀疏行存储(list[dict col→val])替代稠密矩阵——
        # 语料从26文档扩到注册表全量子库(数千chunk)后, 稠密 float32 矩阵会到
        # 数百MB; 稀疏行按行累加打分, 内存 O(非零项), 查询仍为毫秒级。
        self._rows: list[dict[int, float]] = []
        for grams in docs_grams:
            tf: dict[str, int] = {}
            for g in grams:
                j = self.vocab.get(g)
                if j is not None:
                    tf[g] = tf.get(g, 0) + 1
            norm = float(np.sqrt(sum(v * v for v in tf.values()))) or 1.0
            row: dict[int, float] = {}
            for g, cnt in tf.items():
                row[self.vocab[g]] = (1.0 + np.log(cnt)) / norm * self._idf_of(g)
            self._rows.append(row)

    def _idf_of(self, g: str) -> float:
        return float(self.idf[self.vocab[g]])

    # ------------------------------------------------------------------
    def rank_all(self, query: str) -> list[tuple[Chunk, float]]:
        """按分数降序返回全部候选，不做阈值过滤。

        供 rag_evidence 的统一策略门控使用：门控需要看到候选的相对位置
        和分数分布，再决定强证据/弱线索/拒绝，而不是先被一个绝对分数截断。
        """
        q_tf: dict[str, int] = {}
        for g in _char_ngrams(query):
            j = self.vocab.get(g)
            if j is not None:
                q_tf[g] = q_tf.get(g, 0) + 1
        if not q_tf:
            return []
        norm_q = float(np.sqrt(sum(v * v for v in q_tf.values()))) or 1.0
        q_vec: dict[int, float] = {}
        for g, cnt in q_tf.items():
            q_vec[self.vocab[g]] = (1.0 + np.log(cnt)) / norm_q * self._idf_of(g)
        scores = np.zeros(len(self._rows), dtype=np.float32)
        for r, row in enumerate(self._rows):
            s = 0.0
            for j, w in q_vec.items():
                rv = row.get(j)
                if rv is not None:
                    s += rv * w
            scores[r] = s
        order = np.argsort(-scores)
        return [(self.chunks[int(i)], round(float(scores[i]), 4)) for i in order]

    def search(self, query: str, top_k: int = 5,
               min_score: float | None = None,
               rel_floor: float | None = None) -> list[tuple[Chunk, float]]:
        """检索 top-k 命中。默认走统一策略门控，显式阈值则保持旧语义。

        不传 `min_score`/`rel_floor` 时，使用 `rag_policy.RetrievalPolicy`：
        按查询语种选择分数尺度，并要求词面重叠或逐字跨度，避免随语料扩容
        漂移的绝对阈值（语料 6451→8475 chunks 后，旧 1.5 已挡不住垃圾探针
        1.81）。传入任一阈值时，仍按旧的绝对/相对阈值执行，兼容既有调用。
        """
        if min_score is None and rel_floor is None:
            from .rag_policy import DEFAULT_POLICY
            hits = []
            for chunk, sc in self.rank_all(query):
                if DEFAULT_POLICY.accepts(query, chunk.text, sc):
                    hits.append((chunk, sc))
                    if len(hits) >= top_k:
                        break
            return hits
        ranked = self.rank_all(query)
        if not ranked:
            return []
        top = ranked[0][1]
        hits = []
        for chunk, sc in ranked[:top_k]:
            if sc >= (min_score if min_score is not None else 0.0) and sc >= top * (rel_floor if rel_floor is not None else 0.0):
                hits.append((chunk, sc))
        return hits


# ---------------------------------------------------------------------------
# 知识库摘要组装 —— 接入 HypothesisAgent.kb_digest
# ---------------------------------------------------------------------------

def build_kb_digest(query: str, notes_dir: str = DEFAULT_NOTES_DIR,
                    index: TfidfIndex | None = None, top_k: int = 4,
                    per_chunk_chars: int = 260) -> tuple[str, list[str]]:
    """兼容二元返回值 (digest_text, retrieved_docs)，检索不代表实际引用。

    所有摘要经 rag_evidence 的探索权限与范围完整性标注；来源分级与逐条
    主张核验保持分离。需要结构化溯源的调用方直接用 build_evidence_packet。
    """
    from .rag_evidence import build_evidence_packet, get_index, render_packet
    idx = index if index is not None else get_index(notes_dir, literature_only=False)
    packet = build_evidence_packet(query, idx, top_k=top_k,
                                   per_chunk_chars=per_chunk_chars,
                                   fusion=True)
    return render_packet(packet, notes_dir=getattr(idx, "notes_dir", None)), [e["doc"] for e in packet["entries"] if e.get("permissions",{}).get("model_excerpt",True)]
