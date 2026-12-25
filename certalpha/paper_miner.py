"""论文/研报 → 因子提取 → RAG 摄入流水线 (RD-Agent fin_factor_report 思想轻量落地).

流水线: crawl(arXiv/本地PDF/zip) → parse(文本提取) → extract(LLM/规则提因子)
        → validate(白名单校验) → ingest(写笔记+注册kb_corpus.json)

设计对齐:
  RD-Agent: 读材料 → 提取公式/特征 → 实现为可运行代码 → 回测迭代
  本项目:   PDF/文本 → 因子假设(expression白名单内) → 编译校验 → 入知识库 → 供RAG引用

诚实边界:
  * LLM 提取缺省时使用规则提取器(正则匹配因子关键词), 不编造假设
  * arXiv 联网失败返回空列表, 不阻断本地流程
  * 表达式编译失败/白名单外 → 记录 error 但不抛弃全文(留待人工修正)
  * 所有数字来自原文段落引用, 禁止 LLM 编造数字
  * 复审(2026-10-10)升级: 每个 PROPOSE 候选必须过 hypothesis_evidence_gate
    (H1-H12) + 独立方审稿; 证据不足输出 NO_HYPOTHESIS 而非凑公式 (§二/§四/§八)
  * 来源分级为启发映射 (arXiv=S3, 本地文本=S4), 人工可覆盖 ef.source_tier
"""
from __future__ import annotations

import json
import hashlib
import os
import re
import time
import urllib.request
import urllib.error
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ._paths import NOTES_DIR as DEFAULT_NOTES_DIR
from . import response_style

# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class DocMeta:
    """归一化文档元数据。"""
    title: str = ""
    authors: list[str] = field(default_factory=list)
    source: str = ""           # arxiv / local_pdf / zip
    source_url: str = ""       # arXiv ID 或本地路径
    source_id: str = ""        # provider identity (arxiv:/openalex:/local:)
    paper_id: str = ""         # authority identity: pdf:<full SHA256>
    abstract: str = ""
    published: str = ""
    fulltext: str = ""         # PDF 提取的正文文本(≤50K)
    pdf_name: str = ""         # 保存于 rag_pdfs/ 下的原件文件名(不破坏原结构)
    pdf_sha256: str = ""       # 原件逐字节 SHA256（下载/复制后重算）
    pdf_bytes: int = 0          # 原件字节数
    pdf_verified: bool = False  # magic、大小与落盘后哈希均通过
    page_store_name: str = ""  # 页级文本侧车(JSON, 与 PDF SHA 绑定)
    page_store_sha256: str = ""
    method_spec_name: str = ""  # 结构化论文方法规格(JSON, 与 PDF SHA 绑定)
    method_spec_sha256: str = ""
    method_spec_status: str = ""


def _bind_pdf_identity(doc: DocMeta) -> str:
    """Bind the evidence identity to the verified PDF bytes.

    Provider IDs are discovery metadata and remain in ``source_id``.  Every
    quote, method-spec, and claim join uses the immutable full-PDF digest.
    """
    sha = str(doc.pdf_sha256 or "").lower()
    if (not doc.pdf_verified or len(sha) != 64
            or any(ch not in "0123456789abcdef" for ch in sha)):
        raise ValueError("verified full PDF SHA256 is required")
    doc.pdf_sha256 = sha
    doc.paper_id = f"pdf:{sha}"
    return doc.paper_id


@dataclass
class ExtractedFactor:
    """从文档中提取的因子假设。"""
    hypothesis: str = ""
    expression: str = ""
    economic_rationale: str = ""
    params: dict = field(default_factory=dict)
    source_citation: str = ""  # 原文段落引用(LLM 提取时要求逐字输出)
    doc_title: str = ""
    doc_source: str = ""
    # ── 复审§二 假设卡扩展 (全默认值; 封存测试 keyword 构造不受影响) ──
    decision: str = "PROPOSE"          # PROPOSE | NO_HYPOTHESIS
    hypothesis_id: str = ""
    source_tier: str = ""              # S1..S5 (§六)
    claim_type: str = ""               # empirical_finding|design|author_conjecture|...
    evidence_strength: str = ""        # direct|indirect|review_only
    market: str = ""
    frequency: str = ""
    sample_period: str = ""
    population: str = ""              # 股票池 (evidence_scope.population)
    quote_page: int | None = None
    quote_section: str = ""
    limitations: list = field(default_factory=list)
    mechanism_type: str = ""
    mechanism_statement: str = ""
    causal_chain: list = field(default_factory=list)
    alternative_explanations: list = field(default_factory=list)
    field_mapping: list = field(default_factory=list)
    expected_sign: str = ""
    holding_horizon: str = ""
    primary_prediction: str = ""
    must_fail_if: list = field(default_factory=list)
    known_confounds: list = field(default_factory=list)
    market_transfer_risk: str = ""
    paper_fact: str = ""               # [论文事实] 标签区 (§七)
    model_inference: str = ""          # [模型推断] 标签区
    transfer_risk: str = ""            # [迁移风险] 标签区
    formula_alignment: dict = field(default_factory=dict)
    formula_alignment_check: dict = field(default_factory=dict)
    # ── 闸门回写 ──
    adversarial_review: str = ""       # "" | pass | downgrade
    quote_verify: str = ""
    evidence_status: str = ""
    theory_tier: str = ""
    mine_eligible: bool = False
    gate_failed: list = field(default_factory=list)
    validation_error: str = ""  # 空 = 通过


# ---------------------------------------------------------------------------
# 1. 爬取 (Crawl)
# ---------------------------------------------------------------------------

_ARXIV_API = "http://export.arxiv.org/api/query"
_ARXIV_CATEGORIES = ("q-fin.PM", "q-fin.GN", "q-fin.ST", "q-fin.CP",
                     "stat.ML", "cs.LG", "cs.AI")

# PDF 原件库(不破坏文章原有结构, 前端直接渲染)
PDF_DIR_NAME = "rag_pdfs"
MAX_PDF_BYTES = 60 * 1024 * 1024


def pdf_dir(notes_dir: str = DEFAULT_NOTES_DIR) -> str:
    root = os.path.join(notes_dir, PDF_DIR_NAME)
    if os.name != "nt":
        return root
    # A verified PDF can fit under MAX_PATH while its .method_spec.json
    # sidecar does not. Use one extended directory for writes and reloads,
    # keeping the same file names and full digest checks in every workflow.
    absolute = os.path.abspath(root)
    if len(absolute.encode("utf-16-le", "surrogatepass")) // 2 < 165 or absolute.startswith(("\\\\?\\", "\\\\.\\")):
        return root
    if absolute.startswith("\\\\"):
        return "\\\\?\\UNC\\" + absolute[2:]
    return "\\\\?\\" + absolute


def _safe_pdf_name(title: str, date_str: str = "") -> str:
    """标题 → 安全文件名(保留中文/字母数字, 其余转下划线)。"""
    safe = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff\-]", "_", title)[:60]
    return f"{date_str}_{safe}.pdf" if date_str else f"{safe}.pdf"


def _verify_pdf_file(path: str) -> tuple[str, int]:
    """校验本地文件确为 PDF，并返回 (sha256, bytes)。"""
    size = os.path.getsize(path)
    if size < 1000 or size > MAX_PDF_BYTES:
        raise ValueError(f"PDF 大小不合法: {size} bytes")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if f.read(5) != b"%PDF-":
            raise ValueError("文件头不是 %PDF-")
        f.seek(0)
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest(), size


def ensure_pdf_page_store(doc: DocMeta,
                          notes_dir: str = DEFAULT_NOTES_DIR, *,
                          strict: bool = False) -> str:
    """Create/read a page-level text sidecar for exact quote verification."""
    if not doc.pdf_verified or not doc.pdf_name:
        if strict:
            raise ValueError("PDF 未完成逐字节校验")
        return ""
    from .knowledge_model import read_pdf_page_store, write_pdf_page_store
    pdf_path = Path(pdf_dir(notes_dir)) / doc.pdf_name
    sidecar = Path(str(pdf_path) + ".pages.json")
    try:
        if sidecar.is_file():
            payload = read_pdf_page_store(sidecar)
            if payload["pdf_sha256"] != doc.pdf_sha256:
                raise ValueError("页级侧车与当前 PDF SHA 不一致")
        else:
            payload = write_pdf_page_store(pdf_path, sidecar)
        doc.page_store_name = sidecar.name
        doc.page_store_sha256 = hashlib.sha256(sidecar.read_bytes()).hexdigest()
        return sidecar.name
    except Exception:
        doc.page_store_name = ""
        doc.page_store_sha256 = ""
        if strict:
            raise
        return ""


def ensure_paper_method_spec(doc: DocMeta,
                             notes_dir: str = DEFAULT_NOTES_DIR, *,
                             strict: bool = False) -> str:
    """Generate and verify the auditable structured method specification.

    This is a PENDING machine extraction, not a claim that the paper has been
    fully understood.  Missing fields remain NOT_STATED until a reviewer
    approves a hash-bound specification.
    """
    if not doc.page_store_name or not doc.pdf_verified:
        if strict:
            raise ValueError("生成方法规格前必须有已校验 PDF 与页级侧车")
        return ""
    from .paper_method_spec import (read_paper_method_spec,
                                    validate_paper_method_spec,
                                    write_paper_method_spec)
    root = Path(pdf_dir(notes_dir))
    page_store = root / doc.page_store_name
    out = root / f"{doc.pdf_name}.method_spec.json"
    try:
        authoritative_id = _bind_pdf_identity(doc)
        if out.is_file():
            spec = read_paper_method_spec(out)
        else:
            spec = write_paper_method_spec(
                page_store, out, title=doc.title,
                paper_id=authoritative_id)
        report = validate_paper_method_spec(spec, page_store=page_store)
        if not report["ok"]:
            # A stale/tampered cache is never trusted. Rebuild once from the
            # current verified PDF and verify the replacement.
            spec = write_paper_method_spec(
                page_store, out, title=doc.title,
                paper_id=authoritative_id)
            report = validate_paper_method_spec(spec, page_store=page_store)
        if not report["ok"]:
            raise ValueError(f"方法规格验证失败: {report['errors']}")
        doc.method_spec_name = out.name
        doc.method_spec_sha256 = hashlib.sha256(out.read_bytes()).hexdigest()
        doc.method_spec_status = (
            f"{report['extraction_status']}/{report['human_review_status']}")
        return out.name
    except Exception:
        doc.method_spec_name = ""
        doc.method_spec_sha256 = ""
        doc.method_spec_status = ""
        if strict:
            raise
        return ""


def save_pdf_original(doc: DocMeta, notes_dir: str = DEFAULT_NOTES_DIR,
                      *, strict: bool = False, content_addressed: bool = False) -> str:
    """把 PDF 原件保存到 rag_pdfs/ 并返回文件名。

    arXiv: 从 source_url 推导 pdf 链接下载; local_pdf: 直接复制。
    幂等: 同名文件已存在时重新校验 magic/大小/SHA256，不盲信旧文件。
    strict=True 时失败抛错，供对话论文门禁使用；批量任务默认保留旧的容错行为。
    """
    import shutil
    os.makedirs(pdf_dir(notes_dir), exist_ok=True)
    date_str = doc.published[:10] if doc.published else ""
    # Chat passes a checked temporary file. Two different articles can have the
    # same first 60 sanitized title characters; only identical bytes may share it.
    if content_addressed:
        if doc.source != "local_pdf":
            raise ValueError("按内容保存需要已下载的本地 PDF")
        digest, _ = _verify_pdf_file(doc.source_url)
        # Workflow directories can be long on Windows. Check the full hash on reuse.
        fname = "chat_" + digest[:32] + ".pdf"
    else:
        fname = _safe_pdf_name(doc.title, date_str)
    dest = os.path.join(pdf_dir(notes_dir), fname)

    if os.path.exists(dest):
        try:
            sha, nbytes = _verify_pdf_file(dest)
            if content_addressed and (sha != digest or os.path.islink(dest)):
                raise ValueError("同名缓存的 PDF 身份不符")
            doc.pdf_name = fname
            doc.pdf_sha256 = sha
            doc.pdf_bytes = nbytes
            doc.pdf_verified = True
            _bind_pdf_identity(doc)
            return fname
        except Exception:
            if content_addressed:
                raise
            # 旧文件损坏/伪 PDF，重新抓取，不能因“文件存在”误判成功。
            try:
                os.remove(dest)
            except OSError:
                pass

    try:
        if doc.source == "arxiv" and doc.source_url:
            m = re.search(r"(\d+\.\d+)", doc.source_url)
            if not m:
                return ""
            pdf_url = f"https://arxiv.org/pdf/{m.group(1)}"
            req = urllib.request.Request(
                pdf_url, headers={"User-Agent": "certalpha/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read(MAX_PDF_BYTES + 1)
            if len(data) < 1000 or len(data) > MAX_PDF_BYTES or data[:5] != b"%PDF-":
                print(f"[paper_miner] arXiv PDF 下载无效({len(data)} bytes), 跳过")
                raise ValueError(f"下载内容不是合规 PDF: {len(data)} bytes")
            tmp = dest + ".tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dest)
            sha, nbytes = _verify_pdf_file(dest)
            doc.pdf_name = fname
            doc.pdf_sha256 = sha
            doc.pdf_bytes = nbytes
            doc.pdf_verified = True
            _bind_pdf_identity(doc)
            print(f"[paper_miner] PDF 原件已下载: {fname} ({len(data)//1024}KB)")
            return fname
        elif doc.source == "local_pdf" and doc.source_url:
            if os.path.isfile(doc.source_url):
                shutil.copy2(doc.source_url, dest)
                sha, nbytes = _verify_pdf_file(dest)
                if content_addressed and sha != digest:
                    raise ValueError("复制期间 PDF 身份发生变化")
                doc.pdf_name = fname
                doc.pdf_sha256 = sha
                doc.pdf_bytes = nbytes
                doc.pdf_verified = True
                _bind_pdf_identity(doc)
                print(f"[paper_miner] PDF 原件已复制: {fname}")
                return fname
    except Exception as e:  # noqa: BLE001
        print(f"[paper_miner] PDF 原件保存失败({doc.title[:30]}): {e}")
        try:
            if os.path.exists(dest):
                os.remove(dest)
        except OSError:
            pass
        if strict:
            raise
    return ""


def crawl_arxiv(query: str, max_results: int = 5,
                categories: tuple[str, ...] = _ARXIV_CATEGORIES,
                proxy: Optional[str] = None) -> list[DocMeta]:
    """arXiv API 搜索论文(免费, 无需 key)。

    搜索词 = query + 限定分类。返回 DocMeta 列表(不含 fulltext, 需 parse_arxiv_pdf)。
    联网失败返回空列表。
    """
    cat_q = " OR ".join(f"cat:{c}" for c in categories)
    full_q = urllib.parse.quote(f"({query}) AND ({cat_q})")
    url = f"{_ARXIV_API}?search_query={full_q}&max_results={max_results}&sortBy=relevance"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "certalpha/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read().decode("utf-8", errors="replace")
        return _parse_arxiv_atom(body)
    except Exception as e:  # noqa: BLE001
        print(f"[paper_miner] arXiv API 调用失败: {e}")
        return []


def _parse_arxiv_atom(xml: str) -> list[DocMeta]:
    """纯文本解析 arXiv Atom XML (stdlib 无 xml.etree 依赖, 用正则)。"""
    docs = []
    for entry in xml.split("<entry>")[1:]:
        def _extract(tag: str) -> str:
            m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", entry, re.DOTALL)
            return m.group(1).strip() if m else ""
        title = re.sub(r"\s+", " ", _extract("title"))
        abstract = re.sub(r"\s+", " ", _extract("summary"))
        published = _extract("published")[:10]
        # 作者
        authors = re.findall(r"<name>(.*?)</name>", entry)
        # arXiv ID
        aid = ""
        m_id = re.search(r'<id[^>]*>.*?(?:arxiv\.org/abs/|arxiv\.org/)(\d+\.\d+)', entry)
        if m_id:
            aid = m_id.group(1)
        docs.append(DocMeta(
            title=title, authors=authors, source="arxiv",
            source_url=f"https://arxiv.org/abs/{aid}" if aid else "",
            source_id=f"arxiv:{aid}" if aid else "",
            abstract=abstract, published=published,
        ))
    return docs


def crawl_local(path: str) -> list[DocMeta]:
    """扫描本地 PDF/文本/md 文件, 返回 DocMeta 列表(含 fulltext)。"""
    path = os.path.abspath(path)
    docs = []
    if os.path.isfile(path):
        _crawl_one_file(path, docs)
    elif os.path.isdir(path):
        for root, _, files in os.walk(path):
            for f in sorted(files):
                _crawl_one_file(os.path.join(root, f), docs)
    return docs


def _crawl_one_file(filepath: str, out: list[DocMeta]):
    ext = os.path.splitext(filepath)[1].lower()
    if ext in (".pdf",):
        text = _extract_pdf_text(filepath)
        if text:
            out.append(DocMeta(
                title=os.path.basename(filepath),
                source="local_pdf", source_url=filepath,
                source_id=f"local:{os.path.abspath(filepath)}",
                fulltext=text[:50000],
            ))
    elif ext in (".txt", ".md"):
        try:
            with open(filepath, encoding="utf-8", errors="replace") as f:
                text = f.read()
            out.append(DocMeta(
                title=os.path.basename(filepath),
                source="local_text", source_url=filepath,
                source_id=f"local:{os.path.abspath(filepath)}",
                fulltext=text[:50000],
            ))
        except OSError:
            pass


def _extract_pdf_text(path: str) -> str:
    """用 pymupdf 提取 PDF 文本; 直接 import (venv 已装) + subprocess 回退。"""
    import subprocess
    import sys

    # 优先级 1: 直接 import (venv 已装 pymupdf 时最快, 无路径转义问题)
    try:
        import pymupdf
        doc = pymupdf.open(path)  # noqa: F821
        text = "".join(p.get_text() for p in doc)
        doc.close()
        if text.strip():
            return text[:50000]
    except Exception:
        pass

    # 优先级 2: subprocess 回退(跨解释器兼容)
    # 注意: 复合语句(try/for)必须用真实换行拼接, 单行 ';' 拼接是 SyntaxError
    _PDF_SCRIPT = "\n".join([
        "try:",
        "    import pymupdf",
        f"    doc = pymupdf.open(r'{path}')",
        "    for p in doc:",
        "        print(p.get_text(), end='')",
        "except Exception:",
        "    pass",
    ])
    for attempt in (
        [sys.executable, "-c", _PDF_SCRIPT],
        ["uv", "run", "--with", "pymupdf", "python", "-c", _PDF_SCRIPT],
    ):
        try:
            r = subprocess.run(attempt, capture_output=True, text=True,
                               timeout=60)
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip()[:50000]
        except Exception:
            continue
    return ""


# ---------------------------------------------------------------------------
# 2. 提取 (Extract) — LLM 优先 + 规则保底
# ---------------------------------------------------------------------------

# 白名单算子(与 orchestrator 保持一致)
_OPERATOR_WHITELIST = {'abs', 'corr', 'delay', 'ema', 'idx_max', 'idx_min',
                       'rank', 'resi', 'rsquare', 'sign', 'slp', 'ts_count',
                       'ts_delta', 'ts_max', 'ts_mean', 'ts_min', 'ts_quantile',
                       'ts_rank', 'ts_std', 'ts_sum', 'wma'}

# 规则提取: 匹配常见因子描述模式(中英双语)
_FACTOR_PATTERNS = [
    (r"(?:因子|指标|alpha)[：:]\s*(.+?)(?:。|；|\n)", "全文"),
    (r"(?:构建|构造|定义)\s*(?:因子|指标|变量)[：:]\s*(.+?)(?:。|；|\n)", "构建"),
    (r"(?:公式|计算)[：:]\s*(.+?)(?:。|；|\n)", "公式"),
    (r"(?:IC|RankIC|收益率)[：:]\s*([\d.]+)", "指标"),
    # 英文模式(arXiv 论文)
    (r"(?:we (?:propose|introduce|develop|construct)\s+(?:a|an|the)?)\s*([\w\s-]{3,60}?(?:factor|indicator|signal|alpha|measure|index))", "EN-factor"),
    (r"([A-Z][\w\s-]{3,50}?(?:factor|anomaly|signal))\s+(?:is|are|shows|exhibits|has|have)", "EN-factor"),
]

_EXTRACT_SYSTEM_PROMPT = """你是一个量化因子挖掘专家。从以下论文/研报文本中提取候选因子假设 (证据闸门口径 v2)。

每行输出一个 JSON 对象, 只允许两种 decision:

(1) 证据不足 / 无法把论文变量无歧义映射到当前字段时, 必须输出 (禁止凑公式):
{"decision": "NO_HYPOTHESIS", "reason": "缺少直接原文证据, 或无法将论文变量无歧义映射到当前数据字段"}

(2) 证据充分时输出 PROPOSE 假设卡:
{"decision": "PROPOSE", "hypothesis": "一句话假设", "hypothesis_id": "HYP-文本前8字",
 "economic_mechanism": {"mechanism_type": "underreaction|overreaction|liquidity|risk_compensation|limits_to_arbitrage|information_diffusion|behavioral|microstructure",
   "mechanism_statement": "机制陈述", "causal_chain": ["可观察状态", "行为或摩擦", "价格含义", "可检验预测"],
   "alternative_explanations": ["竞争解释1", "竞争解释2"]},
 "quote": "从原文逐字摘出的连续片段(≤200字, 必须能在原文中连续找到)",
 "quote_context": {"page": 页码数字或null, "section": "章节名"},
 "claim_type": "empirical_finding|design|author_conjecture|review_secondhand",
 "evidence_strength": "direct|indirect|review_only",
 "evidence_scope": {"market": "如 US equities", "frequency": "daily|weekly", "sample_period": "2000-2020", "population": "股票池, 如 CSI300 constituents / all A-shares", "limitations": ["限制1", "限制2"]},
 "field_mapping": [{"paper_variable": "论文变量", "project_field": "close|high|low|volume|amount", "transformation": "如 volume/ts_mean(volume,20)", "availability": "t时点可得"}],
 "factor_spec": {"expression": "白名单算子的 pandas 表达式", "expected_sign": "positive|negative", "holding_horizon": "如 5 trading days"},
 "falsification": {"primary_prediction": "主预测(分组收益或 RankIC 方向)", "must_fail_if": ["反证条件1", "反证条件2"]},
 "risk_and_scope": {"market_transfer_risk": "high|medium|low", "known_confounds": ["size", "industry"]},
 "labels": {"paper_fact": "[论文事实] 只写被 quote 直接支持的内容", "model_inference": "[模型推断] 变量映射与公式设计, 标为推断", "transfer_risk": "[迁移风险] 论文未验证的市场/制度差异"}}

白名单算子: abs, corr, delay, ema, idx_max, idx_min, rank, resi, rsquare, sign, slp, ts_count, ts_delta, ts_max, ts_mean, ts_min, ts_quantile, ts_rank, ts_std, ts_sum, wma
变量: close, high, low, volume, amount

约束:
1. 无明确因子假设 → 输出 NO_HYPOTHESIS, 不要输出平庸公式 (宁可 NO_HYPOTHESIS)
2. 所有数字/公式必须来自原文, 禁止编造; quote 必须逐字 (大小写标点同原文)
3. 每条候选必须有: ≥1 主预测, ≥2 反证条件, ≥1 竞争解释, ≥1 混杂因素, ≥1 迁移风险
4. [论文事实] 与 [模型推断] 分区书写, 推断不得伪装成论文结论
   每个 PROPOSE 另附 formula_alignment 三层对象：
   paper_support: [{evidence_id: 留空由原文定位后绑定, market, sample_period, population,
     frequency: daily|weekly|monthly|quarterly, temporal_scales: [如 20d、1q], mechanism, signal_scope: time_series|cross_sectional|hybrid,
     variables: [{name, definition, kind: price|volume|fundamental|other}]}]。
   transfer_inference: {target_market, rationale, different_conditions: [条件差异],
     changes: [{rule_id, reason}]}。变化标识包括 R01_TSMOM_TO_CROSS_SECTION、MARKET_TRANSFER、
     FREQUENCY_CHANGE、FUNDAMENTAL_TO_MARKET_PROXY、VARIABLE_PROXY_SUBSTITUTION；
   field_mapping.paper_variable 必须对应原文 variables 中的 name；显式记录改造，不能声称原文验证过改造公式。
   implementation: {expression, fields: [实际字段], frequency, signal_scope,
     sorting: none|time_series|cross_sectional|cross_sectional_and_time_series,
     windows: [{operator, bars}], timing: {decision_at: before_open|after_close, execution_lag_bars: 整数}}。
   field_mapping 每字段补充 availability_phase: open|close|publication、lag_bars: 非负整数；
   公告字段补充 point_in_time: true/false。未知信息不得编造或自动填 true。
   rank 是同日横截面排序，ts_rank 是单股票历史排序；窗口以输入频率的 bar 计。
   三层字段只是待复核声明；禁止自行填写人工批准、语义已验证或类似保证。
5. expression 必须在白名单内, 否则该条无效
6. 每行一个 JSON 对象, 多行 = 多条决策 (因子或 NO_HYPOTHESIS)"""


def extract_factors_from_doc(doc: DocMeta,
                             llm_client: Optional['OpenAICompatClient'] = None,
                             max_chars: int = 15000) -> list[ExtractedFactor]:
    """从文档中提取因子假设。

    优先 LLM 提取; 无 LLM client 时用规则提取(正则匹配因子关键词)。
    """
    text = doc.fulltext or doc.abstract
    if not text:
        return []
    text = text[:max_chars]
    if llm_client is not None:
        try:
            return _extract_via_llm(text, doc, llm_client)
        except Exception as e:  # noqa: BLE001
            if getattr(llm_client, 'task', None):
                raise
            print(f"[paper_miner] LLM 提取失败, 降级规则提取: {e}")
    return _extract_via_rules(text, doc)


def _extract_via_llm(text: str, doc: DocMeta,
                     client: 'OpenAICompatClient') -> list[ExtractedFactor]:
    """LLM 提取因子假设。"""
    user = f"文档标题: {doc.title}\n作者: {', '.join(doc.authors[:3])}\n来源: {doc.source_url}\n\n文本:\n{text[:12000]}\n\n提取因子:"
    raw = client.chat(_EXTRACT_SYSTEM_PROMPT + response_style.PAPER_FIELDS, user)
    factors = []
    skipped_nh = 0
    for line in raw.strip().split("\n"):
        line = line.strip()
        if not line or line.startswith("```") or line in ("[]",):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            # 尝试 JSON 行内提取
            m = re.search(r'\{.*\}', line, re.DOTALL)
            if not m:
                continue
            try:
                d = json.loads(m.group())
            except json.JSONDecodeError:
                continue
        decision = str(d.get("decision", "PROPOSE")).strip().upper()
        if decision == "NO_HYPOTHESIS":
            skipped_nh += 1
            print(f"[paper_miner] NO_HYPOTHESIS (按合同拒绝): "
                  f"{str(d.get('reason', ''))[:70]}")
            continue
        fs = d.get("factor_spec") or {}
        em = d.get("economic_mechanism") or {}
        es = d.get("evidence_scope") or {}
        rns = d.get("risk_and_scope") or {}
        fz = d.get("falsification") or {}
        qc = d.get("quote_context") or {}
        labels = d.get("labels") or {}
        ef = ExtractedFactor(
            hypothesis=d.get("hypothesis", ""),
            expression=fs.get("expression") or d.get("expression", ""),
            economic_rationale=em.get("mechanism_statement")
                               or d.get("economic_rationale", ""),
            params=d.get("params", {}),
            source_citation=d.get("quote") or d.get("source_citation", ""),
            doc_title=doc.title,
            doc_source=doc.source_url or doc.source,
            decision=decision,
            hypothesis_id=str(d.get("hypothesis_id", "")),
            claim_type=str(d.get("claim_type", "")),
            evidence_strength=str(d.get("evidence_strength", "")),
            market=str(es.get("market", "")),
            frequency=str(es.get("frequency", "")),
            sample_period=str(es.get("sample_period", "")),
            population=str(es.get("population", "")),
            limitations=[str(x) for x in (es.get("limitations") or [])],
            quote_page=(qc.get("page") if isinstance(qc.get("page"), int) else None),
            quote_section=str(qc.get("section", "")),
            mechanism_type=str(em.get("mechanism_type", "")),
            mechanism_statement=str(em.get("mechanism_statement", "")),
            causal_chain=[str(x) for x in (em.get("causal_chain") or [])],
            alternative_explanations=[str(x)
                                      for x in (em.get("alternative_explanations") or [])],
            field_mapping=[x for x in (d.get("field_mapping") or [])
                           if isinstance(x, dict)],
            expected_sign=str(fs.get("expected_sign", "") or d.get("direction", "")),
            holding_horizon=str(fs.get("holding_horizon", "")),
            primary_prediction=str(fz.get("primary_prediction", "")),
            must_fail_if=[str(x) for x in (fz.get("must_fail_if") or [])],
            known_confounds=[str(x) for x in (rns.get("known_confounds") or [])],
            market_transfer_risk=str(rns.get("market_transfer_risk", "")),
            paper_fact=str(labels.get("paper_fact", "")),
            model_inference=str(labels.get("model_inference", "")),
            transfer_risk=str(labels.get("transfer_risk", "")),
            formula_alignment=d.get('formula_alignment') if isinstance(d.get('formula_alignment'),dict) else {},
        )
        ef.validation_error = validate_expression(ef.expression)
        factors.append(ef)
    if skipped_nh:
        print(f"[paper_miner] NO_HYPOTHESIS 合计 {skipped_nh} 条 "
              f"(证据不足, 拒绝凑公式)")
    return factors


def _extract_via_rules(text: str, doc: DocMeta) -> list[ExtractedFactor]:
    """规则提取: 匹配因子关键词 + 提取数值指标。"""
    factors = []
    seen = set()
    for pattern, kind in _FACTOR_PATTERNS:
        for m in re.finditer(pattern, text):
            key = m.group(1).strip()[:60]
            if key in seen or len(key) < 4:
                continue
            seen.add(key)
            ef = ExtractedFactor(
                hypothesis=f"从研报中提取的{kind}描述: {key}",
                expression="",
                economic_rationale=f"从{doc.title}中提取(规则提取器, 非LLM)",
                source_citation=key,
                doc_title=doc.title,
                doc_source=doc.source_url or doc.source,
                validation_error="规则提取: 表达式为空, 需人工验证",
            )
            factors.append(ef)
    return factors


# ---------------------------------------------------------------------------
# 3. 验证 (Validate)
# ---------------------------------------------------------------------------

def validate_expression(expr: str) -> str:
    """校验表达式是否在白名单内 + 可编译。返回空=通过, 非空=错误信息。"""
    if not expr or not expr.strip():
        return "表达式为空"
    # 白名单校验
    calls = re.findall(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', expr)
    for c in calls:
        if c not in _OPERATOR_WHITELIST and c not in ("ts_rank", "ts_rank_panel"):
            return f"白名单外函数: {c}"
    # 编译校验(通过 compile_expression)
    try:
        from .orchestrator import compile_expression
        from .spec import FactorSpec
        spec = FactorSpec(factor_id="validate", hypothesis="v",
                          economic_rationale="v", expression=expr)
        compile_expression(spec, None)
    except Exception as e:  # noqa: BLE001
        return f"编译失败: {e}"
    return ""


# ---------------------------------------------------------------------------
# 4. 摄入 (Ingest) — 写笔记 + 注册 kb_corpus.json
# ---------------------------------------------------------------------------

def ingest_factors(factors: list[ExtractedFactor],
                   doc: DocMeta,
                   notes_dir: str = DEFAULT_NOTES_DIR) -> list[str]:
    """将提取的因子写入知识库笔记, 更新 kb_corpus.json。返回写入的文件路径列表。"""
    written = []
    if not factors:
        return written
    if doc.pdf_verified:
        _bind_pdf_identity(doc)
        if not doc.method_spec_name or not doc.method_spec_sha256:
            raise ValueError(
                "verified paper cannot enter RAG without a valid method spec")

    # 生成笔记文件名
    safe_title = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff\-]", "_", doc.title)[:40]
    date_str = doc.published[:10] if doc.published else time.strftime("%Y-%m-%d")
    note_path = os.path.join(notes_dir, f"papermine_{date_str}_{safe_title}.md")

    # 生成笔记内容
    lines = [
        f"# 自动提取: {doc.title}",
        f"",
        f"- **来源**: {doc.source} — {doc.source_url}",
        f"- **Source ID**: {doc.source_id}",
        f"- **Paper ID**: {doc.paper_id}",
        f"- **作者**: {', '.join(doc.authors[:3])}",
        f"- **日期**: {doc.published}",
        f"- **提取时间**: {time.strftime('%Y-%m-%d %H:%M')}",
        f"- **提取器**: LLM+规则混合",
        f"- **PDF**: {doc.pdf_name}",
        f"- **PDF状态**: {'verified_local' if doc.pdf_verified else 'missing_or_unverified'}",
        f"- **PDF SHA256**: {doc.pdf_sha256}",
        f"- **PDF字节数**: {doc.pdf_bytes}",
        f"- **PDF文本字符数**: {len(doc.fulltext or '')}",
        f"- **页级原文侧车**: {doc.page_store_name}",
        f"- **页级侧车 SHA256**: {doc.page_store_sha256}",
        f"- **论文方法规格**: {doc.method_spec_name}",
        f"- **方法规格 SHA256**: {doc.method_spec_sha256}",
        f"- **方法规格状态**: {doc.method_spec_status or 'missing'}",
        f"",
        f"## 摘要",
        f"",
        doc.abstract[:2000] if doc.abstract else "(无摘要)",
        f"",
        f"## 提取的因子",
        f"",
    ]
    for i, ef in enumerate(factors, 1):
        lines.append(f"### 因子{i}: {ef.hypothesis[:80]}")
        lines.append(f"")
        lines.append(f"- **假设**: {ef.hypothesis}")
        lines.append(f"- **表达式**: `{ef.expression}`")
        lines.append(f"- **经济学逻辑**: {ef.economic_rationale}")
        lines.append(f"- **参数**: {json.dumps(ef.params, ensure_ascii=False)}")
        lines.append(f"- **原文引用**: {ef.source_citation}")
        if ef.validation_error:
            lines.append(f"- **⚠️ 验证**: {ef.validation_error}")
        else:
            lines.append(f"- **表达式语法检查**: 通过（不代表论文支持或因子有效）")
        if ef.evidence_status:
            extra = f" (未过: {','.join(ef.gate_failed)})" if ef.gate_failed else ""
            lines.append(f"- **证据状态**: {ef.evidence_status}{extra}")
        if ef.theory_tier:
            lines.append(f"- **理论等级**: {ef.theory_tier} | 引文核验: "
                         f"{ef.quote_verify or '未验'} | 反方审稿: "
                         f"{ef.adversarial_review or '未跑'} | mine_eligible: "
                         f"{ef.mine_eligible}")
        if ef.paper_fact or ef.model_inference or ef.transfer_risk:
            lines.append(f"- **[论文事实]**: {ef.paper_fact}")
            lines.append(f"- **[模型推断]**: {ef.model_inference}")
            lines.append(f"- **[迁移风险]**: {ef.transfer_risk}")
        if ef.field_mapping:
            lines.append(f"- **字段映射**: "
                         f"{json.dumps(ef.field_mapping, ensure_ascii=False)[:400]}")
        if ef.formula_alignment_check:
            alignment=ef.formula_alignment_check
            lines.append(f"- **公式结构核对**: {alignment.get('structural_status')}")
            support=alignment.get('semantic_support_status')
            support_text={'PENDING_REVIEW':'待人工或证据复核','HUMAN_REVIEWED_SUPPORT':'已有与当前公式绑定的人工复核',
                'HUMAN_REJECTED':'人工复核未通过','NEEDS_REVISION':'人工要求修改'}.get(support,'未复核')
            lines.append(f"- **论文对公式的语义支持**: {support_text}（{support}；独立于引文真实性）")
            for key,title in [('paper_support','原文支持'),('transfer_inference','迁移推断'),('implementation','实际实现')]:
                lines.extend([f'\n### {title}', '```json', json.dumps(ef.formula_alignment.get(key),ensure_ascii=False,indent=2), '```'])
            lines.extend(['\n### 公式变化与待复核项','```json',json.dumps(
                {'changes':alignment.get('changes',[]),'errors':alignment.get('errors',[])},ensure_ascii=False,indent=2),'```'])
        if ef.must_fail_if:
            lines.append(f"- **反证条件**: "
                         f"{json.dumps(ef.must_fail_if, ensure_ascii=False)[:400]}")
        lines.append(f"")

    try:
        os.makedirs(notes_dir, exist_ok=True)
        with open(note_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        written.append(note_path)
        print(f"[paper_miner] 写入笔记: {note_path}")
    except OSError as e:
        print(f"[paper_miner] 写笔记失败: {e}")
        return written

    # 注册到 kb_corpus.json
    _register_to_kb_corpus(notes_dir, os.path.basename(note_path))
    return written


def _register_to_kb_corpus(notes_dir: str, filename: str):
    """将笔记文件注册到 kb_corpus.json 的 dirs 列表中。"""
    reg_path = os.path.join(notes_dir, "kb_corpus.json")
    try:
        if os.path.exists(reg_path):
            with open(reg_path, encoding="utf-8") as f:
                reg = json.load(f)
        else:
            reg = {"dirs": [{"dir": ".", "include": ["*.md"], "exclude": []}]}
    except (json.JSONDecodeError, OSError):
        reg = {"dirs": [{"dir": ".", "include": ["*.md"], "exclude": []}]}

    # 确保顶层 *.md 已覆盖(新文件在 notes_dir 根目录, 自动被 *.md 匹配)
    # 只需确认有顶层目录条目即可
    has_root = any(e.get("dir") == "." for e in reg.get("dirs", []))
    if not has_root:
        reg.setdefault("dirs", []).append({"dir": ".", "include": ["*.md"], "exclude": []})
    try:
        with open(reg_path, "w", encoding="utf-8") as f:
            json.dump(reg, f, ensure_ascii=False, indent=2)
    except OSError as e:
        print(f"[paper_miner] 更新 kb_corpus.json 失败: {e}")


# ---------------------------------------------------------------------------
# 3b. 证据单元 + 反方审稿 + 证据闸门 (复审§一/§四/§八)
# ---------------------------------------------------------------------------

# §六 来源分级映射 (诚实边界: arXiv 未审稿=S3; 本地 PDF 无法核同行评审=S3;
# 文本抽取/网页类=S4 线索级; 未知来源 fail-closed 一律 S4, 绝不默认 S3)
SOURCE_TIER_MAP = {"arxiv": "S3", "local_pdf": "S3", "local_text": "S4"}


def tier_for_source(src: str) -> str:
    """来源标签 → S 级。未知/网页/媒体类一律 S4 (仅线索), 由闸门 H10 拦住
    其充当 direct 证据的可能; 人工可在 ef.source_tier 显式覆盖为 S1/S2。"""
    return SOURCE_TIER_MAP.get((src or "").strip().lower(), "S4")

_REVIEW_SYSTEM_PROMPT = """你是量化论文反方审稿人, 职责是否定候选假设 (独立于生成者)。
对下面候选逐行输出一个 JSON: {"verdict":"pass|downgrade","reasons":["原因1","原因2"]}
必须检查并如实回答:
1. 这是否只是 size 暴露? 2. 是否只是短期动量/反转的重写?
3. 论文是否只在另一市场/另一频率下成立? 4. 论文是否用了当前项目没有的数据(订单簿/分钟频)?
5. 公式是否真的表达了论文的变量定义? 6. 是否存在更简单的竞争性解释?
任一项无法凭候选给出可信回答 → downgrade。只输出该 JSON。"""


def build_evidence_unit(ef: ExtractedFactor, doc: DocMeta,
                        notes_dir: str = DEFAULT_NOTES_DIR):
    """ExtractedFactor + DocMeta → EvidenceUnit (quote 定位于已抽取正文)。

    返回 (unit, reason); reason 非空 = 定位失败 → 调用方按未验证处理
    (闸门 H2 会独立复核, 不信任何一方自述)。
    """
    from .evidence_units import make_evidence_unit, sha256_file
    text = doc.fulltext or doc.abstract or ""
    text_source = "fulltext" if doc.fulltext else "abstract"
    paper_sha = ""
    if doc.pdf_name:
        pdf_path = os.path.join(pdf_dir(notes_dir), doc.pdf_name)
        if os.path.exists(pdf_path):
            try:
                paper_sha = sha256_file(pdf_path)
            except OSError:
                paper_sha = ""
    tier = ef.source_tier or tier_for_source(doc.source)
    unit, reason = make_evidence_unit(
        text,
        paper_id=doc.paper_id or (
            f"pdf:{doc.pdf_sha256}" if doc.pdf_sha256 else "unknown"),
        quote=ef.source_citation, title=doc.title, url=doc.source_url or "",
        source_tier=tier, text_source=text_source, paper_sha256=paper_sha,
        page=ef.quote_page, section=ef.quote_section,
        claim_type=ef.claim_type or "empirical_finding",
        evidence_strength=ef.evidence_strength or "direct",
        market=ef.market, frequency=ef.frequency,
        sample_period=ef.sample_period, population=ef.population,
        limitations=ef.limitations)
    return unit, reason


def adversarial_review(ef: ExtractedFactor, client) -> str:
    """§四.3 反方审稿 (独立 LLM 调用) → "pass" | "downgrade"。

    LLM 异常/无法解析 → downgrade (fail-closed, 不默认放行)。
    """
    card = (f"假设: {ef.hypothesis}\n表达式: {ef.expression}\n"
            f"机制: {ef.mechanism_statement or ef.economic_rationale}\n"
            f"竞争解释: {ef.alternative_explanations}\n"
            f"论文: {ef.doc_title} ({ef.doc_source})\n"
            f"quote: {str(ef.source_citation)[:200]}\n"
            f"字段映射: {json.dumps(ef.field_mapping, ensure_ascii=False)[:400]}\n"
            f"市场/频率: {ef.market}/{ef.frequency}; 迁移风险: {ef.market_transfer_risk}\n")
    try:
        raw = client.chat(_REVIEW_SYSTEM_PROMPT, card)
        m = re.search(r'\{.*\}', raw or "", re.DOTALL)
        d = json.loads(m.group()) if m else {}
        v = str(d.get("verdict", "")).strip().lower()
        return "pass" if v == "pass" else "downgrade"
    except Exception as e:  # noqa: BLE001
        if getattr(client, 'task', None):
            raise
        print(f"[paper_miner] 反方审稿失败 → downgrade: {e}")
        return "downgrade"


def gate_factors(factors: list, doc: DocMeta, llm_client=None,
                 notes_dir: str = DEFAULT_NOTES_DIR, *, semantic_context=None) -> list:
    """逐因子: 建证据单元 → 反方审稿(LLM 在场时) → 证据闸门(H1-H12) →
    回写 evidence_status/theory_tier + 登记 hypothesis_registry.jsonl。

    分池纪律 (§八): VERIFIED_THEORY_CANDIDATE 与 EXPLORATORY_IDEA_ONLY
    必须进入不同预算池/报告口径; mine_eligible 另需候选池检查 (H11/H12) 通过。
    """
    from .hypothesis_evidence_gate import ef_to_card, evaluate_hypothesis
    from .evidence_units import append_jsonl
    text = doc.fulltext or doc.abstract or ""
    reg = os.path.join(notes_dir, "hypothesis_registry.jsonl")
    for ef in factors:
        if (ef.decision or "PROPOSE").upper() == "NO_HYPOTHESIS":
            continue
        unit, reason = build_evidence_unit(ef, doc, notes_dir=notes_dir)
        ef.quote_verify = unit.quote_verify or f"FAILED:{reason}"
        # Bind only an unambiguous one-source proposal to the located quote.
        supports=ef.formula_alignment.get('paper_support')
        if isinstance(supports,list) and len(supports)==1 and isinstance(supports[0],dict) and not supports[0].get('evidence_id'):
            supports[0]['evidence_id']=unit.evidence_id
        card = ef_to_card(ef)
        if llm_client is not None:
            llm_client.stage = 'paper_adversarial_review'
            ef.adversarial_review = adversarial_review(ef, llm_client)
            card["adversarial_review"] = ef.adversarial_review
        rep = evaluate_hypothesis(card, [unit],
                                  texts={unit.paper_id: text},
                                  pool_ctx=None, pipeline_ctx=None, semantic_context=semantic_context)
        ef.evidence_status = rep["evidence_status"]
        ef.theory_tier = rep.get("theory_tier") or ""
        ef.mine_eligible = rep["mine_eligible"]
        ef.gate_failed = rep["failed"]
        ef.formula_alignment_check = rep['formula_alignment_check']
        print(f"[paper_miner]   闸门 → {ef.evidence_status} tier={ef.theory_tier} "
              f"failed={rep['failed']} quote={ef.quote_verify[:40]} "
              f"review={ef.adversarial_review or 'not_run'}")
        try:
            append_jsonl(reg, {
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "hypothesis_id": ef.hypothesis_id, "doc_title": ef.doc_title,
                "url": ef.doc_source, "evidence_status": ef.evidence_status,
                "theory_tier": ef.theory_tier, "mine_eligible": ef.mine_eligible,
                "citation_status": rep["citation_status"],
                "expression": ef.expression,
                "mechanism_type": ef.mechanism_type,
                "expected_sign": ef.expected_sign,
                "holding_horizon": ef.holding_horizon,
                "failed": rep["failed"], "quote_verify": ef.quote_verify,
                "formula_alignment_check": ef.formula_alignment_check,
                "hypothesis_card": card, "evidence_units": [vars(unit)],
                "semantic_context": semantic_context or {},
            })
        except OSError as e:
            print(f"[paper_miner] 假设登记失败(不阻断): {e}")
    return factors


# ---------------------------------------------------------------------------
# 5. 全流程入口
# ---------------------------------------------------------------------------

def ingest_paper_card(doc: DocMeta, notes_dir: str = DEFAULT_NOTES_DIR,
                      *, force_update: bool = False,
                      file_key: str = "") -> list[str]:
    """无因子时仍写论文卡片(标题/作者/摘要/来源)入 RAG —— 保证爬取文章自动入库。"""
    if doc.pdf_verified:
        _bind_pdf_identity(doc)
        if not doc.method_spec_name or not doc.method_spec_sha256:
            raise ValueError(
                "verified paper cannot enter RAG without a valid method spec")
    stem = f"{file_key}_{doc.title}" if file_key else doc.title
    safe_title = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff\-]", "_", stem)[:60]
    date_str = doc.published[:10] if doc.published else time.strftime("%Y-%m-%d")
    note_path = os.path.join(notes_dir, f"papermine_{date_str}_{safe_title}.md")
    if os.path.exists(note_path) and not force_update:
        return [note_path]          # 幂等: 已摄入过不重写
    lines = [
        f"# 自动摄入: {doc.title}",
        "",
        f"- **来源**: {doc.source} — {doc.source_url}",
        f"- **Source ID**: {doc.source_id}",
        f"- **Paper ID**: {doc.paper_id}",
        f"- **作者**: {', '.join(doc.authors[:5])}",
        f"- **日期**: {doc.published}",
        f"- **摄入时间**: {time.strftime('%Y-%m-%d %H:%M')}",
        f"- **状态**: 论文卡片(未提取到可执行因子, 待 LLM 摘要/人工精读)",
        f"- **PDF**: {doc.pdf_name}",
        f"- **PDF状态**: {'verified_local' if doc.pdf_verified else 'missing_or_unverified'}",
        f"- **PDF SHA256**: {doc.pdf_sha256}",
        f"- **PDF字节数**: {doc.pdf_bytes}",
        f"- **PDF文本字符数**: {len(doc.fulltext or '')}",
        f"- **页级原文侧车**: {doc.page_store_name}",
        f"- **页级侧车 SHA256**: {doc.page_store_sha256}",
        f"- **论文方法规格**: {doc.method_spec_name}",
        f"- **方法规格 SHA256**: {doc.method_spec_sha256}",
        f"- **方法规格状态**: {doc.method_spec_status or 'missing'}",
        "",
        "## 摘要",
        "",
        doc.abstract[:3000] if doc.abstract else "(无摘要)",
        "",
        "## PDF 原文文本抽取",
        "",
        doc.fulltext[:50000] if doc.fulltext else "(PDF 尚未成功提取可读文本，不得据此宣称已精读原文)",
        "",
    ]
    try:
        os.makedirs(notes_dir, exist_ok=True)
        with open(note_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        _register_to_kb_corpus(notes_dir, os.path.basename(note_path))
        return [note_path]
    except OSError as e:
        print(f"[paper_miner] 论文卡片写入失败: {e}")
        return []


def run_pipeline(
    source: str = "local",
    query: str = "",
    path: str = "",
    max_results: int = 5,
    notes_dir: str = DEFAULT_NOTES_DIR,
    use_llm: bool = True,
    llm_client: Optional['OpenAICompatClient'] = None,
) -> list[str]:
    """全流程: 爬取 → 提取 → 摄入。返回写入的笔记文件路径列表。

    source: "arxiv" / "local"
    query: arxiv 搜索词(仅 source=arxiv 时有效)
    path: 本地文件/目录路径(仅 source=local 时有效)
    llm_client: 调用方注入的 LLM 客户端(如服务器 provider); 缺省读环境变量。
    """
    # 1. 爬取
    if source == "arxiv":
        docs = crawl_arxiv(query, max_results=max_results)
    elif source == "local":
        if not path:
            print("[paper_miner] 需指定 --path")
            return []
        docs = crawl_local(path)
    else:
        print(f"[paper_miner] 未知 source: {source}")
        return []

    if not docs:
        print("[paper_miner] 未爬取到任何文档")
        return []

    # 2. 初始化 LLM client (调用方注入优先; 否则读环境变量)
    if llm_client is None and use_llm:
        try:
            from .llm_adapter import OpenAICompatClient
            llm_client = OpenAICompatClient()
        except (ValueError, ImportError) as e:
            print(f"[paper_miner] LLM 客户端初始化失败, 使用规则提取: {e}")

    written = []
    for doc in docs:
        print(f"[paper_miner] 处理: {doc.title[:60]}...")
        # arXiv 摄入必须先拿到并校验原始 PDF；失败的搜索线索不写入文章库，
        # 防止摘要卡片在页面上被误认成“已摄入原论文”。本地 txt/md 仍允许作为
        # 明确标注的低等级材料进入旧流程。
        try:
            save_pdf_original(doc, notes_dir=notes_dir,
                              strict=(doc.source == "arxiv"))
        except Exception as e:  # noqa: BLE001
            print(f"[paper_miner]   → 原论文 PDF 门禁失败，跳过摄入: {e}")
            continue
        if doc.source == "arxiv" and not doc.pdf_verified:
            print("[paper_miner]   → 原论文 PDF 未校验，跳过摄入")
            continue
        # arXiv 元数据只有摘要；原件落盘后必须从同一份本地 PDF 抽取正文，
        # 后续 LLM/规则提取器才能真正读取原论文，而不是把摘要冒充全文。
        if doc.pdf_verified and doc.pdf_name:
            local_pdf = os.path.join(pdf_dir(notes_dir), doc.pdf_name)
            extracted = _extract_pdf_text(local_pdf)
            if extracted.strip():
                doc.fulltext = extracted[:50000]
            try:
                ensure_pdf_page_store(doc, notes_dir=notes_dir, strict=True)
                ensure_paper_method_spec(doc, notes_dir=notes_dir, strict=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[paper_miner]   → method-spec quarantine: {exc}")
                continue
        if llm_client is not None:
            llm_client.stage = 'paper_extraction'
        factors = extract_factors_from_doc(doc, llm_client=llm_client)
        if not factors:
            print(f"[paper_miner]   → 未提取到因子, 写论文卡片入库")
            paths = ingest_paper_card(doc, notes_dir=notes_dir)
            written.extend(paths)
            continue
        print(f"[paper_miner]   → 提取到 {len(factors)} 个因子")
        # 证据闸门 (复审§八): 每个候选先过 H1-H12 + 反方审稿, 再入库
        factors = gate_factors(factors, doc, llm_client=llm_client,
                               notes_dir=notes_dir)
        paths = ingest_factors(factors, doc, notes_dir=notes_dir)
        written.extend(paths)

    if getattr(llm_client, 'task', None):
        for artifact in written:
            target = Path(artifact)
            if target.is_file():
                sidecar = target.with_suffix(target.suffix + '.llm-provenance.json')
                sidecar.write_text(json.dumps({'llm_task': llm_client.task,
                    'artifact_sha256': hashlib.sha256(target.read_bytes()).hexdigest()}, ensure_ascii=False, indent=2), encoding='utf8')
    return written


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="论文/研报 → 因子提取 → RAG 摄入 (RD-Agent 二次开发)")
    parser.add_argument("--source", choices=["arxiv", "local"], default="local",
                        help="来源: arxiv(联网搜索) / local(本地文件)")
    parser.add_argument("--query", default="factor investing quant",
                        help="arXiv 搜索词(仅 source=arxiv)")
    parser.add_argument("--max-results", type=int, default=5,
                        help="arXiv 最大返回数")
    parser.add_argument("--path", default="",
                        help="本地文件/目录路径(仅 source=local)")
    parser.add_argument("--no-llm", action="store_true",
                        help="禁用 LLM 提取(仅规则提取)")
    parser.add_argument("--notes-dir", default=DEFAULT_NOTES_DIR,
                        help="笔记输出目录(缺省: data/)")
    args = parser.parse_args()

    written = run_pipeline(
        source=args.source, query=args.query, path=args.path,
        max_results=args.max_results, notes_dir=args.notes_dir,
        use_llm=not args.no_llm,
    )
    print(f"\\n[paper_miner] 完成: 写入 {len(written)} 个笔记文件")
    for w in written:
        print(f"  {w}")
    return 0 if written else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
