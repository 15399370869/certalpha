"""Read-only paper metadata fallbacks for exploratory chat."""
from __future__ import annotations

from html import unescape
import hashlib
import json
import re
from threading import Lock
from urllib.error import URLError
from urllib.parse import quote

from .literature_library import hidden_documents
from .rag_usage import Usage


# Serialize concurrent attempts for the same provider ID. Recheck the library
# *inside* the lock; the preceding request may just have published the PDF.
_DOWNLOAD_LOCKS = [Lock() for _ in range(64)]


def download_lock(source):
    from .paper_selection import arxiv_of, doi_of, work_id
    key = work_id(arxiv_of(source)) or doi_of(source) or source["id"]
    return _DOWNLOAD_LOCKS[hash(key) % len(_DOWNLOAD_LOCKS)]


def transport_error(exc):
    """Keep a short diagnosis even when the skill wraps urllib in a traceback."""
    line = str(exc).strip().rpartition("\n")[-1]
    status = re.search(r"HTTP(?: Error)?[ :]+(\d{3})\b", line, re.I)
    code = getattr(exc, "code", None) or (status[1] if status else None)
    if code:
        return f"HTTP {code}" + (" 限流" if str(code) == "429" else "")
    if re.search(r"getaddrinfo|NameResolutionError|11001|name resolution", line, re.I):
        return "DNS 解析失败"
    if re.search(r"CERTIFICATE_VERIFY_FAILED|SSLError|SSL:", line, re.I):
        return "TLS 连接或证书错误"
    if isinstance(exc, TimeoutError) or re.search(r"timeout|timed out", line, re.I):
        return "请求超时"
    err = re.search(r"(?:WinError|Errno) (-?\d+)", line)
    if err:
        return f"网络错误 {err[1]}"
    if isinstance(exc, (URLError, ConnectionError)) or re.search(
            r"urlopen error|URLError|ConnectionError|RemoteDisconnected", line):
        return "网络连接失败"
    return ""


def failure_reason(exc):
    return transport_error(exc) or type(exc).__name__


def crossref_rows(query, limit):
    from .free_sources import CR, doi, fetch
    from .paper_selection import is_paper_record

    data = json.loads(fetch(CR.rstrip("/"), {
        "query.bibliographic": query, "rows": min(limit * 4, 30),
        "select": "title,DOI,abstract,link,published,type",
    }))
    items = data["message"]["items"]
    if not isinstance(items, list):
        raise ValueError("invalid Crossref response")
    rows = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        key = doi(item.get("DOI"))
        titles = item.get("title")
        if not key or key in seen or not isinstance(titles, list) or not titles:
            continue
        title = " ".join(str(titles[0] or "").split())
        if not is_paper_record(title, item.get("type", "")):
            continue
        seen.add(key)
        abstract = unescape(re.sub(r"<[^>]+>", " ", str(item.get("abstract") or "")))
        urls = list(dict.fromkeys(
            link["URL"] for link in item.get("link") or []
            if isinstance(link, dict) and link.get("content-type") == "application/pdf"
            and isinstance(link.get("URL"), str) and link["URL"].startswith("https://")))
        dates = (item.get("published") or {}).get("date-parts") or [[]]
        rows.append(dict(id="crossref:" + key, title=title, provider="crossref",
                         doi=key, published="-".join(f"{n:02d}" for n in dates[0] if isinstance(n, int)),
                         url="https://doi.org/" + quote(key, safe="/"),
                         excerpt=" ".join(abstract.split())[:900],
                         pdf_url=urls[0] if urls else "", pdf_urls=urls))
    return rows


def local_rows(root, query, limit):
    """Match permitted arXiv card titles only. Do not import past PDF verification."""
    terms = set(re.findall(r"[^\W_]+", query.casefold())) - {"the", "of", "a", "and", "in", "on", "for"}
    if not terms:
        return []
    themes = terms & {"momentum", "volatility", "liquidity", "reversal", "sentiment"}
    usage = Usage(root)
    hidden = hidden_documents(root, usage=usage)
    found = {}
    for path in sorted(root.glob("papermine_*.md")):
        if path.name in hidden or path.is_symlink() or not usage.allows(path.name, "model_excerpt"):
            continue
        try:
            with path.open(encoding="utf-8-sig") as f:
                header = f.read(1024)
        except (OSError, UnicodeError):
            continue
        title = re.match(r"# 自动摄入: ([^\n]+)", header)
        source = re.search(r"^- \*\*来源\*\*: arxiv — https://arxiv.org/abs/(\d{4}\.\d{4,5}(?:v\d+)?)\s*$",
                           header, re.M)
        if not title or not source:
            continue
        matched = terms.intersection(re.findall(r"[^\W_]+", title[1].casefold()))
        # Two-term searches must match both words. Generic stock-market
        # vocabulary alone should not displace an explicit factor theme.
        if len(matched) * 3 < len(terms) * 2 or not themes.issubset(matched):
            continue
        aid = source[1]
        found[aid] = (len(matched), dict(id=aid, provider="local", title=title[1].strip(),
                                       url="https://arxiv.org/abs/" + aid, excerpt="",
                                       pdf_url="https://arxiv.org/pdf/" + aid))
    return [row for _, row in sorted(found.values(), key=lambda pair: -pair[0])[:limit]]


def library_rows(root):
    """Read only visible, accessible card headers. These are *not* proof of a PDF."""
    from .paper_selection import arxiv_id
    from .literature_library import read_state

    usage = Usage(root)
    state = read_state(root)
    hidden = hidden_documents(root, state, usage=usage)
    removed = {a["pdf"] for a in state["trash"] if a.get("active") and a.get("scope") == "pdf"}
    paths = sorted(root.glob("papermine_*.md"), key=lambda p: not p.name.startswith("papermine_original_"))
    for path in paths:
        if path.name in hidden or path.is_symlink() or not usage.allows(path.name, "model_fulltext"):
            continue
        try:
            with path.open(encoding="utf-8-sig") as f:
                header = f.read(2048)
        except (OSError, UnicodeError):
            continue
        fields = dict(re.findall(r"^- \*\*(.+?)\*\*: ([^\n]*)$", header, re.M))
        title = re.match(r"# (?:(?:自动摄入|原始文献): )?([^\n]+)", header)
        link = re.search(r"https?://\S+", fields.get("来源", ""))
        url = link[0] if link else ""
        digest = fields.get("PDF SHA256", "")
        pdf = fields.get("PDF", "")
        pages = fields.get("页级原文侧车", "")
        pages_sha = fields.get("页级侧车 SHA256") or fields.get("页侧车 SHA256", "")
        if (not title or pdf in removed or not pdf or not pages or
                not re.fullmatch("[0-9a-f]{64}", digest) or
                not re.fullmatch("[0-9a-f]{64}", pages_sha)):
            continue
        if any("/" in name or "\\" in name or ":" in name or name in (".", "..") or
               (root / "rag_pdfs" / name).is_symlink() or
               not (root / "rag_pdfs" / name).is_file() or
               not usage.allows("rag_pdfs/" + name, "model_fulltext") for name in (pdf, pages)):
            continue
        aid = arxiv_id(url) or arxiv_id(fields.get("Source ID"))
        if not aid and fields.get("来源", "").casefold() == "arxiv":
            aid = arxiv_id(pdf.removeprefix("arxiv_").removesuffix(".pdf"))
        if aid and not url:
            url = "https://arxiv.org/abs/" + aid
        # Private local-only cards are usable for duplicate rejection by hash/title
        # but are never promoted to a public URL or sent to an external index.
        sid = aid or fields.get("Source ID") or "pdf:" + digest
        row = dict(id=sid, source_id=sid, source_type="paper", title=title[1].strip(),
                   url=url, provider="local", published=fields.get("日期", ""),
                   pdf_url="https://arxiv.org/pdf/" + aid if aid else "",
                   pdf_sha256=digest, pdf_name=pdf, page_store_name=pages,
                   page_store_sha256=pages_sha, rag_doc=path.name, excerpt="")
        method = fields.get("论文方法规格")
        if method and method == pdf + ".method_spec.json" and usage.allows("rag_pdfs/" + method, "model_fulltext"):
            row.update(method_spec_name=method, method_spec_sha256=fields.get("方法规格 SHA256", ""))
        yield row


def import_original(row, shared, local):
    """Reverify an existing original before and after copying to an isolated workflow."""
    from .chat_research_state import restore_sources
    from .paper_miner import pdf_dir
    from pathlib import Path

    def verified(root):
        result = restore_sources([row], root)[0]
        if not result.get("pdf_verified"):
            raise ValueError("已有 PDF 或分页文件未通过哈希复核，不能当作已获取的原文")
        return result

    source = verified(shared)
    if shared.resolve() == local.resolve():
        return source
    src = Path(pdf_dir(str(shared))).resolve()
    dst = Path(pdf_dir(str(local))).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    for field, fingerprint in (("pdf_name", "pdf_sha256"), ("page_store_name", "page_store_sha256"),
                               ("method_spec_name", "method_spec_sha256")):
        name = source.get(field)
        if not name or (field == "method_spec_name" and not source.get("method_spec_path")):
            continue
        path = dst / name
        if path.resolve().parent != dst or path.is_symlink():
            raise ValueError("已有原文的目标路径无效")
        data = (src / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != source.get(fingerprint):
            raise ValueError("原文文件在核验期间变化")
        try:
            with path.open("xb") as f:
                f.write(data)
        except FileExistsError:
            if hashlib.sha256(path.read_bytes()).hexdigest() != source[fingerprint]:
                raise ValueError("会话中同名原文的哈希不符，已保留原文件")
    return verified(local)
