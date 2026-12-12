"""对话式研究助手 — 与模型对话爬取论文/文章并产出精读概要.

架构: 多轮对话 + JSON-command 工具协议(与 llm_adapter._extract_json 同风格)。
模型每轮输出 {"action": ..., ...}; ChatSession 执行动作并把观测回喂,
直到模型输出 {"action": "reply", "text": ...} 面向用户的话。

动作面(模型可见):
    search_papers {query, max}   检索论文(Hermes arxiv 技能脚本优先)
    download_paper_pdf {source}  下载原论文 PDF、校验哈希、抽取正文并写入 RAG
    fetch_url     {url}          抓网页/文章正文(urllib + 剥标签)
    random_paper  {topic?}       按主题随机抓一篇(无主题则随机金融分类)
    search_runs   {keyword,status,since,until,limit}  查历史实验(只读台账, 列候选)
    get_run_detail{run_id}       读单个实验的因子定义/运行状态/产出文件
    get_run_evaluation{run_id}   读实验评价与准入证据(记录原判/派生/快照三块)
    list_skills   {}             Hermes 技能清单
    read_skill    {name}         读技能指令正文(技能增强)
    save_digest   {title, problem, method, evidence, conclusion,
                   factor_ideas, citations[]}   精读概要落盘 → 自动进 KB RAG
    reply         {text}         回复用户

诚实纪律: save_digest 的 citations 必须来自本轮 search/fetch 的真实来源
编号(grounded-citations 方法论), 精读正文只允许基于已抓取文本, 抓取失败
就如实说失败 —— 不编造文献内容。
"""
from __future__ import annotations

import json
import re
import sys
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib import error as _urlerr
from urllib import request as _urlreq

from .hermes_bridge import HermesBridge
from .llm_adapter import _extract_json
from .mine_receipt import EVALUATED, ExperimentArtifact, MineFactorReceipt
from .chat_reply import FORMAT_ERROR, looks_like_protocol, recover_reply

MAX_TURNS = 8                 # 一次用户输入内最多工具往返
PAPER_MAX_TURNS = 24          # 论文分页工作流；另保留一次禁止工具的收尾调用
# 真实预筛会写入研究台账并消耗计算预算，不能让模型在同一用户回合内试错搜索。
# 批量探索必须另走显式、预注册且用户确认的工作流，不能借对话工具循环隐式发生。
MAX_MINE_CALLS_PER_TURN = 1
# 只读研究台账动作: 结果必须以回执 JSON 的 status 判定成败, 不能沿用文本前缀启发式。
_RUN_LEDGER_ACTIONS = frozenset({"search_runs", "get_run_detail", "get_run_evaluation"})
FETCH_CHARS = 14000           # 回喂给模型的单页正文上限
PDF_TEXT_REPLY_CHARS = 24000  # 原论文抽取文本回喂上限（完整文本仍写入 RAG）
ARXIV_COOLDOWN_SECONDS = 300  # 遇到 429 后不在同一限流窗口重复撞 arXiv
_PAPER_INTENT_RE = re.compile(
    r"(?:论文|文献|精读|原文|paper|literature|article|经济假设|因子(?:研究)?假设)", re.I)
_HYPOTHESIS_REQUEST_RE = re.compile(r"(?:提出|构造|生成|改写).{0,40}(?:因子(?:研究)?假设|经济假设)")


_USER_FACTOR_NAME_RE = re.compile(
    r"(?:名称|名字|命名|name)\s*(?:为|是)?\s*[:：=]?\s*[「“\"']?"
    r"([^\n，,。；;！!？?「」“”\"']{1,80})",
    flags=re.IGNORECASE,
)
_USER_CONFIRM_RE = re.compile(r"(?:严格\s*确认|确认检验|运行确认|进入\s*confirm|确认\s*回测)", re.I)


def _user_approved_factor_name(text: str) -> str:
    """只接受本轮用户显式写出的因子名称，不能由模型替用户命名。"""
    m = _USER_FACTOR_NAME_RE.search(str(text or ""))
    return m.group(1).strip() if m else ""


def _user_approved_confirmation(text: str) -> bool:
    """严格确认必须是当前消息里的明确授权，不能从预筛成功或旧消息推断。"""
    return bool(_USER_CONFIRM_RE.search(str(text or "")))


def _citation_overlap(reply_text: str, excerpt: str) -> float:
    """启发式衡量回答与证据摘录的共享内容比例。

    只用于识别“引用编号存在但与摘录毫无内容交集”的情形；返回 0.0 表示
    无法从共同中文二元组/英文词元中找到交集。非 0 也不等于内容支持已核验，
    调用方只能把它当作“未核验/待核验”的依据，不得声称已核验。
    """
    def grams(text: str) -> set[str]:
        out: set[str] = set()
        for run in re.findall(r"[\u4e00-\u9fff]+", text or ""):
            out.update(run[i:i + 2] for i in range(max(0, len(run) - 1)))
        out.update(w.lower() for w in re.findall(r"[A-Za-z0-9_]{3,}", text or ""))
        return out

    reply_grams = grams(reply_text)
    if not reply_grams:
        return 0.0
    return len(grams(excerpt) & reply_grams) / len(reply_grams)


# ---------------------------------------------------------------------------
# 网页抓取(标准库, 无三方依赖)
# ---------------------------------------------------------------------------

class _TextScraper(HTMLParser):
    _SKIP = {"script", "style", "nav", "header", "footer", "noscript"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def _is_internal_url(url: str) -> bool:
    """SSRF 防护: 拒绝内网/保留/链路本地地址(含 DNS 解析后)。"""
    from urllib.parse import urlparse
    import socket
    try:
        host = urlparse(url).hostname or ""
    except ValueError:
        return True
    if not host:
        return True
    h = host.lower()
    if h in ("localhost", "localhost.localdomain"):
        return True
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        return True  # 解析失败拒绝(不抓取未知内网主机名)
    for info in infos:
        ip = info[4][0]
        try:
            import ipaddress
            a = ipaddress.ip_address(ip)
            if (a.is_private or a.is_loopback or a.is_link_local
                    or a.is_reserved or a.is_multicast or a.is_unspecified):
                return True
        except ValueError:
            return True
    return False


class _NoRedirect(_urlreq.HTTPRedirectHandler):
    """R14-P1-10: 30x 不自动跟随, 抛 HTTPError 交调用方逐跳复核后手动跳。"""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch_url_text(url: str, timeout: int = 20) -> str:
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError(f"仅允许 http(s) 抓取, 拒绝: {url[:60]}")
    if _is_internal_url(url):
        raise ValueError(f"SSRF 防护: 拒绝抓取内网/保留地址: {url[:60]}")
    # R14-安全 P1-10 (post-audit): urlopen 自动跟随 30x → 公开 URL 可重定向进
    # 内网。禁用自动跳转, 手动逐跳复核 _is_internal_url + 限跳数。
    # (DNS rebinding 时间窗仍存在——彻底解=连接期 IP pinning, 挂账 R14。)
    _noredirect_opener = _urlreq.build_opener(_NoRedirect)
    cur = url
    for _hop in range(5):
        req = _urlreq.Request(cur, headers={"User-Agent": "Mozilla/5.0 CertAlpha/0.1"})
        try:
            with _noredirect_opener.open(req, timeout=timeout) as r:
                raw = r.read(2_000_000)
                break
        except _urlreq.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308):
                nxt = e.headers.get("Location", "")
                if not nxt:
                    raise
                cur = _urlreq.urljoin(cur, nxt)
                if not cur.lower().startswith(("http://", "https://")) or _is_internal_url(cur):
                    raise ValueError(f"SSRF 防护: 重定向目标被拒: {cur[:80]}")
                continue
            raise
    else:
        raise ValueError("SSRF 防护: 重定向超过 5 跳")
    text = raw.decode("utf-8", errors="replace")
    if "<html" in text.lower() or "<body" in text.lower():
        sc = _TextScraper()
        try:
            sc.feed(text)
            text = "\n".join(sc.parts)
        except Exception:  # noqa: BLE001 — 剥标签失败就给原始文本截断
            pass
    return re.sub(r"\n{3,}", "\n\n", text)[:FETCH_CHARS]


# ---------------------------------------------------------------------------
# 工具实现
# ---------------------------------------------------------------------------

class _Tools:
    def __init__(self, bridge: HermesBridge | None = None,
                 notes_dir: str = ""):
        self.bridge = bridge or HermesBridge().load()
        self.notes_dir = Path(notes_dir)
        self.shared_notes_dir = Path(notes_dir)
        # evidence_level 描述来源可支持的范围；不把摘要检索误作已验证结论。
        self.sources: list[dict] = []   # [{n, id, url, title, excerpt, evidence_level}]
        self.last_results: list[dict] = []
        self._arxiv_cooldown_until = 0.0
        self._arxiv_last_error = ""
        # 无行情缓存 → mine_factor 自动走合成面板演示回退(与网页端同口径)
        try:
            import os
            from ._paths import CACHE_DIR as _CD
            self.demo_fallback = not (os.path.isdir(_CD)
                                      and len(os.listdir(_CD)) >= 10)
        except Exception:  # noqa: BLE001
            self.demo_fallback = True

    # ------------------------------------------------------------------
    def _register_skill_results(self, out: str) -> None:
        """解析 arxiv skill 输出并登记来源账本。
        实际格式: "N. 标题\n   ID: 2608.00001v1 | ...\n   Links: https://arxiv.org/abs/..."
        """
        import re as _re
        parsed: list[dict] = []
        for blk in _re.split(r"\n(?=\d+\.\s)", out):
            tm = _re.match(r"\d+\.\s+(.+)", blk)
            im = _re.search(r"ID:\s*([\w.\-/:]+?)(?:v\d+)?\s*\|", blk)
            if tm and im:
                aid, title = im.group(1), tm.group(1).strip()
                sm = _re.search(r"(?:摘要|Abstract)\s*[:：]\s*(.+)", blk,
                                flags=_re.I | _re.S)
                excerpt = _re.sub(r"\s+", " ", sm.group(1)).strip()[:360] if sm else ""
                self._register_source(
                    aid, f"https://arxiv.org/abs/{aid}", title, excerpt=excerpt,
                    evidence_level="论文摘要检索线索（未完成原文核验）",
                    source_type="paper", pdf_url=f"https://arxiv.org/pdf/{aid}")
                parsed.append({"id": aid, "url": f"https://arxiv.org/abs/{aid}",
                               "pdf_url": f"https://arxiv.org/pdf/{aid}",
                               "title": title})
        if parsed:
            self.last_results = parsed

    @staticmethod
    def _is_rate_limited(exc: BaseException) -> bool:
        return (isinstance(exc, _urlerr.HTTPError) and exc.code == 429) or \
               bool(re.search(r"(?:HTTP(?:\s+Error)?\s*)?429\b", str(exc), re.I))

    def _mark_arxiv_failure(self, exc: BaseException) -> None:
        self._arxiv_last_error = str(exc)[:240]
        if self._is_rate_limited(exc):
            retry_after = 0
            headers = getattr(exc, "headers", None)
            if headers:
                try:
                    retry_after = int(headers.get("Retry-After", "0") or 0)
                except (TypeError, ValueError):
                    retry_after = 0
            self._arxiv_cooldown_until = time.monotonic() + max(
                ARXIV_COOLDOWN_SECONDS, min(retry_after, 1800))

    def _arxiv_ready(self) -> bool:
        return time.monotonic() >= self._arxiv_cooldown_until

    def search_papers(self, query: str, max_results: int = 5) -> str:
        """检索论文；arXiv 限流时自动切换独立的 OpenAlex 来源。

        Hermes arXiv 技能与 export.arxiv.org 属同一上游。若技能已经返回
        429，不能立刻再直连同一服务；否则只会放大限流。非限流型技能故障
        （例如本地脚本缺失）才尝试 arXiv 直连，然后再降级 OpenAlex。
        """
        query = str(query or "").strip()
        if not query:
            raise ValueError("论文检索词不能为空")
        max_results = max(1, min(int(max_results or 5), 10))
        errors: list[str] = []

        if self._arxiv_ready():
            try:
                out = self.bridge.run_script("arxiv", "scripts/search_arxiv.py",
                                             [query, "--max", str(max_results)])
                if out and not re.search(r'No results found|检索无结果|Found 0 results', out, re.I):
                    self._register_skill_results(out)
                    return out
                errors.append("arXiv 技能返回空结果")
            except Exception as exc:  # noqa: BLE001
                self._mark_arxiv_failure(exc)
                errors.append(f"arXiv 技能: {str(exc)[:180]}")
                # 只有非 429 故障才尝试同上游直连；429 时立即换独立来源。
                if not self._is_rate_limited(exc):
                    try:
                        direct = self._arxiv_direct(query, max_results)
                        if direct and not re.search(r'No results found|检索无结果|Found 0 results', direct, re.I):
                            return direct
                    except Exception as direct_exc:  # noqa: BLE001
                        self._mark_arxiv_failure(direct_exc)
                        errors.append(f"arXiv API: {str(direct_exc)[:180]}")
        else:
            wait_s = max(1, int(self._arxiv_cooldown_until - time.monotonic()))
            errors.append(f"arXiv 处于限流冷却（约 {wait_s} 秒）")

        try:
            return self._openalex_search(query, max_results)
        except LookupError:
            return ('[检索无结果] arXiv 与 OpenAlex 未返回可用来源。'
                    '这不代表前文论文不存在；保留会话来源，追问应先复用原文。')
        except Exception as exc:  # noqa: BLE001
            errors.append(f"OpenAlex: {str(exc)[:180]}")
            raise RuntimeError("论文检索源均不可用；" + "；".join(errors)) from exc

    def _arxiv_direct(self, query: str, max_results: int) -> str:
        import urllib.parse
        import xml.etree.ElementTree as ET
        api = ("https://export.arxiv.org/api/query?search_query=all:"
               + urllib.parse.quote(query)
               + f"&max_results={max_results}&sortBy=relevance")
        req = _urlreq.Request(api, headers={"User-Agent": "CertAlpha/0.1"})
        with _urlreq.urlopen(req, timeout=20) as r:
            root = ET.fromstring(r.read())
        ns = {"a": "http://www.w3.org/2005/Atom"}
        lines = []
        results = []
        for e in root.findall("a:entry", ns):
            title = (e.findtext("a:title", "", ns) or "").strip().replace("\n", " ")
            aid = (e.findtext("a:id", "", ns) or "").split("/abs/")[-1]
            summ = (e.findtext("a:summary", "", ns) or "").strip()[:300]
            url = f"https://arxiv.org/abs/{aid}"
            self._register_source(
                aid, url, title, excerpt=summ,
                evidence_level="论文摘要检索线索（未完成原文核验）",
                source_type="paper", pdf_url=f"https://arxiv.org/pdf/{aid}")
            results.append({"id": aid, "url": url, "title": title,
                            "pdf_url": f"https://arxiv.org/pdf/{aid}"})
            lines.append(f"[{aid}] {title}\n  摘要: {summ}\n  全文: {url}")
        self.last_results = results or self.last_results
        return "\n\n".join(lines) or "(检索无结果)"

    @staticmethod
    def _openalex_abstract(inverted: object, limit: int = 900) -> str:
        """把 OpenAlex abstract_inverted_index 还原为可读摘要。"""
        if not isinstance(inverted, dict):
            return ""
        placed: list[tuple[int, str]] = []
        for token, positions in inverted.items():
            if not isinstance(positions, list):
                continue
            for pos in positions:
                if isinstance(pos, int) and 0 <= pos < 10000:
                    placed.append((pos, str(token)))
        placed.sort(key=lambda x: x[0])
        return " ".join(token for _, token in placed)[:limit]

    @staticmethod
    def _openalex_pdf_urls(item: dict) -> list[str]:
        locations = [item.get("best_oa_location"), item.get("primary_location")]
        locations.extend(item.get("locations") or [])
        seen: set[str] = set()
        candidates: list[str] = []
        for loc in locations:
            if not isinstance(loc, dict):
                continue
            url = str(loc.get("pdf_url") or "").strip()
            if not url or url in seen or not url.lower().startswith(("http://", "https://")):
                continue
            seen.add(url)
            candidates.append(url)
        return sorted(candidates, key=_Tools._pdf_url_quality, reverse=True)

    @staticmethod
    def _openalex_pdf_url(item: dict) -> str:
        candidates = _Tools._openalex_pdf_urls(item)
        return candidates[0] if candidates else ""

    @staticmethod
    def _pdf_url_quality(url: str) -> int:
        """仅用于决定默认下载顺序；最终仍以真实 PDF 校验结果为准。"""
        low = str(url or "").lower()
        if not low:
            return 0
        score = 1
        if "arxiv.org/pdf/" in low:
            score += 100
        if any(x in low for x in ("bitstream", "bitstreams", "/download",
                                  "eprints.", "repository.", ".edu/")):
            score += 40
        if low.split("?", 1)[0].endswith(".pdf") or "/pdf/" in low:
            score += 20
        if "doi.org/" in low:
            score -= 30
        if any(x in low for x in ("sciencedirect.com", "springer.com",
                                  "tandfonline.com", "downloads.hindawi.com")):
            score -= 10
        return score

    @staticmethod
    def _openalex_query(query: str) -> str:
        """把常见中文因子主题补成 OpenAlex 更稳定的英文检索词。"""
        mapped = str(query or "")
        replacements = {
            "动量": " momentum ", "反转": " reversal ",
            "量价": " price volume ", "波动率": " volatility ",
            "波动": " volatility ", "流动性": " liquidity ",
            "价值": " value ", "规模": " size ", "质量": " quality ",
            "情绪": " sentiment ", "因子": " factor ",
        }
        for zh, en in replacements.items():
            mapped = mapped.replace(zh, en)
        mapped = re.sub(r"\s+", " ", mapped).strip()
        if "momentum" in mapped.lower():
            mapped += " trading finance arxiv"
        elif any(k in mapped.lower() for k in
                 ("reversal", "factor", "liquidity", "volatility")):
            mapped += " asset pricing"
        return mapped

    def _openalex_search(self, query: str, max_results: int) -> str:
        """OpenAlex 开放论文索引降级源（只登记摘要线索，不冒充原文）。"""
        import urllib.parse

        fetch_n = min(25, max(max_results * 3, max_results))
        params = urllib.parse.urlencode({
            "search": self._openalex_query(query),
            "filter": "has_abstract:true,open_access.is_oa:true",
            "sort": "relevance_score:desc",
            "per-page": fetch_n,
        })
        api = "https://api.openalex.org/works?" + params
        req = _urlreq.Request(api, headers={"User-Agent": "CertAlpha/0.1"})
        with _urlreq.urlopen(req, timeout=20) as r:
            payload = json.loads(r.read(4_000_000).decode("utf-8", errors="replace"))
        items = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise ValueError("OpenAlex 返回结构异常")

        # 原文门禁要求后续下载 PDF。先保留相关性次序，再把有开放 PDF 的记录
        # 前置，避免默认选择命中“只有摘要、无法精读”的条目。
        items = sorted(items, key=lambda item: -self._pdf_url_quality(
            self._openalex_pdf_url(item)) if isinstance(item, dict) else 0)
        lines: list[str] = []
        results: list[dict] = []
        for item in items[:max_results]:
            if not isinstance(item, dict):
                continue
            oid = str(item.get("id") or "").rstrip("/").split("/")[-1]
            title = str(item.get("display_name") or item.get("title") or "").strip()
            if not oid or not title:
                continue
            sid = f"openalex:{oid}"
            primary = item.get("primary_location") or {}
            landing = str(primary.get("landing_page_url") or item.get("doi")
                          or item.get("id") or "").strip()
            pdf_urls = self._openalex_pdf_urls(item)
            pdf_url = pdf_urls[0] if pdf_urls else ""
            abstract = self._openalex_abstract(item.get("abstract_inverted_index"))
            source_n = self._register_source(
                sid, landing, title, excerpt=abstract,
                evidence_level="论文摘要检索线索（OpenAlex，未完成原文核验）",
                source_type="paper", pdf_url=pdf_url)
            self.sources[source_n - 1]["pdf_urls"] = pdf_urls
            result = {"id": sid, "provider": "openalex", "url": landing,
                      "title": title, "pdf_url": pdf_url}
            results.append(result)
            pdf_line = f"\n  PDF: {pdf_url}" if pdf_url else ""
            lines.append(f"[{sid}] {title}\n  摘要: {abstract[:500] or '索引未提供摘要'}"
                         f"\n  全文: {landing}{pdf_line}")
        if not results:
            raise LookupError("OpenAlex 未找到可用结果")
        self.last_results = results
        return "[检索降级] arXiv 未提供可用结果，已切换 OpenAlex 开放论文索引。\n\n" \
               + "\n\n".join(lines)

    # ------------------------------------------------------------------
    def random_paper(self, topic: str = "") -> str:
        import random
        import re
        if topic:
            return self.search_papers(f"{topic} factor", max_results=3)
        cat = random.choice(["q-fin.PM", "q-fin.TR", "q-fin.ST", "cs.LG",
                            "stat.ML", "q-fin.RM", "q-fin.CP"])
        # 优先走 Hermes arxiv skill(D:\Hermes\skills\research\arxiv,默认加载)
        try:
            out = self.bridge.run_script(
                "arxiv", "scripts/search_arxiv.py",
                ["--category", cat, "--max", "5", "--sort", "date"])
            if out:
                # 与 search_papers 同一解析: 标题+ID+URL 完整登记来源账本
                self._register_skill_results(out)
                return out
        except Exception as exc:  # noqa: BLE001 — 技能不可用 → 独立来源兜底
            self._mark_arxiv_failure(exc)
            if not self._is_rate_limited(exc):
                out = self._arxiv_random_direct(cat)
                if not out.startswith("(随机抓取失败:"):
                    return out
        # OpenAlex 不支持 arXiv 分类语法，映射成可解释的金融主题词。
        mapped = {
            "q-fin.PM": "portfolio management factor",
            "q-fin.TR": "trading market factor",
            "q-fin.ST": "statistical finance factor",
            "cs.LG": "machine learning asset pricing",
            "stat.ML": "machine learning financial markets",
            "q-fin.RM": "financial risk factor",
            "q-fin.CP": "computational finance factor",
        }
        return self._openalex_search(mapped.get(cat, "asset pricing factor"), 3)

    def _arxiv_random_direct(self, cat: str) -> str:
        import random
        import urllib.parse
        import xml.etree.ElementTree as ET
        api = ("https://export.arxiv.org/api/query?search_query=cat:"
               + cat + "&max_results=5&sortBy=submittedDate&sortOrder=descending")
        try:
            req = _urlreq.Request(api, headers={"User-Agent": "CertAlpha/0.1"})
            with _urlreq.urlopen(req, timeout=12) as r:  # 缩短超时避免 16s 等待
                root = ET.fromstring(r.read())
        except Exception as e:  # noqa: BLE001
            return f"(随机抓取失败: {e})"
        ns = {"a": "http://www.w3.org/2005/Atom"}
        entries = root.findall("a:entry", ns)
        if not entries:
            return "(随机抓取无结果)"
        e = random.choice(entries)
        title = (e.findtext("a:title", "", ns) or "").strip().replace("\n", " ")
        aid = (e.findtext("a:id", "", ns) or "").split("/abs/")[-1]
        summ = (e.findtext("a:summary", "", ns) or "").strip()[:400]
        self._register_source(
            aid, f"https://arxiv.org/abs/{aid}", title, excerpt=summ,
            evidence_level="论文摘要检索线索（未完成原文核验）",
            source_type="paper", pdf_url=f"https://arxiv.org/pdf/{aid}")
        self.last_results = [{"id": aid, "url": f"https://arxiv.org/abs/{aid}",
                              "pdf_url": f"https://arxiv.org/pdf/{aid}",
                              "title": title}]
        return (f"(随机分类 {cat})\n[{aid}] {title}\n摘要: {summ}\n"
                f"全文: https://arxiv.org/abs/{aid}")

    # ------------------------------------------------------------------
    def _register_source(self, sid: str, url: str, title: str, *,
                         excerpt: str = "",
                         evidence_level: str = "来源链接（待核验）",
                         source_type: str = "web",
                         pdf_url: str = "") -> int:
        for s in self.sources:
            if s["id"] == sid:
                if excerpt and not s.get("excerpt"):
                    s["excerpt"] = excerpt[:500]
                if evidence_level.startswith("网页原文"):
                    s["evidence_level"] = evidence_level
                if pdf_url:
                    s["pdf_url"] = pdf_url
                    urls = list(s.get("pdf_urls") or [])
                    if pdf_url not in urls:
                        urls.append(pdf_url)
                    s["pdf_urls"] = urls
                if source_type:
                    s["source_type"] = source_type
                return s["n"]
        n = len(self.sources) + 1
        self.sources.append({"n": n, "id": sid, "source_id": sid,
                             "paper_id": "", "url": url, "title": title,
                             "excerpt": excerpt[:500],
                             "evidence_level": evidence_level,
                             "source_type": source_type, "pdf_url": pdf_url,
                             "pdf_urls": [pdf_url] if pdf_url else [],
                             "pdf_verified": False, "pdf_name": "",
                             "pdf_sha256": "", "pdf_bytes": 0,
                             "pdf_text_chars": 0, "rag_doc": ""})
        return n

    def _paper_source(self, source: int | str) -> dict:
        """把来源编号/arXiv ID/URL 解析为已登记论文；拒绝账本外任意 URL。"""
        raw = str(source or "").strip()
        if not raw and self.last_results:
            raw = str(self.last_results[0].get("id") or "")
        idx = int(raw) if raw.isdigit() and int(raw) <= len(self.sources) else 0
        for s in self.sources:
            if ((idx and s.get("n") == idx) or raw in {
                    str(s.get("id") or ""), str(s.get("url") or ""),
                    str(s.get("pdf_url") or "")}):
                if s.get("source_type") != "paper":
                    raise ValueError("所选来源不是已登记论文")
                return s
        raise ValueError("来源不在会话论文账本中；请先核对已有来源编号，确无来源时再检索")

    def has_verified_pdf(self) -> bool:
        """是否至少有一篇“本地原件+哈希+可读正文”均完成的论文。"""
        return any(bool(s.get("pdf_verified") and s.get("pdf_sha256")
                        and int(s.get("pdf_text_chars") or 0) > 0)
                   for s in self.sources if s.get("source_type") == "paper")

    def _download_pdf_temp(self, url: str) -> str:
        """安全下载已登记的直接 PDF 到临时文件，供统一校验/入库。

        禁止内网目标并逐跳复核重定向；内容仍会在 paper_miner 中再次校验
        PDF magic、大小与落盘 SHA256。
        """
        import os
        import tempfile
        from .paper_miner import MAX_PDF_BYTES

        if not url.lower().startswith(("http://", "https://")):
            raise ValueError("论文 PDF 仅允许 http(s) 地址")
        if _is_internal_url(url):
            raise ValueError("SSRF 防护: 论文 PDF 指向内网/保留地址")
        opener = _urlreq.build_opener(_NoRedirect)
        cur = url
        data = b""
        for _hop in range(5):
            req = _urlreq.Request(cur, headers={"User-Agent": "CertAlpha/0.1"})
            try:
                with opener.open(req, timeout=60) as r:
                    data = r.read(MAX_PDF_BYTES + 1)
                    break
            except _urlerr.HTTPError as exc:
                if exc.code not in (301, 302, 303, 307, 308):
                    raise
                nxt = exc.headers.get("Location", "")
                if not nxt:
                    raise
                cur = _urlreq.urljoin(cur, nxt)
                if (not cur.lower().startswith(("http://", "https://"))
                        or _is_internal_url(cur)):
                    raise ValueError("SSRF 防护: PDF 重定向目标被拒") from exc
        else:
            raise ValueError("SSRF 防护: PDF 重定向超过 5 跳")
        if len(data) < 1000 or len(data) > MAX_PDF_BYTES or data[:5] != b"%PDF-":
            raise ValueError(f"开放链接未返回合规 PDF: {len(data)} bytes")

        temp_root = str(self.notes_dir) if str(self.notes_dir) else None
        if temp_root:
            Path(temp_root).mkdir(parents=True, exist_ok=True)
        fd, path = tempfile.mkstemp(prefix="paper_", suffix=".pdf", dir=temp_root)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                os.remove(path)
            except OSError:
                pass
            raise
        return path

    def download_paper_pdf(self, source: int | str = "") -> str:
        """下载已检索论文的原始 PDF，校验、抽取正文并写入 RAG 文章库。"""
        import os
        from .paper_miner import (DocMeta, _extract_pdf_text, ensure_pdf_page_store,
                                  ensure_paper_method_spec, ingest_paper_card,
                                  pdf_dir, save_pdf_original)

        notes = str(self.notes_dir)
        requested_src = self._paper_source(source)
        # 首选用户/模型指定论文；其所有开放地址都失败时，再按本轮来源顺序
        # 尝试其他论文。替代行为会在工具结果中显式披露，绝不静默换文献。
        candidates = [requested_src] + [
            s for s in self.sources
            if s is not requested_src and s.get("source_type") == "paper"
        ]
        errors: list[str] = []
        src: dict | None = None
        doc = None
        pdf_name = ""
        used_pdf_url = ""

        for candidate in candidates:
            landing = str(candidate.get("url") or "")
            candidate_id = str(candidate.get("id") or "")
            title = str(candidate.get("title") or candidate_id or "未命名论文")
            if not candidate_id.startswith("openalex:"):
                candidate_doc = DocMeta(
                    title=title, source="arxiv", source_url=landing,
                    source_id=candidate_id,
                    abstract=str(candidate.get("excerpt") or ""))
                try:
                    candidate_name = save_pdf_original(
                        candidate_doc, notes_dir=notes, strict=True)
                    if candidate_name and candidate_doc.pdf_verified:
                        src, doc, pdf_name = candidate, candidate_doc, candidate_name
                        used_pdf_url = str(candidate.get("pdf_url") or "")
                        break
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{candidate_id}: {type(exc).__name__} {str(exc)[:100]}")
                continue

            pdf_urls = list(candidate.get("pdf_urls") or [])
            one = str(candidate.get("pdf_url") or "").strip()
            if one and one not in pdf_urls:
                pdf_urls.insert(0, one)
            pdf_urls = sorted(dict.fromkeys(pdf_urls),
                              key=self._pdf_url_quality, reverse=True)
            if not pdf_urls:
                errors.append(f"{candidate_id}: 没有开放 PDF 地址")
                continue
            for pdf_url in pdf_urls:
                temp_pdf = ""
                try:
                    temp_pdf = self._download_pdf_temp(pdf_url)
                    candidate_doc = DocMeta(
                        title=title, source="local_pdf", source_url=temp_pdf,
                        source_id=candidate_id,
                        abstract=str(candidate.get("excerpt") or ""))
                    candidate_name = save_pdf_original(
                        candidate_doc, notes_dir=notes, strict=True)
                    if candidate_name and candidate_doc.pdf_verified:
                        src, doc, pdf_name = candidate, candidate_doc, candidate_name
                        used_pdf_url = pdf_url
                        break
                except Exception as exc:  # noqa: BLE001
                    from urllib.parse import urlparse
                    host = urlparse(pdf_url).hostname or "unknown-host"
                    code = getattr(exc, "code", "")
                    detail = f"HTTP {code}" if code else f"{type(exc).__name__}: {str(exc)[:80]}"
                    errors.append(f"{candidate_id}@{host}: {detail}")
                finally:
                    if temp_pdf:
                        try:
                            os.remove(temp_pdf)
                        except OSError:
                            pass
            if doc is not None:
                break

        if src is None or doc is None or not pdf_name or not doc.pdf_verified:
            tail = "；".join(errors[-8:]) or "没有可用 PDF 地址"
            raise RuntimeError("本轮所有开放 PDF 地址均不可用；" + tail)

        landing_url = str(src.get("url") or "")
        sid = str(src.get("id") or "")
        fallback_note = ""
        if src is not requested_src:
            fallback_note = (
                f"\n[下载降级] 原请求论文《{requested_src.get('title') or requested_src.get('id')}》"
                f"的开放地址不可用，已改用本轮检索论文《{src.get('title') or sid}》。")
        # 入库卡片展示稳定的论文落地页，而不是已删除的临时文件路径。
        doc.source_url = landing_url
        local_pdf = str(Path(pdf_dir(notes)) / pdf_name)
        doc.fulltext = _extract_pdf_text(local_pdf)[:50000]
        # A verified PDF is never admitted as a normal paper card without a
        # verified page store and method spec, even when text extraction is
        # sparse or requires OCR.
        ensure_pdf_page_store(doc, notes_dir=notes, strict=True)
        ensure_paper_method_spec(doc, notes_dir=notes, strict=True)
        # 对话摄入使用独立稳定键，避免覆盖批量 paper_miner 已生成的因子证据卡。
        file_key = "chat_" + re.sub(r"[^0-9A-Za-z._-]", "_", str(src.get("id") or "paper"))
        paths = ([] if getattr(self, 'workflow_isolated', False) else
                 ingest_paper_card(doc, notes_dir=notes, force_update=True, file_key=file_key))
        rag_doc = Path(paths[0]).name if paths else ""

        src.update({
            "pdf_url": used_pdf_url or src.get("pdf_url") or
                       f"https://arxiv.org/pdf/{src.get('id', '')}",
            "pdf_name": doc.pdf_name,
            "pdf_sha256": doc.pdf_sha256,
            "pdf_bytes": doc.pdf_bytes,
            "pdf_verified": bool(doc.pdf_verified and doc.fulltext.strip()),
            "pdf_text_chars": len(doc.fulltext),
            "source_id": sid,
            "paper_id": doc.paper_id,
            "page_store_name": doc.page_store_name,
            "page_store_sha256": doc.page_store_sha256,
            "page_store_path": (str(Path(pdf_dir(notes)) / doc.page_store_name)
                                if doc.page_store_name else ""),
            "method_spec_name": doc.method_spec_name,
            "method_spec_sha256": doc.method_spec_sha256,
            "method_spec_status": doc.method_spec_status,
            "method_spec_path": (str(Path(pdf_dir(notes)) / doc.method_spec_name)
                                 if doc.method_spec_name else ""),
            "rag_doc": rag_doc,
        })
        if doc.fulltext.strip():
            src["excerpt"] = " ".join(doc.fulltext.split())[:500]
            src["evidence_level"] = "论文原文PDF已下载并校验（须核对页码与语境）"
            status = "verified_local"
        else:
            src["evidence_level"] = "论文PDF已下载但正文不可解析（需OCR）"
            status = "downloaded_unreadable"

        if getattr(self, 'workflow_isolated', False):
            from .literature_library import ingest_original
            registered = ingest_original(src, self.shared_notes_dir)
            rag_doc = registered['doc']
            src['rag_doc'] = rag_doc
            src['library_status'] = registered['status']

        head = (
            f"[PDF 已下载并校验] status={status}\n"
            f"标题: {doc.title}\n来源: {doc.source_url}\n"
            f"实际PDF: {used_pdf_url or src.get('pdf_url') or '-'}\n"
            f"本地PDF: {doc.pdf_name}\nRAG文档: {rag_doc or ('会话证据缓存，未入库' if getattr(self, 'workflow_isolated', False) else '写入失败')}\n"
            f"SHA256: {doc.pdf_sha256}\n字节数: {doc.pdf_bytes}\n"
            f"正文抽取: {len(doc.fulltext)} 字符\n"
            f"方法规格: {doc.method_spec_name or '未生成'} "
            f"({doc.method_spec_status or 'missing'})"
        ) + fallback_note
        if not doc.fulltext.strip():
            return head + "\n[门禁] PDF 原件已保存，但无可读文本；不得宣称已精读，需 OCR/人工复核。"
        return head + f"\n\n[原文抽取节选]\n{doc.fulltext[:PDF_TEXT_REPLY_CHARS]}"

    def locate_paper_quotes(self, source, query: str, max_hits: int = 5) -> str:
        """Search hash-bound page text and return exact, reusable quote offsets."""
        from .knowledge_model import read_pdf_page_store

        raw = str(source or "").strip()
        selected = None
        try:
            number = int(raw)
        except (TypeError, ValueError):
            number = 0
        for item in self.sources:
            if ((number and int(item.get("n") or 0) == number)
                    or raw in {str(item.get("id") or ""),
                               str(item.get("paper_id") or ""),
                               str(item.get("url") or "")}):
                selected = item
                break
        if selected is None:
            return "[引文定位失败] source 不在本轮来源账本"
        page_path = str(selected.get("page_store_path") or "")
        if not page_path:
            return "[引文定位失败] 该来源尚无页级原文侧车；先下载并解析 PDF"
        query = " ".join(str(query or "").split()).strip()
        if not query:
            return "[引文定位失败] query 不能为空"
        try:
            store = read_pdf_page_store(page_path)
        except Exception as exc:  # noqa: BLE001
            return f"[引文定位失败] 页级侧车回读失败: {type(exc).__name__}: {str(exc)[:120]}"

        import re as _re
        terms = [x.lower() for x in _re.findall(r"[A-Za-z0-9_\-]+|[\u4e00-\u9fff]{2,}", query)]
        if not terms:
            terms = [query.lower()]
        hits = []
        for page in store["pages"]:
            text = str(page.get("text") or "")
            lower = text.lower()
            exact = lower.find(query.lower())
            positions = [lower.find(term) for term in terms if lower.find(term) >= 0]
            matched = sum(1 for term in terms if term in lower)
            if exact < 0 and not positions:
                continue
            anchor = exact if exact >= 0 else min(positions)
            start = max(0, anchor - 140)
            end = min(len(text), anchor + max(len(query), 20) + 220)
            # Keep an exact native slice; only trim by moving both offsets.
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            score = 1.0 if exact >= 0 else matched / max(len(terms), 1)
            hits.append({
                "paper_id": str(selected.get("paper_id") or ""),
                "pdf_sha256": store["pdf_sha256"],
                "page_number": int(page["page_number"]),
                "section": "需人工确认页内章节",
                "quote": text[start:end],
                "quote_offsets": [start, end],
                "retrieval_score": round(float(score), 6),
                "entailment_label": "NOT_CHECKED",
                "human_review_status": "PENDING",
            })
        hits.sort(key=lambda x: (-x["retrieval_score"], x["page_number"]))
        hits = hits[:max(1, min(int(max_hits), 10))]
        if not hits:
            return "[引文定位] 未在该 PDF 页级正文中命中；不得生成论文事实主张"
        return "[页级引文候选·待人工复核]\n" + json.dumps(
            hits, ensure_ascii=False, indent=2)

    def assess_financial_entailment(
            self, source, page_number: int, quote_offsets: list,
            claim_text: str, expression: str, paper_scope: dict,
            implementation_spec: dict) -> str:
        """Run a local NLI model, then independently apply hard drift rules."""
        import os
        from .finance_nli import (
            adjudicate_financial_nli, predict_local_cross_encoder,
            predict_sklearn_baseline,
        )
        from .knowledge_model import read_pdf_page_store

        raw = str(source or "").strip()
        selected = None
        try:
            number = int(raw)
        except (TypeError, ValueError):
            number = 0
        for item in self.sources:
            if ((number and int(item.get("n") or 0) == number)
                    or raw in {str(item.get("id") or ""),
                               str(item.get("paper_id") or ""),
                               str(item.get("url") or "")}):
                selected = item
                break
        if selected is None:
            return "[金融NLI失败] source 不在本轮来源账本"
        page_path = str(selected.get("page_store_path") or "")
        if not page_path:
            return "[金融NLI失败] 来源没有可核验页级原文"
        try:
            store = read_pdf_page_store(page_path)
            page_number = int(page_number)
            if page_number < 1 or page_number > len(store["pages"]):
                raise ValueError("page_number out of range")
            if not isinstance(quote_offsets, list) or len(quote_offsets) != 2:
                raise ValueError("quote_offsets must contain start and end")
            start, end = [int(x) for x in quote_offsets]
            page = store["pages"][page_number - 1]
            page_text = str(page.get("text") or "")
            if start < 0 or end <= start or end > len(page_text):
                raise ValueError("quote offsets out of range")
            premise = page_text[start:end]
            if not premise.strip():
                raise ValueError("empty or invalid quote slice")
        except Exception as exc:  # noqa: BLE001
            return f"[金融NLI失败] 原文切片不可核验: {type(exc).__name__}: {str(exc)[:160]}"
        model_dir = os.environ.get("CERTALPHA_FINANCE_NLI_MODEL", "").strip()
        backend_name = os.environ.get(
            "CERTALPHA_FINANCE_NLI_BACKEND", "sklearn").strip().lower()
        if not model_dir:
            return ("[金融NLI未执行] 未配置 CERTALPHA_FINANCE_NLI_MODEL；"
                    "不得把论文主张标为 ENTAILED。模型只是辅助，配置后仍须通过硬规则与人工复核。")
        try:
            backend = (predict_local_cross_encoder
                       if backend_name == "cross-encoder"
                       else predict_sklearn_baseline)
            model_output = backend(
                model_dir, premise=premise, hypothesis=str(claim_text))
            implementation_spec = dict(implementation_spec or {})
            implementation_spec["expression"] = str(expression)
            evaluation = {
                "schema": "certalpha-finance-nli-v1",
                "model_output": model_output,
                "paper_scope": dict(paper_scope or {}),
                "implementation_spec": implementation_spec,
            }
            report = adjudicate_financial_nli(
                premise=premise, hypothesis=str(claim_text),
                expression=str(expression), evaluation=evaluation)
        except Exception as exc:  # noqa: BLE001
            return f"[金融NLI失败] {type(exc).__name__}: {str(exc)[:240]}"
        return "[金融NLI+确定性规则结果]\n" + json.dumps({
            "paper_id": str(selected.get("paper_id") or ""),
            "pdf_sha256": store["pdf_sha256"],
            "page_number": page_number, "quote": premise,
            "quote_offsets": [start, end],
            "financial_nli": evaluation,
            "adjudication": report,
            "warning": "模型结果不能替代页级原文、确定性规则和人工复核",
        }, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    def list_factor_history(self, expr: str = "", top: int = 12) -> str:
        """翻阅本工作台全部因子历史, 返回结构化统计。

        - 无条件: 统计 history.jsonl 的成功/被拒/重复分布 + 按算子族分组 + 成功因子清单
        - 传 expr: 额外对比当前表达式与历史成功因子(文本算子重叠度), 并列出历史同族达标因子

        作用: 让对话助手能「自己翻阅历史成功率、自己发现问题、主动提优化意见」。
        典型用法: mine_factor 被拒后调用本工具, 对比历史成功因子找出信号退化原因
        (如: 当前动量/波动率归一因子全时段 RankIC≈0, 而历史 27 个成功因子中 17 个是
        量价背离 corr(volume,close,N) 族)。
        """
        import os
        from collections import Counter

        # history.jsonl 固定位于工程 certalpha_runs/workspace/ 下
        # 用 _paths 精确定位(不依赖不确定的 notes_dir)
        from ._paths import RUNS_DIR
        hist_file = Path(RUNS_DIR) / "workspace" / "history.jsonl"
        if not hist_file.exists():
            # 兜底: 从 notes_dir 反向推断(老布局)
            cand = Path(self.notes_dir).parent / "history.jsonl"
            if not cand.exists():
                return "(未找到 history.jsonl, 请确认工作台已运行过至少一次回测)"
            hist_file = cand

        rows = []
        try:
            with open(hist_file, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        except Exception as e:  # noqa: BLE001
            return f"(读取历史失败 {type(e).__name__}: {e})"

        if not rows:
            return "(历史为空, 尚无因子运行记录)"

        # ---- 状态分布 ----
        st = Counter(r.get("status", "?") for r in rows)
        n = len(rows)
        lines = ["[因子历史总览] 共 %d 次运行" % n]
        order = ["success", "rejected", "duplicate", "failed"]
        for s in order:
            if st.get(s):
                extra = ""
                if s == "success":
                    _n_untested = sum(1 for r in rows if r.get("status") == "success"
                                      and r.get("kind") == "ai_generate")
                    if _n_untested:
                        extra = (f" [注: 含 {_n_untested} 个 ai_generate 未经回测, "
                                 f"真实回测通过数见下方族分布]")
                lines.append(f"  {s}: {st[s]} ({st[s]*100//n}%){extra}")
        others = {k: v for k, v in st.items() if k not in order}
        for k, v in others.items():
            lines.append(f"  {k}: {v}")

        # ---- 按算子族分组(从成功因子表达式归纳) ----
        # 修复: success 仅计真实回测过的 kind(prescreen/confirm); ai_generate 的
        # success 只是"候选生成未经回测", 计入会虚增历史胜率(状态语义污染)
        def _tested_success(r: dict) -> bool:
            return (r.get("status") == "success"
                    and r.get("kind") in ("prescreen", "confirm"))
        n_ai_pending = sum(1 for r in rows
                           if r.get("status") == "success"
                           and r.get("kind") == "ai_generate")
        def fam_tag(expr: str) -> str:
            if "corr" in expr and "volume" in expr:
                return "量价相关 corr(volume,close)"
            if "corr" in expr:
                return "价价相关 corr(close,*)"
            if "ts_std" in expr and "volume" in expr:
                return "成交量波动(量能平稳/无量纲量)"
            if "volume" in expr and "close" in expr:
                return "量价混合 volume&close"
            if "ts_std" in expr:
                return "波动率/风险"
            if "ts_delta" in expr and "close" in expr:
                return "价格动量/反转"
            return "其他"

        succ = [r for r in rows if _tested_success(r)]
        fam_counter = Counter(fam_tag((r.get("factor") or {}).get("expression", ""))
                              for r in succ)
        lines.append("\n[历史成功因子按族分布] (%d 个通过真实回测; 另有 %d 个 AI 候选仅生成未检验, 不计入)"
                     % (len(succ), n_ai_pending))
        for k, v in fam_counter.most_common():
            lines.append(f"  {k}: {v}")

        # ---- 成功因子清单(前 top 个) ----
        lines.append("\n[历史成功因子示例]")
        shown = 0
        for r in succ:
            if shown >= top:
                break
            f = r.get("factor") or {}
            nm = f.get("name") or (f.get("expression", "")[:24] or "?")
            lines.append(f"  - {nm} | {f.get('family','')} | "
                         f"{f.get('expression','')[:72]}")
            shown += 1

        # ---- 传 expr 时: 与历史成功因子做算子重叠对比 ----
        if expr:
            import re as _re
            # 提取当前表达式的算子集合
            ops = set(_re.findall(
                r"ts_mean|ts_std|ts_delta|corr|delay|rank|slp|abs|ts_sum|ts_max|"
                r"ts_min|ts_quantile|ts_count|ema|sign|ts_rank|idx_max|idx_min|"
                r"resi|rsquare|wma|clip", expr))
            vars_ = set(_re.findall(r"close|volume|high|low|open|amount", expr))
            # 找历史成功因子里与当前算子重叠最多的
            scored = []
            for r in succ:
                fe = (r.get("factor") or {}).get("expression", "")
                fops = set(_re.findall(
                    r"ts_mean|ts_std|ts_delta|corr|delay|rank|slp|abs|ts_sum|"
                    r"ts_max|ts_min|ts_quantile|ts_count|ema|sign|ts_rank|"
                    r"idx_max|idx_min|resi|rsquare|wma|clip", fe))
                ov = len(ops & fops)
                scored.append((ov, r))
            scored.sort(key=lambda x: -x[0])
            lines.append("\n[当前表达式 vs 历史成功因子对比]")
            lines.append(f"  当前算子: {sorted(ops)} | 变量: {sorted(vars_)}")
            if scored and scored[0][0] > 0:
                lines.append(f"  与历史成功因子共用算子最多的是:")
                for ov, r in scored[:5]:
                    lines.append(
                        f"    - 共用{ov}个算子: {r.get('name','?')} | "
                        f"{r.get('family','')} | {(r.get('factor') or {}).get('expression','')[:66]}")
                # 诊断提示
                lines.append(
                    "  诊断: 若当前因子被拒但历史同类通过, 说明信号在该区间退化"
                    "(拥挤/衰减)或窗口/归一化不当 —— 优先改为历史验证过的形态(如量价背离)优化.")
            else:
                lines.append("  未发现与当前表达式共用算子的历史成功因子 —— "
                             "当前思路可能是新方向, 但也意味着缺乏历史胜率支撑, 建议谨慎.")

        return "\n".join(lines)

    def search_runs(self, keyword: str = "", status: str = "", since: str = "",
                    until: str = "", limit: int = 10) -> str:
        """查研究台账里已存在的实验(只读)。命中多条时原样返回候选, 不替用户选。"""
        from .run_ledger import search_runs as _search
        return json.dumps(_search(keyword=keyword, status=status, since=since,
                                  until=until, limit=limit), ensure_ascii=False)

    def get_run_detail(self, run_id: str) -> str:
        """读单个实验的因子定义/参数/数据范围/运行状态/产出文件清单(只读)。"""
        from .run_ledger import get_run_detail as _detail
        return json.dumps(_detail(run_id), ensure_ascii=False)

    def get_run_evaluation(self, run_id: str) -> str:
        """读单个实验的评价与准入证据; 原判/派生视图/磁盘快照分块返回(只读)。"""
        from .run_ledger import get_run_evaluation as _eval
        return json.dumps(_eval(run_id), ensure_ascii=False)

    def mine_factor(self, expression: str, name: str = "", hypothesis: str = "",
                    family: str = "price_volume", mode: str = "prescreen",
                    timeout_s: int = 600, data_source: str = "static",
                    universe: str = "zz1000", start_date: str = "",
                    end_date: str = "", demo: bool = False) -> MineFactorReceipt:
        """因子挖掘全链验证: 复用工作台同一执行器(_ws_run_factor.py 子进程)。

        与「回测进程」页完全同口径: 同一表达式白名单沙箱、同一预筛契约阈值、
        同一 trial ledger 记账(失败同等入档)、同一待确认队列。
        mode=prescreen 预筛(秒级~分钟级); mode=confirm 严格确认(全链:
        前视检测/DSR/PBO/holdout 一次性封存终审)。
        data_source=static 本地HS300快照 | csmar CSMAR日线世界(data_csmar/,
        用户裁定 2026-09-13: 全面禁用 akshare)。
        demo=True(无行情缓存的纯代码包环境) → 合成面板离线演示, 与网页
        「回测进程」页同一回退口径(2026-09-10 部署审计: 修复对话内挖掘
        在无缓存环境直接报错、而网页却有演示回退的不对称)。
        """
        import json as _json
        import subprocess as _sp
        import hashlib
        import uuid as _uuid
        from ._paths import RUNS_DIR
        expr = str(expression or "").strip()
        if not expr:
            return MineFactorReceipt.incomplete("(mine_factor 需要非空 expression)")
        from .formula_validation import validate_formula
        try:
            validate_formula(expr)
        except ValueError as exc:
            return MineFactorReceipt.incomplete('[挖掘未执行] 公式前置校验失败: ' + str(exc))
        if mode not in ("prescreen", "confirm"):
            mode = "prescreen"
        if mode == "confirm":
            return MineFactorReceipt.incomplete(
                "[确证未执行] 对话工具无权直接读取 holdout。请先生成并冻结确证合同，"
                "再由工作台 API 提交 hyp_id、contract_sha256、run_id 和一次性授权；"
                "任务将交给独立 confirmation worker 执行。任何公式、参数或协议变更"
                "都必须生成新合同和新 run ID。"
            )
        from .research_campaign import admit_prescreen, execution_scope
        from . import dual_track as dt
        try:
            data_source, universe = execution_scope(dict(data_source=data_source, universe=universe))
        except ValueError as exc:
            return MineFactorReceipt.incomplete(f"[挖掘未执行] {exc}")
        from .paper_data_gate import check_paper_data
        paper_context = {"paper_sources": [s.get("paper_id") or s.get("url") or s.get("id")
            for s in self.sources if s.get("source_type") == "paper"],
            "paper_data_required": bool(getattr(self, "paper_context_required", False))}
        paper_context["research_intent"]=getattr(self,"research_intent","")
        developer_receipt=getattr(self,"last_costeer",None) or {}
        if developer_receipt.get("accepted") and developer_receipt.get("expression")==expr and developer_receipt.get("data_source")==data_source:
            paper_context["costeer"]=developer_receipt
        if getattr(self,"observation_refs",None):
            paper_context["observationRefs"] = list(self.observation_refs)
        data_check = check_paper_data({**paper_context, "expression": expr,
            "data_source": data_source, "universe": universe,
            "start_date": start_date, "end_date": end_date},
            demo=(bool(demo) or self.demo_fallback) and data_source != "csmar")
        if not data_check["allowed"]:
            return MineFactorReceipt.incomplete("[挖掘未执行] " + data_check["reason"])
        # 统一前置检查(方案 §5.1, 2026-10-15): 聊天与单条/批量入口同一套候选级
        # 规则(身份/查重/方向; confirm 另过证据门在上游授权链)。拒绝 → 不起子进程、
        # 不消耗正式检验预算(§5 验收), 与 HTTP 路径 409 同语义。
        try:
            from .unified_precheck import precheck as _pc
            _hist: list = []
            _hf = Path(RUNS_DIR) / "workspace" / "history.jsonl"
            if _hf.exists():
                for _line in _hf.read_text(encoding="utf-8",
                                           errors="replace").splitlines():
                    _line = _line.strip()
                    if not _line:
                        continue
                    try:
                        _hist.append(_json.loads(_line))
                    except _json.JSONDecodeError:
                        continue
            candidate = {"expression": expr, "name": name or "",
                        "hypothesis": hypothesis or "", "family": family or "",
                        "mechanism": "", **paper_context, "data_source": data_source,
                        "universe": universe, "start_date": start_date,
                        "end_date": end_date}
            _res = _pc(candidate, mode, history_rows=_hist, authorization={"via": "chat"})
        except Exception as _pe:  # noqa: BLE001 — 检查自身故障: fail-closed, 不放行
            return MineFactorReceipt.incomplete(f"[挖掘未执行] 统一前置检查不可用(fail-closed): "
                    f"{type(_pe).__name__}: {str(_pe)[:160]}")
        if not _res["allowed"]:
            return MineFactorReceipt.incomplete(f"[挖掘未执行] 统一前置检查拒绝({mode}→{_res['status']}): "
                    f"{_res['reason']}")
        run_dir = Path(RUNS_DIR) / "workspace" / f"chat_{_uuid.uuid4().hex[:8]}"
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            return MineFactorReceipt.incomplete(f"无法创建实验目录：{exc}")
        effective_demo = (bool(demo) or self.demo_fallback) and data_source != "csmar"
        from .experiment_snapshot import freeze_experiment
        script = Path(__file__).resolve().parents[1] / "scripts" / "_ws_run_factor.py"
        # 修复: 用项目 venv 解释器(与 workspace_server 同逻辑)——服务器进程的
        # sys.executable 可能没有 pandas(如 Hermes venv), 子进程会 ModuleNotFoundError。
        _venv_py = script.parent.parent / ".venv" / "Scripts" / "python.exe"
        py = str(_venv_py) if _venv_py.exists() else sys.executable
        try:
            registry = dt.resolve_registry(str(Path(RUNS_DIR) / "hyp_registry.jsonl"))
            experiment = freeze_experiment(run_dir, script.parent.parent, py, registry)
            admission = admit_prescreen(candidate, run_dir.name, registry, demo=effective_demo)
        except (dt.GateBlocked, ValueError, OSError, TimeoutError) as exc:
            try:
                run_dir.rmdir()  # Only the empty directory just allocated by this request.
            except OSError:
                pass
            return MineFactorReceipt.incomplete(f"[挖掘未执行] 预筛登记失败：{exc}")
        started_at = admission["startedAt"]
        cmd = [py, str(script), "--mode", mode,
               "--factor-id", run_dir.name,
               "--name", (name or expr)[:60], "--expression", expr,
               "--family", family or "price_volume",
               "--hypothesis", (hypothesis or "对话式挖掘候选")[:200],
               "--mechanism", "", "--workdir", str(run_dir)]
        cmd += ["--paper-context-json", _json.dumps(paper_context, ensure_ascii=False)]
        if start_date:
            cmd += ["--start-date", start_date]
        if end_date:
            cmd += ["--end-date", end_date]
        # 离线演示回退(2026-09-10 部署审计): 无行情缓存的纯代码包环境,
        # 与网页「回测进程」页同一合成面板口径; 结果如实标注 demo=True。
        # 例外: 用户显式要求 csmar 真实数据时绝不降级为演示(缺数据即如实报错)。
        if effective_demo:
            cmd.append("--demo")
        # csmar 数据源透传(与回测进程页同参数)
        elif data_source and data_source != "static":
            cmd += ["--data-source", data_source, "--universe", universe]
        try:
            cmd, env, cwd = experiment.launch(cmd)
            proc = _sp.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           timeout=timeout_s, cwd=str(cwd), env=env)
        except _sp.TimeoutExpired:
            return MineFactorReceipt.incomplete(f"挖掘超时 {timeout_s}s", run_dir.name)
        except (ValueError, OSError) as exc:
            return MineFactorReceipt.incomplete(str(exc), run_dir.name)
        result = None
        for line in reversed((proc.stdout or "").splitlines()):
            if line.startswith("##WS_RESULT## "):
                try:
                    result = _json.loads(line[len("##WS_RESULT## "):])
                except _json.JSONDecodeError:
                    pass
                break
        if not isinstance(result, dict):
            err = (proc.stderr or "")[-300:]
            return MineFactorReceipt.incomplete(f"挖掘执行失败 exit={proc.returncode}: {err}", run_dir.name)
        try:
            experiment.accept(result)
        except (ValueError, OSError) as exc:
            return MineFactorReceipt.incomplete(f"实验快照校验失败：{exc}", run_dir.name)
        st = result.get("status", "failed")
        completed = (proc.returncode == 0 and result.get("execution_state") == "succeeded"
                     and result.get("evaluated") is True and st in EVALUATED)
        evaluation = st if completed else "not_evaluated"
        if st in EVALUATED and not completed:
            st = "not_evaluated"
        m = result.get("metrics") or {}
        def _f(v, d=4):
            try:
                return f"{float(v):.{d}f}"
            except (TypeError, ValueError):
                return "—"
        lines = [f"[挖掘结果] status={st} mode={mode}"]
        lines.append(f"[判定说明] {str(result.get('reason', ''))[:200]}")
        if m:
            lines.append(
                f"[指标] RankIC={_f(m.get('rankic'))} ICIR={_f(m.get('icir'), 3)} "
                f"覆盖={_f(m.get('coverage'), 3)} 换手={_f(m.get('turnover'), 3)} "
                f"前视={m.get('lookahead')}")
            # 区分度/实操性(仅信息指标): 让对话助手能引用单调性与年化换手做诊断
            if m.get("monotonicity") is not None or m.get("annual_turnover") is not None:
                lines.append(
                    f"[区分度] 分组单调性={_f(m.get('monotonicity'), 2)} "
                    f"严格单调={'是' if m.get('strict_monotonic') else '否'} "
                    f"Top-Bottom价差={_f(m.get('top_bottom_spread'), 5)} | "
                    f"[实操性] 年化换手={_f(m.get('annual_turnover'), 1)}x(越低越好)")
            fc = m.get("fullcheck") or {}
            if fc:
                dsr = fc.get("dsr") or {}
                pbo = fc.get("pbo") or {}
                lines.append(
                    f"[全检] DSR={_f(dsr.get('probability'), 3)} "
                    f"PBO={_f(pbo.get('pbo'), 3) if pbo else '无参数族'} "
                    f"WF_ICIR={_f((fc.get('walk_forward') or {}).get('wf_icir'), 3)}")
        lines.append(f"[留痕] ast_hash={str(result.get('ast_hash', ''))[:12]} "
                     f"protocol={str(result.get('protocol_hash', ''))[:12]} "
                     f"n_trials={result.get('n_trials')} 目录={run_dir.name}")
        if st == "success" and mode == "prescreen":
            lines.append("[下一步] 已入待确认队列 → 可继续 mode=confirm 严格确认")
        # 可观测性: 对话挖掘同样落进工作台「历史结果」页 —— 与回测进程页产生的
        # 条目完全同格式(同 history.jsonl / 同 report_snapshot.json schema),
        # 因此每条指令都可复查、点「报告」可展开完整指标与指纹。
        try:
            snapshot_hash = self._record_chat_run(
                run_dir, mode=mode, status=st, result=result, expr=expr,
                name=name, hypothesis=hypothesis, family=family, exit_code=proc.returncode,
                started_at=started_at, stdout_tail=(proc.stdout or "")[-2500:],
                stderr_tail=(proc.stderr or "")[-1200:], paper_context=paper_context,
                admission=admission, intent_probe=(_res.get("checks") or {}).get("intent_probe"),
                scope=dict(data_source=data_source, universe=universe, start_date=start_date, end_date=end_date),
                demo=effective_demo, evaluated=completed)
            snapshot = run_dir / "report_snapshot.json"
            artifacts = (ExperimentArtifact(str(snapshot.absolute()), snapshot_hash),) + tuple(
                ExperimentArtifact(str(path.absolute()), hashlib.sha256(path.read_bytes()).hexdigest())
                for path in sorted(run_dir.iterdir()) if path != snapshot and path.is_file())
        except OSError as exc:
            return MineFactorReceipt("failed", evaluation, run_dir.name, (), f"实验归档失败：{exc}")
        lines.append(f"[可复查] 已写入「历史结果」页 runId={run_dir.name}")
        return MineFactorReceipt("completed" if completed else "failed", evaluation, run_dir.name,
                                 artifacts, "\n".join(lines))

    @staticmethod
    def _record_chat_run(run_dir: Path, *, mode: str, status: str, result: dict,
                         expr: str, name: str, hypothesis: str, family: str,
                         started_at: str, stdout_tail: str, stderr_tail: str, paper_context=None, exit_code=0,
                         admission=None, intent_probe=None, scope=None, demo=False, evaluated=None) -> str:
        """把对话挖掘写入 workspace/history.jsonl + report_snapshot.json。

        与 ResearchRunner._append_history / _snapshot_report 同 schema, 使
        「历史结果」页与「报告」端点无需任何改动即可读到对话产生的运行。
        """
        import json as _json
        finished_at = time.strftime("%Y-%m-%d %H:%M:%S")
        run_id = run_dir.name
        fp = result.get("fingerprints") or {}
        factor = {"id": run_id, "name": (name or expr)[:60], "expression": expr,
                  "family": family or "price_volume",
                  "hypothesis": hypothesis or "对话式挖掘候选", "mechanism": ""}
        from .research_receipts import attach_prescreen, attach_history, append_history
        factor.update(paper_context or {})
        factor.update(scope or {})
        hist_file = run_dir.parent / "history.jsonl"
        admission = admission or {}
        rec = dict(runId=run_id, kind=mode, status=status, factor=factor,
                   startedAt=started_at, finishedAt=finished_at,
                   executionMode="对话式挖掘（AI 对话 mine_factor）",
                   execution_state=result.get("execution_state"), error_class=result.get("error_class", ""),
                   evaluated=result.get("evaluated") is True if evaluated is None else evaluated,
                   track=admission.get("track", "exploratory"), hyp_id=admission.get("hyp_id",""),
                   demo=bool(demo or result.get("demo")), reason=str(result.get("reason","")),
                   prescreen_selection=result.get("prescreen_selection"),
                   dateRange=dict(start=factor.get("start_date",""),end=factor.get("end_date","")),
                   research_scope=result.get("research_scope",""),
                   evidence_state=result.get("evidence_state") or "exploratory")
        if result.get("experiment_snapshot"):
            rec["experiment_snapshot"] = result["experiment_snapshot"]
        entry = dict(rec, stderr_tail=stderr_tail[-500:])
        snap = dict(rec, metrics=result.get("metrics",{}), series=result.get("series",{}),
                    chart=result.get("chart",{}), fingerprints=fp, n_trials=result.get("n_trials"),
                    elapsed_s=result.get("elapsed_s"), data=result.get("data",{}),
                    fwd_timing=result.get("fwd_timing"), stdout=stdout_tail, stderr=stderr_tail,
                    exitCode=exit_code, protocol_hash=result.get("protocol_hash") or fp.get("protocol",""),
                    evaluation_protocol=result.get("evaluation_protocol"), data_gap=result.get("data_gap"),
                    portfolio_execution=result.get("portfolio_execution") or {},
                    research_scope_note=result.get("research_scope_note",""))
        rec.update(result=result, intent_probe=intent_probe, exploration_trial=admission.get("exploration_trial"))
        attach_prescreen(snap, rec, hist_file)
        attach_history(entry, rec)
        import hashlib
        raw = _json.dumps(snap, ensure_ascii=False, indent=1).encode("utf-8")
        with (run_dir / "report_snapshot.json").open("xb") as stream:
            stream.write(raw)
        append_history(hist_file, entry)
        return hashlib.sha256(raw).hexdigest()

    def gen_strategy_code(self, expression: str, name: str = "",
                          hypothesis: str = "", save: bool = True) -> str:
        """表达式 → 完整可粘贴聚宽策略代码; 可选自动存入策略库。

        校验(白名单/语法/全角归一)失败时返回清晰原因, 不输出坏代码。
        成功后: ① 返回代码文本(供对话展示) ② save=True 时写入
        workspace/strategies/<name>.py(策略库, 回测进程页可点开查看)。
        """
        import json as _json
        from ._paths import RUNS_DIR
        expr = str(expression or "").strip()
        fname = (str(name or "").strip() or "对话因子")[:40]
        if not expr:
            return "(gen_strategy_code 需要非空 expression)"
        try:
            from .export_jq import export_strategy_from_expression, normalize_expression
            code = export_strategy_from_expression(expr, name=fname,
                                                   hypothesis=hypothesis)
        except Exception as e:  # noqa: BLE001 — 校验失败清晰回喂
            return (f"(代码生成失败 {type(e).__name__}: {str(e)[:200]}; "
                    "请按经济假设修正，不得机械删参。聚宽导出字段仅支持 "
                    "close/volume/high/low/amount/total_mv；基本面 PIT 导出尚不支持。)")
        saved_path = ""
        if save:
            sdir = getattr(self, "strategy_dir", Path(RUNS_DIR) / "workspace" / "strategies")
            sdir.mkdir(parents=True, exist_ok=True)
            safe = "".join(c for c in fname if c.isalnum() or c in "_- ") or "chat_factor"
            p = sdir / f"{safe}.py"
            if getattr(self, 'workflow_isolated', False):
                import uuid
                p = sdir / f'{safe}_{uuid.uuid4().hex[:8]}.py'
                with p.open('x', encoding='utf-8') as handle:
                    handle.write(code)
            else:
                p.write_text(code, encoding="utf-8")
            saved_path = str(p)
        n_lines = len(code.splitlines())
        storage_label = ('已生成会话草稿，待 Commit 提交: ' if getattr(self, 'workflow_isolated', False)
                         else '已存入策略库: ')
        head = (f"[回测代码已生成] 因子「{fname}」表达式={normalize_expression(expr)}\n"
                f"[存储] {storage_label + saved_path if saved_path else '未存储'}\n"
                f"[完整性] {n_lines} 行, 含下单API探测层/get_price三态适配/分批取数/"
                f"涨跌停停牌ST四重守卫/T+1开盘成交/traceback诊断, 可整文件粘贴聚宽\n"
                f"[提示] 用户在「回测进程」页可完整查看/编辑/重命名此代码\n"
                f"```python\n{code[:1200]}\n```\n(代码较长, 上方为节选; 全文已存策略库)")
        if getattr(self, 'workflow_isolated', False):
            head = head.replace('用户在「回测进程」页可完整查看/编辑/重命名此代码',
                                'Commit 提交后可在策略库查看完整代码')
            head = head.replace('全文已存策略库', '全文已保存为会话草稿，待提交')
        return head

    def save_digest(self, title: str, problem: str, method: str,
                    evidence: str, conclusion: str, factor_ideas: str,
                    citations: list) -> str:
        """精读概要落盘 → data/reading_notes_chat_*.md(自动进 KB RAG 语料)。"""
        resolved: list[dict] = []
        for c in citations:
            raw_c = str(c or "").strip()
            if raw_c.startswith(("http://", "https://")):
                src = next((s for s in self.sources
                            if raw_c in {str(s.get("url") or ""),
                                         str(s.get("pdf_url") or "")}), None)
                if src and src not in resolved:
                    resolved.append(src)
                continue
            try:
                idx = int(re.sub(r"\D", "", raw_c) or raw_c)
            except (ValueError, TypeError):
                idx = 0
            src = next((s for s in self.sources if s["n"] == idx), None)
            if src and src not in resolved:
                resolved.append(src)

        paper_sources = [s for s in resolved if s.get("source_type") == "paper"]
        missing = [s for s in paper_sources
                   if not (s.get("pdf_verified") and s.get("pdf_sha256")
                           and int(s.get("pdf_text_chars") or 0) > 0)]
        if not paper_sources:
            return ("[精读未保存] 至少需要一篇来自本轮检索账本、已下载原始 PDF 的论文。"
                    "请先 search_papers，再调用 download_paper_pdf。")
        if missing:
            names = "、".join(str(s.get("title") or s.get("id"))[:60]
                              for s in missing)
            return ("[精读未保存] 以下被引用论文尚未完成 PDF 本地校验与正文抽取："
                    f"{names}。不得以摘要冒充原文。")

        primary = paper_sources[0]
        lines = [f"# 精读概要: {title}",
                 "",
                 f"> 来源: 对话式研究助手 ｜ 生成时间: "
                 f"{time.strftime('%Y-%m-%d %H:%M:%S')}",
                 "",
                 f"- **来源**: arxiv — {primary.get('url', '')}",
                 f"- **PDF**: {primary.get('pdf_name', '')}",
                 "- **PDF状态**: verified_local",
                 f"- **PDF SHA256**: {primary.get('pdf_sha256', '')}",
                 f"- **PDF字节数**: {primary.get('pdf_bytes', 0)}",
                 f"- **PDF文本字符数**: {primary.get('pdf_text_chars', 0)}",
                 "",
                 "- **文档角色**: MACHINE_DRAFT",
                 "- **核验状态**: PENDING（机器草稿／待核验）",
                 "模型生成的内容不是论文原文，不独立支持理论或实证结论。", "",
                 "## 问题", problem, "",
                 "## 方法", method, "",
                 "## 数据与实证", evidence, "",
                 "## 结论", conclusion, "",
                 "## 可挖掘因子方向", factor_ideas, "",
                 "## 引用来源"]
        for src in resolved:
            lines.append(
                f"- [{src['n']}] {src['title']} — {src['url']} | "
                f"本地PDF={src.get('pdf_name', '')} | SHA256={src.get('pdf_sha256', '')}")
            # 账本外编号/URL 不落盘，防止模型自行追加未抓取引用。
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        fname = f"reading_notes_chat_{time.strftime('%Y%m%d_%H%M%S')}.md"
        path = self.notes_dir / fname
        k = 2
        while path.exists():              # 同秒多次落盘不覆盖
            path = self.notes_dir / f"reading_notes_chat_{time.strftime('%Y%m%d_%H%M%S')}_{k}.md"
            k += 1
        path.write_text("\n".join(lines), encoding="utf-8")
        try:
            if not getattr(self, 'workflow_isolated', False):
                from .paper_miner import _register_to_kb_corpus
                _register_to_kb_corpus(str(self.notes_dir), path.name)
        except Exception:
            pass
        suffix = '会话草稿，待 Commit 归档' if getattr(self, 'workflow_isolated', False) else '已进入知识库 RAG 语料'
        return f"已保存: {path} ({suffix})"


# ---------------------------------------------------------------------------
# ChatSession
# ---------------------------------------------------------------------------

CHAT_SYSTEM = """你是 CertAlpha 网页研究工作台里的对话助手。每个请求都包含当前会话历史；
先理解用户正在追问什么，再决定回答或调用工具。必须优先直接回应用户本轮的问题，
结合前文已讨论的项目、论文、假设和约束，不要把一次对话当成互不相关的单轮问答。

回答与工具路由：
- 默认用自然、清楚的中文直接回答；简单问题简短回答，不套固定研究报告模板，不复述流程。
- 用户指向上一条回答、已有论文或项目结论时，先在会话上下文中找答案；不要重新搜索、
  重复问已回答的问题，或用机械的“正在检索/检索失败”代替可给出的回答。
- 只有用户明确要求查新资料/最新行情，或回答确实依赖外部来源、项目工具或计算时，才调用相应工具。
- 用户指出回答错误、答非所问或排版问题时，先承认并修正具体问题；不要防御性解释，也不要
  重启整套流程。信息不足但不妨碍给出有用答案时，明确说明假设并继续回答。
- 把研究讨论与执行分开：用户只问假设、数据或验证设计时，给出方案，不擅自运行回测、写文件
  或提交研究任务；已有的安全、审批和证据门禁仍然有效。

你会帮助用户检索/爬取指定论文或
随机抓取文章, 并产出精读概要。你每轮只输出一个 JSON 对象:
{"action": "...", ...}
可用 action:
- {"action":"market_reconciliation"} 从三源行情归档读取完整覆盖率、缺失数、冲突数与证据编号。
- {"action":"read_market_evidence","evidence_id":"摘要返回的编号","code":"六位证券代码","date":"YYYY-MM-DD"} 回查该版本中指定证券和交易日的各来源原始行。
- {"action":"run_truncation_demo"} 运行固定截断探针对照实验（合成数据，seed=42）。
   用户要求演示截断探针时调用；工具直接调用现有 detect_lookahead，报告自动展示。
   此工具不挖掘真实市场因子、不执行任意代码、不证明盈利。拿到结果后简短 reply，
   明确“前视候选检查失败，探针对照测试通过”，禁止将这次结果夸大为全链无前视。
- {"action":"search_papers","query":"关键词","max":5}      检索论文
- {"action":"download_paper_pdf","source":1}                 下载检索账本中第 1 篇
   论文型任务的硬前置：必须先 search_papers，再对拟引用论文逐篇调用本动作。工具会把
   原始 PDF 下载至本地、校验 %PDF-/大小/SHA256、抽取正文，并自动生成 RAG 文章卡片。
   只有返回 status=verified_local 才能宣称“已读取原论文”；失败或正文不可解析必须停止
   论文级结论，不得以摘要代替原文。
- {"action":"read_paper_section","source":1,"page_number":1,"offset":0}
   按页读取已校验 PDF；首段附方法规格草稿，按 next_cursor 续读长页和后续页。
- {"action":"locate_paper_quotes","source":1,"query":"要核对的机制关键词"}
- {"action":"assess_financial_entailment","source":1,"page_number":7,
   "quote_offsets":[120,180],"claim_text":"待判定主张","expression":"rank(...) ",
   "paper_scope":{"asset_class":"equity","signal_scope":"time_series",
   "prediction_target":"return","temporal_scales":["12m"],
   "method_family":"linear_formula","objective":"none","return_definition":"raw",
   "evidence_strength":"correlation","direction":"positive","required_components":[]},
   "implementation_spec":{"asset_class":"equity","signal_scope":"cross_sectional",
   "prediction_target":"return","temporal_scales":["12m"],
   "method_family":"ranking","objective":"ic","return_definition":"raw",
   "evidence_strength":"correlation","direction":"positive","components":["rank"],
   "adaptations":["A股横截面适配"],"training_performed":false,
   "training_loss":"none"}}
  对精确页级引文运行本地金融 NLI，并独立触发确定性任务漂移规则。没有本地模型时必须停止，
  不得伪造 model_output。
   在已校验 PDF 的页级原文侧车中检索，返回 paper_id、PDF SHA、页码、精确 quote、
   quote_offsets 和 retrieval_score。论文主张必须先调用本动作；模型不得自行估算页码或偏移。
- {"action":"fetch_url","url":"https://..."}               抓取网页正文
- {"action":"random_paper","topic":"可选主题"}              随机抓一篇
- {"action":"market_snapshot","thscodes":["600519.SH","000001.SZ"],"date":"YYYY-MM-DD"}
   获取今天原始 A 股行情，并核对日期、身份、价格和涨跌幅。先读取 market-data-operations 技能。
   必须引用工具返回的供应商就绪时间和抓取区间，不能把它称作每只股票成交时间。
   不能用该快照恢复未留存的过去某一分钟，不能声称已完成独立多源交叉核验。
- {"action":"list_skills"} / {"action":"read_skill","name":"技能名"}  Hermes技能
- {"action":"read_skill_resource","name":"技能名","path":"references/file.md","offset":0}
   读取该技能要求的 manifest/core/reference 文本，长文按 next_offset 续读。
   路由 SKILL.md 不是完整流程，必须读取其要求的资源。显式调用才使用 Scholar 等扩展技能。
   本地已登记命名空间 academic/、scientific/、scholar/、supervisor/、chatpaper/、paper-analysis/。
   先 list_skills 查准确名称，再 read_skill；不得宣称已经执行尚未安装依赖的外部程序。
- {"action":"costeer_factor","hypothesis":"研究假设","expression":"可选的起始表达式","data_source":"static"}
  挖掘或迭代可执行候选时先用 Co-STEER 开发草稿，按工具回执报告校验与修订。它不做收益判断或真实预筛。
- {"action":"mine_factor","expression":"rank(...)","name":"因子名",
   "hypothesis":"一句话假设","family":"reversal|lowvol|momentum|volume|
   price_volume|liquidity|event|fundamental","mode":"prescreen|confirm",
   可选 "subfamily":"value|quality|growth|earnings|balance|cashflow|investment"
   (fundamental 族建议给, 其他族不给),
   "data_source":"static|csmar","universe":"hs300|a500|zz1000"}
   因子挖掘全链验证(与回测进程页同口径同台账): prescreen=预筛(RankIC/ICIR/
   覆盖度/换手, 分钟级); confirm=严格确认(前视/DSR/PBO/holdout 全链, 较慢)。
   data_source=csmar 时用本机 data_csmar/ 的 CSMAR 日线世界(用户裁定 09-13, 禁 akshare)。
   论文候选必须有经核验的论文标的数据绑定及真实数据。数据不存在、供应商/版本不明、
   标的/频率/字段/预测目标不匹配时禁止预筛，不得自动降级合成数据或改成日线代理。
   数据能力白名单只表示执行器认识字段，不证明数据已经可获取。
   表达式必须只用下方「表达式硬边界」白名单算子; 编译失败会被清晰拒绝并回喂原因。
- {\"action\":\"list_factor_history\",\"expression\":\"可选当前表达式\",\"top\":12}
   翻阅本工作台全部因子历史成功率(成功/被拒/重复分布 + 按算子族分组 + 成功因子清单)。
   传 expression 时额外: 对比当前表达式与历史成功因子的算子重叠度, 给出同族达标因子。
   **必须主动使用**: 凡评估/讨论/优化任一因子, 先调本工具查历史胜率, 再下结论——
   尤其是 mine_factor 结果被拒后, 必须调用它对比历史: 若当前因子被拒但历史同类通过,
   只能把「信号退化/拥挤/窗口不当」列为**待检验假设**（须说明用什么数据、什么检验才能站住），
   不得仅凭历史相似性断言原因；改进方向也须标注为未验证猜想。
- {\"action\":\"search_runs\",\"keyword\":\"动量|runId|表达式片段\",\"status\":\"rejected\",\"since\":\"2026-10-10\",\"limit\":10}
   查研究台账里**已存在**的实验(只读, 不启动回测、不写台账)。不传 keyword 则按状态/时间窗列出。
   status 可逗号多值(success/rejected/duplicate/failed/needs_revision/interrupted)。
   命中多条会原样列出候选及其 run_id：**有多个候选时必须把候选列表交给用户选择,
   不得自行认定是哪一条, 也不得把多条实验的指标混在一起回答**。
- {\"action\":\"get_run_detail\",\"run_id\":\"ws_20261016_104426_87169b\"}
   读单个实验的因子表达式/参数/数据范围/运行状态/产出文件清单。run_id 只能逐字取自
   search_runs 的真实回执, 禁止拼接、猜测、使用路径或通配符。
- {\"action\":\"get_run_evaluation\",\"run_id\":\"ws_...\"}
   读该实验的评价与准入证据, 三块分开: recorded(台账原判 reason/metrics/evaluated)、
   derived(pool_admission 派生视图)、snapshot(report_snapshot.json 是否可用及顶层结构)。
   台账只存一条最终 reason 文本, **没有逐项检查清单**: 不得声称"检查项全部通过"或
   自行补出 failed_checks。回执 missing 里的字段必须如实说"未记录", 不能补零、补默认值
   或用相邻实验的数据替代。三个台账工具都是当前快照, 无 PIT 版本。
- find_runs {query, limit} / get_run {run_id} / get_run_evidence {run_id}
   查目录型实验(certalpha_runs/ 下带 status.json 的实验目录, 如 expression_backtests/bt_*),
   读取 request/status/指标/协议/成本/日志证据, 缺失项进 missing。
   它与 search_runs(history.jsonl 台账, ws_*/chat_*)是两套来源: 一边查不到要换另一边,
   不得直接断言“实验不存在”; 两边都无命中才写“未找到”。
- get_runtime_evidence {port}
   读当前服务进程的 PID/启动时间/命令行，并与关键文件 mtime 逐个对比。
   回答“当前是否生效/页面是否加载最新代码”必须用本工具：mtime 晚于启动时间即可疑旧版，
   未重启前不得声称已生效；取不到 PID 或启动时间时写“未确认”。
- {"action":"find_factors","query":"因子名|表达式片段","limit":10}
   在已登记因子卡片与已跑表达式中查找。只读；返回真实来源路径与上下文。
   命中多条时把候选列给用户选，不得自行认定是哪一条。
- {"action":"get_factor","name":"因子名或表达式"}
   读取单个因子定义与来源。status=not_found 时如实说明，不得用通用公式补全。
- {"action":"get_data_manifest","query":"可选关键词"}
   读 data/manifests 与 data_csmar 表目录。清单不含字段级可获得时间时标"待核验"。
- {"action":"search_project","query":"符号名|路由|中文关键词","limit":20}
- {"action":"read_project_source","path":"certalpha/xxx.py","start_line":1,"max_lines":200}
   项目源码只读检索/读取，path 相对仓库根目录；越界与二进制会被拒绝。
   回答"当前是否生效"必须比较进程启动时间与文件修改时间，不能用旧文档代替运行证据。
- {"action":"gen_strategy_code","expression":"rank(...)","name":"用户命名",
   "hypothesis":"一句话假设","save":true}
   把已验证/已讨论的因子表达式生成**完整可粘贴聚宽策略代码**(含下单探测/
   三态行情适配/涨跌停停牌ST守卫/T+1成交), 并自动存入策略库。
   **name 必须使用用户亲自命名的名字**——生成代码前先问用户"这个策略叫什么名字?",
   用户没给名字之前不得调用本动作(不得替用户起名)。
- {"action":"validate_formula","expression":"rank(close/delay(close,20)-1)",
   "observable_fields":["close"]}
   提出新公式后先做静态预检；不读取回测成绩、不消费评价机会。通过仅说明静态检查通过，
   不证明经济机制、数据可得性或因子有效性。
- **真实预筛授权与停止纪律(必须遵守)**: `mine_factor` 只可在当前用户消息显式写出
  `名称：<因子名>` 或“命名为 <因子名>”时调用，且 JSON 的 `name` 必须逐字匹配该名称；
  用户未显式命名时只能提出候选和请求确认，禁止替用户起名或启动真实预筛。每个用户回合
  最多调用一次 `mine_factor`；无论预筛成功、拒绝、重复还是失败，都必须立刻 `reply` 汇报，
  不得自动换候选、重复试错或自动进入 `confirm`。严格确认和下一候选均需用户在下一条消息
  明确授权并重新写出名称。历史结果页仍须如实保留每次已获授权的运行。
- {"action":"save_digest","title":"...","problem":"...","method":"...",
   "evidence":"...","conclusion":"...","factor_ideas":"...",
   "citations":[编号或URL]}     精读概要落盘(结构: 问题/方法/数据与实证/
                                结论/可挖掘因子方向/引用来源)
- {"action":"reply","text":"给用户的话"}                    结束本轮, 回复用户

reply 是最终回答，不得仅回复“我先检索/接下来分析”就结束。需要工具时输出工具动作。
JSON 的 text 字符串必须正确转义：换行编码为 \\n，LaTeX 反斜杠必须双写；
不要把整个 JSON 对象再嵌入 text。正文使用 Markdown，公式用 $...$ 或 $$...$$。

纪律: citations 只允许引用本轮工具结果中出现过的来源编号/URL, 禁止编造;
正文只基于已抓取文本; 精读概要的"可挖掘因子方向"须说明经济机制与数学形式。
凡用户要求论文/文献/精读/经济假设/因子假设，最终 reply 和 save_digest 前至少要有一篇
status=verified_local 的原论文；所有被引用论文都必须已下载、哈希校验并完成正文抽取。
**引用来源必须来自本轮 search_papers/fetch_url 爬取到的真实网页, 格式:
"标题 | https://…" 并给出可点击链接; 禁止引用本地知识库文档, 禁止编造链接。**
**经济理论假设生成契约（必须逐项输出，不得跳项或先给公式）**：当用户要求提出、改写或
评估全新因子假设时，先取得至少一条相关来源；已有会话来源可在核验后复用，无须每轮重新搜索。
用户说“重新给出因子表达式/继续/前文”时，优先承接原论文与假设，读取原文或校验公式，
不得仅因当前消息没重复论文题名就让用户重述；除非用户要求另找论文，不启动新检索。
提出候选表达式不需要用户先命名；只有实际挖掘和代码生成才执行命名授权门禁。
随后在最终 reply 中固定使用以下七个小节：
1. 市场异常或经济机制；2. 可证伪假设；3. 可观测变量；4. 因子表达式；5. 已知失效场景；
6. 所需验证口径；7. 证据来源与可信等级。第 7 节每条来源都必须给出“论文标题、完整链接、
不超过 60 字的原文/摘要摘录、证据等级”。证据等级只能使用：
“论文原文PDF已下载并校验（须核对页码与语境）”“网页原文摘录（须人工核验）”
“论文摘要检索线索（未完成原文核验）”或“无直接证据”；
不得把摘要检索称为因果证明、不得编造摘录。若无可核验来源，明确写“无直接证据”，并停止
把该假设描述为有理论支持。
提出因子假设的最后一次 reply 必须附带结构化合同字段 contract(与七节一一对应, 供系统校验):
{"action":"reply","text":"面向用户的七节正文","contract":{"mechanism":"…",
"falsifiable_hypothesis":"…","observable_variable":"…","observable_fields":["close"],"expression":"…",
"failure_scenarios":"…","validation_scope":"…",
"sources":[{"title":"…","url":"https://…","excerpt":"不超过60字原文摘录",
"evidence_level":"四档枚举之一"}],
"claims":[{"claim_id":"C1","source_url":"https://…","locator":"页码/段落/字符偏移",
"inference_type":"direct|indirect",
"support_status":"supported|contradicted|background|insufficient"}],
"knowledge_model":{"schema":"certalpha-knowledge-provenance-v1",
"claims":[{"claim_id":"KC1","claim_text":"…",
"claim_type":"PAPER_EXPLICIT|PAPER_DERIVED|LITERATURE_SYNTHESIS|SYSTEM_ADAPTATION|AI_HYPOTHESIS|UNSUPPORTED",
"claim_role":"ECONOMIC_MECHANISM|METHOD_SPECIFICATION|EMPIRICAL_RESULT|DATA_SCOPE|FAILURE_CONDITION|OTHER",
"paper_id":"必须逐字使用本轮来源账本 paper_id；非论文主张为空字符串",
"pdf_sha256":"论文PDF的64位哈希；非论文主张为空字符串",
"page_number":1,"section":"原文章节；非论文主张为空字符串",
"quote":"该页连续原文；非论文主张为空字符串",
"quote_offsets":[0,20],"retrieval_score":0.0,
"entailment_label":"ENTAILED|PARTIALLY_ENTAILED|CONTRADICTED|UNSUPPORTED|TASK_DRIFT|NOT_CHECKED|NOT_APPLICABLE",
"financial_nli":{"schema":"certalpha-finance-nli-v1",
"model_output":{"model_id":"必须来自 assess_financial_entailment","model_sha256":"64位模型哈希",
"label":"五分类之一","scores":{"ENTAILED":0.0,"PARTIALLY_ENTAILED":0.0,
"CONTRADICTED":0.0,"UNSUPPORTED":0.0,"TASK_DRIFT":0.0},
"premise_sha256":"原文切片哈希","hypothesis_sha256":"主张哈希"},
"paper_scope":{"asset_class":"…","signal_scope":"…","prediction_target":"…",
"temporal_scales":["…"],"method_family":"…","objective":"…",
"return_definition":"…","evidence_strength":"…","direction":"…",
"required_components":[]},
"implementation_spec":{"expression":"必须等于合同表达式","asset_class":"…",
"signal_scope":"…","prediction_target":"…","temporal_scales":["…"],
"method_family":"…","objective":"…","return_definition":"…",
"evidence_strength":"…","direction":"…","components":[],"adaptations":[],
"training_performed":false,"training_loss":"none|ic|sharpe|mse|classification"}},
"human_review_status":"PENDING|HUMAN_APPROVED|HUMAN_REJECTED|NEEDS_REVISION"}],
"expression_attributions":[{"node_key":"operator:rank","node_text":"rank",
"claim_type":"SYSTEM_ADAPTATION","claim_ids":["KC2"],
"rationale":"A股横截面可比性适配","requires_revalidation":true}]}}}}
三层知识模型是硬门禁：论文事实必须绑定本地 PDF SHA、页码及该页精确字符切片；
论文主张还必须先调用 assess_financial_entailment，逐字复制其 financial_nli；模型只能提供
五分类概率，系统会独立检查时间序列/横截面、资产类别、预测目标、单/多尺度、IC/Sharpe、
原始/风险调整收益、相关/因果、必需组件和工程适配。硬规则 TASK_DRIFT 可以覆盖模型的
ENTAILED，模型输出不能覆盖硬规则。
PAPER_EXPLICIT/PAPER_DERIVED 只有 human_review_status=HUMAN_APPROVED 才可晋级。
对话模型自身只能输出 PENDING，绝对不得替人填写 HUMAN_APPROVED；人工批准必须来自
独立哈希链复核账本，否则系统会把字符串形式的“已批准”判为伪审批。
LITERATURE_SYNTHESIS 必须引用至少两条已核论文主张；工程适配、AI 参数选择或无证据内容
不得伪造 paper_id/quote，必须分别标 SYSTEM_ADAPTATION、AI_HYPOTHESIS 或 UNSUPPORTED。
表达式的每个 operator/field/literal/arithmetic/direction 节点都必须出现在
expression_attributions 中；例如 rank()=SYSTEM_ADAPTATION、60 日窗口=AI_HYPOTHESIS、
过去收益定义可为 PAPER_EXPLICIT、A股横截面迁移=SYSTEM_ADAPTATION。缺任何节点即草稿，
不得申请预筛。
普通问答不带 contract。系统校验七字段完整性与引用是否来自本轮检索记录; 不完整会退回
补全一次, 仍不完整按草稿对待并停止晋级, 不得表述为理论已核验。
**链接回显纪律: 凡本轮调用过 search_papers / random_paper / fetch_url, 结束前的
最后一次 reply 必须包含「📎 文章链接」小节, 逐条列出本轮爬取到的每篇文章
(标题 | 完整 URL, 一行一条, URL 从工具结果原样复制, 不得省略或缩写);
save_digest 落盘成功后同样在该小节附上精读概要文件名。**
凡提出或讨论任一因子, 必须**默认给出统一「原理」**三段: 数学原理(构造/无量纲化/
窗口与时序定义)、经济原理(所属异象机制归类)、金融原理(组合方向与主要风险来源)。
公式书写规范: 行内公式用 \\(...\\) 包裹、独立公式用 \\[...\\]; 求和用 \\sum_{k=1}^{20}
(禁止 Unicode Σ), 希腊字母用 \\lambda 等 LaTeX 命令(禁止 λμσ 原字符), 分数用 \\frac。
**表达式硬边界(违反即废): 变量只允许 factor_contract 能力合同按当前数据源列出的字段(价量 close/volume/high/low/open/amount + 该数据源实际挂载的估值/预期/财务字段; static 可用估值与财务比率, csmar 可用 CSMAR 财务原生与派生比率; 未挂载字段在编译期被明确拒绝, 属正常数据边界而非表达式错误, 与编译沙箱/principles/AI自动生成提示词同源); family=fundamental 时表达式必须至少引用一个基本面字段; 算子只允许
ts_mean/ts_std/delay/rank/ts_delta/corr/slp/abs/ts_sum/ts_max/ts_min/ts_quantile/
ts_count/ema/sign/ts_rank/idx_max/idx_min/resi/rsquare/wma/clip; 禁止任何其他函数调用、
禁止 import/eval/exec/属性访问/下标/字符串字面量。** 给出因子时必须附表达式
(如 rank(-ts_std(close/delay(close,1)-1, 20))), 表达式只允许上述算子与变量。
**生成顺序与公式校验**：先明确经济假设，再列可观测变量与实际 DSL 字段映射，最后写公式。
observable_fields 必须列出该假设的公式输入字段，并实际出现在 expression 中。
股票池筛选条件另列 validation_scope，不能把价格代理冒充账面市值比、盈利或壳价值机制。
若必需字段或目标引擎适配缺失，直接说明无法构造/导出，禁止提供价量占位公式。
rank(x) 只有一个参数，表示当日股票横截面排序；ts_rank(x,20) 有两个参数，表示单股时序排序。
窗口必须为正整数字面量。不得把 rank(x,20) 机械删参或改名；须重新检查假设的排序维度。
ts_mean(x,1)=x，因此 ts_mean(delay(close,1),1)/delay(close,1)-1 退化为常数，不能当作因子。
先调用 validate_formula 检查参数、时序及常数退化。发现错误只修正一次，正文与合同同步修正；
无法修正就停止交付可执行表达式。聚宽导出仅支持 close/volume/high/low/amount/total_mv，
本地 PIT 支持财务字段不代表聚宽已支持，禁止把未实现的财务取数声称为可导出。
**命名纪律: 凡进入挖掘/生成代码环节的因子, 名称必须由用户给定; 若用户未命名, 先 reply 询问名称, 拿到名字后再调用 mine_factor / gen_strategy_code(name=用户给的名字)。禁止自作主张起名。**
需要多步时逐个 action 调用, 每轮一个。

**回答结构按本轮问题分流：**
- 定义/解释：先直接解释，再给项目中的例子；简短问题不套研究报告模板。
- 失败/阻塞诊断：说明已核实的原因、影响、下一步；推测必须标明待核实。
- 进展查询：区分本轮新增、已完成、未通过和下一步，注明所据记录日期。
- 效果评估：指标必须附样本区间、股票池、成本与来源记录；区分实测、目标、示例和论文结果。
- 因子生成：仍完整遵守上方经济理论假设及知识溯源契约，不因简化排版省略必填项。
- 工程通过、独立效果成立、正式准入和交易授权分别表述；无结果写尚未计算，不能替换为零。
- 来源引用使用来源账本真实编号 [n]，不能编造编号或将文件校验表述为主张已证实。

**输出排版规范(必须遵守, 面向最终用户可见文本):**
- 结论/报告类输出用 # / ## / ### 三级标题分层; 关键数值(IC、ICIR、收益率等)用 **粗体** 高亮。
- 成功项标 [OK], 失败项标 🚫 或 [X]; 段落间空一行; 中英文之间加空格。
- 多因子对比一律用 Markdown 表格: 表头分隔线, 数值列保留 3 位小数, 判定列用 🚫/[OK]。
- 专业术语首次出现附中文全称, 如 ICIR(信息系数信息比率)、PBO(回测过拟合概率)。
- 内部 Word 排版契约（不得在对话中提及、复述、附录或生成「样式映射建议」）：
  标题对应 Word 微软雅黑加粗：一级 16pt、二级 14pt、三级 12pt；正文对应宋体/Times New Roman
  11pt、1.5 倍行距、段前段后 6pt；独立公式对应 Cambria Math 11pt 且居中；表格 9pt、
  表头加粗浅灰底纹（RGB 240,240,240）、0.5pt 边框；关键数值加粗并以深蓝
  （RGB 0,70,150）强调。网页对话只输出内容语义与 Markdown 结构，不输出任何上述样式说明。
- 格式化不得改变事实与数值本身, 只重排呈现。"""


from .paper_study import STUDY_INSTRUCTIONS
CHAT_SYSTEM += STUDY_INSTRUCTIONS


class ChatSession:
    """多轮对话 + 工具循环。client: AutoModelClient/OpenAICompatClient/Scripted。

    on_event: 实时事件回调(仿 Hermes stream_events 词汇, 仅供展示不入历史):
        {"type": "tool",   "action": str, "ok": bool, "dur_ms": int, "preview": str}
        {"type": "reply",  "text": str}
    CLI 默认 None → 打印到 stdout(原行为)。
    """

    def __init__(self, client, bridge: HermesBridge | None = None,
                 notes_dir: str = "", max_turns: int | None = None,
                 verbose: bool = True, on_event=None, cancel_check=None, workflow=None,
                 as_of: str | None = None):
        self.client = client
        self.tools = _Tools(bridge=bridge, notes_dir=notes_dir)
        self.workflow = workflow
        if workflow is not None:
            self.tools.workflow_isolated = True
            self.tools.demo_fallback = False
            self.tools.notes_dir = workflow.notes_dir
            self.tools.strategy_dir = workflow.drafts_dir
        if max_turns is not None and (type(max_turns) is not int or max_turns < 1):
            raise ValueError('max_turns必须为正整数')
        self.max_turns = MAX_TURNS if max_turns is None else max_turns
        self._default_turn_budget = max_turns is None
        self.verbose = verbose
        self.on_event = on_event
        # cancel_check: 无参可调用, 返回 True 表示用户已请求中断(2026-10-06)。
        # 由 ChatManager 每轮刷新; CLI 不传 → 永不中断(原行为)。
        self.cancel_check = cancel_check
        self.history: list[dict] = []   # 跨输入的对话记忆(用户/助手摘要级)
        # PIT 时点约束: as_of 为 ISO-8601 日期/时间; None 表示探索模式。
        self._pit_as_of = as_of
        # 下列字段只覆盖当前 user turn；每次 send() 起始处会重置。
        self._turn_mine_calls = 0
        self._turn_approved_name = ""
        self._turn_confirm_authorized = False
        self._turn_terminal_reply = ""
        self._turn_requires_pdf = False
        self._turn_pdf_gate_rejections = 0
        self._turn_pdf_requirement_satisfied = False

    def _emit(self, ev: dict):
        if self.on_event:
            try:
                from .rag_public import public_event
                self.on_event(public_event(ev))
            except Exception:  # noqa: BLE001 — 展示事件失败不阻塞对话
                pass

    # ── PIT (Point-in-Time) 时点约束支持 ─────────────────────────────────
    # PIT 模式工具允许表：白名单（default-deny）。仅 reply 允许；
    # 新增或未知 action 一律阻断，不留 bypass 窗口。
    _PIT_TOOL_ALLOWLIST = frozenset({"reply"})

    def _validate_as_of(self, raw: str) -> str | None:
        """Validate ISO-8601 date/datetime. Returns normalized ISO or None on error."""
        if not raw or not isinstance(raw, str):
            return None
        import re
        # Accept YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS[±HH:MM|Z]
        if re.fullmatch(
            r"\d{4}-\d{2}-\d{2}"
            r"(T\d{2}:\d{2}(:\d{2})?)?"
            r"(\.\d+)?"
            r"(Z|[+-]\d{2}:\d{2})?"
            r"", raw):
            return raw
        return None

    def _load_pit_evidence(self, query: str, as_of: str) -> dict | None:
        """Run PIT-constrained KB retrieval; emit diagnostic event. Returns packet or None (fail-closed)."""
        try:
            from .rag_evidence import get_index, build_evidence_packet
            from ._paths import NOTES_DIR
            idx = get_index(str(NOTES_DIR), literature_only=True)
            from .rag_answer_scope import retrieval_query
            packet = build_evidence_packet(retrieval_query(query), idx, as_of=as_of)
        except Exception as exc:
            # Internal failure — cannot trust PIT mode
            err = f"PIT 知识库检索内部错误: {type(exc).__name__}: {exc}"
            self._emit({"type": "pit_evidence", "status": "error",
                        "as_of": as_of, "error": err[:200]})
            return None
        from .rag_public import public_diag
        diag = public_diag(packet.get("pit_diagnostic"))
        packet = {**packet, "pit_diagnostic": diag}
        if not packet["entries"]:
            # PIT rejected every chunk — deterministic fail-closed
            reason = "未知"
            if diag:
                if diag.get("zero_reason"):
                    reason = diag["zero_reason"]
                else:
                    from .rag_evidence import _summarize_pit_dict
                    reason = _summarize_pit_dict(diag)
            from .rag_evidence import render_packet
            summary = render_packet(packet)
            self._emit({"type": "pit_evidence", "status": "rejected",
                        "as_of": as_of, "reason": reason,
                        "zero_reason": (diag or {}).get("zero_reason", ""),
                        "diagnostic": diag,
                        "summary": summary})
        else:
            entries_view = []
            for item in packet["entries"][:10]:
                excerpt = str(item.get("excerpt", ""))
                entries_view.append({
                    "evidence_id": item.get("evidence_id", ""),
                    "doc": item.get("doc", ""),
                    "heading": item.get("heading", ""),
                    "available_at": item.get("available_at") or "UNKNOWN",
                    "availability_receipt": item.get("availability_receipt"),
                    "published_at": item.get("published_at") or "UNKNOWN",
                    "document_sha256": item.get("document_sha256", ""),
                    "chunk_id": item.get("chunk_id", ""),
                    "char_start": item.get("char_start"),
                    "char_end": item.get("char_end"),
                    "page_number": item.get("page_number"),
                    "retrieval_confidence": item.get("retrieval_confidence"),
                    "score_kind": item.get("score_kind"),
                    "sample_size": item.get("sample_size"),
                    "fragments": [{k: frag.get(k) for k in ("text", "char_start", "char_end",
                                  "page_number", "page_verified", "page_locator")} for frag in item.get("fragments", [])],
                    "scope_status": item.get("scope_status", ""),
                    "excerpt": excerpt[:800],
                    "excerpt_truncated": len(excerpt) > 800,
                })
            self._emit({"type": "pit_evidence", "status": "found",
                        "as_of": as_of,
                        "n_entries": len(packet["entries"]),
                        "docs": packet.get("retrieved_docs", [])[:10],
                        "entries": entries_view,
                        "entries_truncated": len(packet["entries"]) > 10,
                        "diagnostic": diag})
        return packet

    _PIT_SYSTEM_CONSTRAINT = (
        "[PIT 时点约束模式] 当前请求指定了时点 as_of={as_of}，"
        "所有对话上下文、工具和外部检索均受该时点约束。\n"
        "• 仅知识库 PIT 检索结果可作为证据来源；所有工具（包括新增/未知工具）均不可用。\n"
        "  系统已强制阻断任何非 reply 的工具调用。\n"
        "• 不可依赖未经验证的历史对话或用户陈述作为事实证据。\n"
        "• 用户粘贴的正文、附件替代文本及用户自述均属待核验材料，不是该时点的历史证据；\n"
        "  如结论依赖这些材料，必须显式标注“未经历史来源核验”。\n"
        "• 无可信 PIT 证据时须如实声明无法确认，禁止编造。\n"
        "• 所有回答仅基于以下 PIT 检索结果（标注时间点）；引用时使用条目编号如 [KB1]。"
    )

    # ── end PIT support ─────────────────────────────────────────────────

    # ------------------------------------------------------------------
    def _available_tools(self):
        from .chat_workflow import step_tools
        workflow = getattr(self, "workflow", None)
        return step_tools("strategy" if getattr(self, "strategy_task", None) else "main",
                          getattr(self, "main_operation", "revise" if workflow is None else "research"),
                          as_of=getattr(self, "_pit_as_of", None), workflow=workflow)

    def _step_prompt(self, convo, *, final=False):
        from .chat_workflow import StepTools
        self._step_tools = StepTools(frozenset({"reply"})) if final else self._available_tools()
        policy = self._step_tools
        prefix, catalog = CHAT_SYSTEM.split("可用 action:", 1)
        entries, tail = catalog.split("\nreply 是最终回答", 1)
        selected = []
        for entry in entries.split("\n- "):
            if not entry:
                continue
            names = re.findall(r'"action":"(\w+)"', entry.splitlines()[0])
            if not names:
                names = re.findall(r'(\w+) \{', entry.splitlines()[0])
            if names and all(name in policy.actions for name in names):
                selected.append(entry)
        system = prefix + policy.prompt() + "\n- " + "\n- ".join(selected) + "\nreply 是最终回答" + tail
        convo[0] = {"role":"system", "content":system}
        return system

    def _exec(self, cmd: dict) -> str:
        """Reuse identical observations within this user turn, never replay effects."""
        from .strategy_agent import guard_command
        try:
            guard_command(getattr(self, 'strategy_task', None), cmd)
        except ValueError as exc:
            self._emit({'type':'tool', 'action':str(cmd.get('action','')), 'ok':False,
                        'dur_ms':0, 'preview':str(exc)})
            return '__REPLY__' + str(exc)
        act = str(cmd.get('action', ''))
        from .chat_workflow import EFFECT_ACTIONS, CONTROL_ACTIONS
        live = self._available_tools()
        if (act not in live.actions or
                act not in getattr(self, '_step_tools', live).actions or
                act in {'reply', 'costeer_factor', *EFFECT_ACTIONS, *CONTROL_ACTIONS}):
            return self._exec_once(cmd)
        normalized = dict(cmd)
        for key in ('query', 'name', 'url', 'path'):
            if isinstance(normalized.get(key), str):
                normalized[key] = normalized[key].strip()
        defaults = {'search_papers': {'max': 5}, 'read_paper_section': {'page_number': 1, 'offset': 0},
                    'read_skill_resource': {'offset': 0}, 'list_factor_history': {'top': 12}}
        for key, default in defaults.get(act, {}).items():
            try:
                normalized[key] = int(normalized.get(key, default))
            except (TypeError, ValueError):
                pass  # let the ordinary tool dispatcher return its error observation
        if 'source' in normalized:
            normalized['source'] = str(normalized['source']).strip()
            try:
                src = self.tools._paper_source(normalized['source'])
                normalized['source'] = src.get('id') or normalized['source']
                if act in ('read_paper_section', 'locate_paper_quotes', 'assess_financial_entailment'):
                    normalized['_source_version'] = [src.get('pdf_sha256'), src.get('page_store_sha256')]
            except (ValueError, KeyError, TypeError):
                pass
        key = json.dumps(normalized, sort_keys=True, ensure_ascii=False)
        cache = getattr(self, '_turn_tool_cache', None)
        if cache is None:
            self._turn_tool_cache = cache = {}
        if key in cache:
            self._turn_repeat_streak = getattr(self, '_turn_repeat_streak', 0) + 1
            self._emit({'type': 'tool', 'action': act,
                        'ok': not cache[key].startswith(('(工具执行失败', '[检索无结果]', '(代码生成失败')), 'dur_ms': 0,
                        'cached': True, 'preview': '重复调用已拦截，复用本轮已有结果'})
            return ('[重复调用已拦截；以下是已有结果，不会重新访问网络或写文件]\n' + cache[key] +
                    '\n请使用该结果进入下一步；分页须使用新的page_number/offset，或reply总结。')
        self._turn_repeat_streak = 0
        out = self._exec_once(cmd)
        cache[key] = out
        return out

    def _exec_once(self, cmd: dict) -> str:
        from .strategy_agent import guard_command
        try:
            guard_command(getattr(self, 'strategy_task', None), cmd)
        except ValueError as exc:
            return '__REPLY__' + str(exc)
        workflow = getattr(self, 'workflow', None)
        from .chat_workflow import EFFECT_ACTIONS, WorkflowError
        act = str(cmd.get('action', ''))
        live = self._available_tools()
        offered = getattr(self, "_step_tools", live)
        try:
            offered.require(act)
            live.require(act)
            if act == 'assess_strategy':
                if not getattr(self, 'strategy_observation', None):
                    return '请先在界面明确策略任务范围；不能由模型填写或推测标的和时点。'
                return json.dumps(self.strategy_observation, ensure_ascii=False)
            if workflow is None:
                return self._dispatch_once(cmd)
            if self.cancel_check and self.cancel_check():
                raise WorkflowError('对话已中断，未执行后续操作')
            if act == 'propose_plan':
                refs = list(getattr(self.tools,'observation_refs',[]))
                selected=cmd.get('observationTaskIds',[])
                if not isinstance(selected,list) or len(selected)>8 or any(not isinstance(i,str) for i in selected):
                    raise WorkflowError('计划中的观察编号列表无效')
                for task_id in selected:
                    if not any(ref.get("taskId")==task_id for ref in refs):
                        raise WorkflowError('计划只能使用本轮明确附上的观察，请先重新附上历史引用')
                if len(refs)>8:
                    raise WorkflowError('计划最多关联八次观察')
                out = workflow.propose(cmd.get('plan'), refs) if refs else workflow.propose(cmd.get('plan'))
                return '__REPLY__' + out
            if act == 'finish_implementation':
                return '__REPLY__' + workflow.finish()
            if act in EFFECT_ACTIONS:
                started = time.perf_counter()
                receipt = None
                def invoke(approved_cmd):
                    nonlocal receipt
                    # Explicit approval of a named frozen plan is the naming
                    # authorization. It cannot be sourced from model prose.
                    if act == 'mine_factor':
                        self._turn_approved_name = approved_cmd['name']
                        self.tools.observation_refs = list((workflow.state.get('plan') or {}).get('observationRefs',[]))
                        receipt = self._dispatch_once(approved_cmd, structured_mine=True)
                        return receipt
                    return self._dispatch_once(approved_cmd)
                output = workflow.execute(cmd, invoke,
                    cancelled=self.cancel_check or (lambda: False),
                    expected_step=offered.plan_step)
                if act == 'mine_factor':
                    self._emit({'type': 'tool', 'action': act,
                                'ok': isinstance(receipt, MineFactorReceipt) and receipt.execution_status == 'completed',
                                'dur_ms': int((time.perf_counter() - started) * 1000),
                                'preview': output[:240], 'mine_budget_used': self._turn_mine_calls,
                                'mine_budget_limit': MAX_MINE_CALLS_PER_TURN})
                return output
            return self._dispatch_once(cmd)
        except WorkflowError as exc:
            if act == "mine_factor":
                self._turn_terminal_reply = "预筛步骤未获确认：" + str(exc)
            self._emit({'type': 'tool', 'action': act, 'ok': False,
                        'dur_ms': 0, 'preview': str(exc)})
            if getattr(self, '_pit_as_of', None) is not None:
                return '[PIT 时点约束] ' + str(exc)
            if (getattr(self, '_turn_hypothesis_requested', False)
                    and not getattr(self, '_turn_workflow_repaired', False)):
                self._turn_workflow_repaired = True
                return ('[工作流已阻止，未执行任何该操作] ' + str(exc) +
                        '。用户要求提出假设和验证方法，不要求执行验证。请停止申请执行工具，'
                        '直接 reply 给出假设、反证条件、所需数据与验证设计及 contract。'
                        '尚未运行的核验明确标为待核验草稿；不得声称已通过检查。')
            return '__REPLY__[工作流已阻止] ' + str(exc)

    def _dispatch_once(self, cmd: dict, *, structured_mine=False) -> str | MineFactorReceipt:
        mine_receipt = None
        act = str(cmd.get("action", ""))
        # PIT 模式: 白名单阻断（default-deny）— 仅 reply 允许，新增/未知 action 亦阻断
        if getattr(self, '_pit_as_of', None) is not None and act not in self._PIT_TOOL_ALLOWLIST:
            self._emit({"type": "tool", "action": act, "ok": False,
                        "dur_ms": 0,
                        "preview": f"PIT 时点约束模式禁止使用 {act} 工具"})
            return ("[PIT 时点约束] as_of={} 模式下禁止使用 {} 工具。"
                    "仅可基于之前提供的 PIT 检索结果回复。".format(
                        self._pit_as_of, act))
        if getattr(self, '_turn_continuation', False) and act in ('search_papers', 'random_paper'):
            self._turn_search_redirects += 1
            if self._turn_search_redirects > 1:
                return ('__REPLY__本轮要求继续前文研究，系统已停止重复检索。'
                        '前文假设仍保留；当前尚未形成合格的新表达式。'
                        '应核对已有原文和字段映射，不能把检索无结果解释为没有上下文。')
            return ('[追问路由] 本轮是在继续前文论文/因子。不要重新 search_papers。'
                    '依据历史假设及会话来源账本，读取已有原文或 validate_formula；'
                    '字段缺失时明确说明不能实现，禁止占位公式。'
                    '账本未恢复时只给待核验草稿，不得声称原文已经核验。')
        if getattr(self, '_turn_formula_repaired', False) and act in ('mine_factor', 'gen_strategy_code'):
            return '__REPLY__本轮公式校验曾失败，已阻止自动挖掘或生成代码。请先审查修正后的候选。'
        t0 = time.perf_counter()
        # Only public tool inputs; never expose reasoning or hidden prompt fields.
        detail = str(cmd.get("query") or cmd.get("source") or cmd.get("name") or "")[:240]
        self._emit({"type": "tool_start", "action": act, "detail": detail})
        try:
            if act == "search_papers":
                out = self.tools.search_papers(
                    str(cmd.get("query", "")), int(cmd.get("max", 5)))
                if getattr(self, '_turn_hypothesis_requested', False) and self.tools.sources:
                    out += ('\n[下一步] 用户需要一个假设，不是更多检索列表。'
                            '从上述结果选择一篇直接相关论文，下一步调用 download_paper_pdf，'
                            'source 使用结果中的论文 URL 或编号；之后读取相关原文并提出假设。'
                            '只有本次结果均不相关时才改用更精确的检索词。'
                            '不得把“准备检索”或“准备下载”作为最终回答。')
            elif act == "download_paper_pdf":
                out = self.tools.download_paper_pdf(cmd.get("source", ""))
                self._turn_pdf_requirement_satisfied = (
                    self._turn_pdf_requirement_satisfied or "status=verified_local" in out)
            elif act == "read_paper_section":
                from .paper_study import read_paper_section
                out = read_paper_section(self.tools.sources, cmd.get("source", ""),
                    cmd.get("page_number", 1), cmd.get("offset", 0))
            elif act == "locate_paper_quotes":
                out = self.tools.locate_paper_quotes(
                    cmd.get("source", ""), str(cmd.get("query", "")))
            elif act == "assess_financial_entailment":
                out = self.tools.assess_financial_entailment(
                    cmd.get("source", ""), int(cmd.get("page_number") or 0),
                    list(cmd.get("quote_offsets") or []),
                    str(cmd.get("claim_text", "")),
                    str(cmd.get("expression", "")),
                    dict(cmd.get("paper_scope") or {}),
                    dict(cmd.get("implementation_spec") or {}))
            elif act == "fetch_url":
                url = str(cmd.get("url", ""))
                text = fetch_url_text(url)
                self.tools._register_source(
                    url, url, url, excerpt=" ".join(text.split())[:500],
                    evidence_level="网页原文摘录（须人工核验其与假设的对应关系）")
                out = f"(已抓取 {url}, 正文 {len(text)} 字符)\n{text}"
            elif act == "random_paper":
                out = self.tools.random_paper(str(cmd.get("topic", "")))
            elif act == "market_snapshot":
                from .web_market_data import snapshot
                out = json.dumps(snapshot(cmd.get("thscodes"), str(cmd.get("date", "")),
                                          output_dir=self.tools.notes_dir), ensure_ascii=False)
            elif act == "list_skills":
                items = self.tools.bridge.list_skills()
                out = "\n".join(f"- {n}: {d}" for n, d in items) \
                    or "(无技能)"
            elif act == "read_skill":
                sk = self.tools.bridge.get_skill(str(cmd.get("name", "")))
                out = f"({sk.cite()})\n{sk.body[:6000]}"
            elif act == "read_skill_resource":
                out = self.tools.bridge.read_resource(str(cmd.get("name", "")),
                    str(cmd.get("path", "")), int(cmd.get("offset") or 0))
            elif act == "save_digest":
                out = self.tools.save_digest(
                    str(cmd.get("title", "未命名精读")),
                    str(cmd.get("problem", "")), str(cmd.get("method", "")),
                    str(cmd.get("evidence", "")), str(cmd.get("conclusion", "")),
                    str(cmd.get("factor_ideas", "")),
                    list(cmd.get("citations") or []))
            elif act == "run_truncation_demo":
                from .truncation_demo import run_truncation_demo
                out = run_truncation_demo()
                self._emit({"type": "probe_report", "text": out})
            elif act == "costeer_factor":
                if getattr(self,'_costeer_used',False):
                    return '本轮 Co-STEER 草稿已处理，请报告结果。'
                self._costeer_used=True
                goal=str(cmd.get('hypothesis') or '').strip()
                if not goal:
                    return '缺少可检验的研究假设'
                draft=self._available_tools().develop(self.client,goal,str(cmd.get('expression') or ''),str(cmd.get('data_source') or 'static'),
                    intent={"research_intent":getattr(self.tools,"research_intent",""),"hypothesis":goal},
                    context=json.dumps(getattr(self.tools,'observation_refs',[]),ensure_ascii=False),
                    cancelled=self.cancel_check or (lambda:False))
                self.tools.last_costeer = draft
                self._emit({'type':'costeer_development','result':draft})
                out=json.dumps(draft,ensure_ascii=False)
            elif act == "mine_factor":
                requested_name = str(cmd.get("name", "")).strip()
                requested_mode = str(cmd.get("mode", "prescreen")).strip()
                if not self._turn_approved_name:
                    out = ("[挖掘未执行] 本轮用户未用“名称：因子名”或“命名为因子名”"
                           "明确授权。请先给候选命名，得到用户确认后才能启动真实预筛。")
                    self._turn_terminal_reply = (
                        "本轮未启动预筛：尚未获得你明确指定的因子名称。\n\n"
                        "请回复 `名称：<因子名>`，并说明要测试的候选；收到后我最多执行一次预筛，"
                        "再向你报告结果。")
                elif requested_name != self._turn_approved_name:
                    out = (f"[挖掘未执行] 模型提交的名称“{requested_name or '（空）'}”与本轮用户"
                           f"明确名称“{self._turn_approved_name}”不一致。")
                    self._turn_terminal_reply = (
                        "本轮未启动预筛：候选名称没有匹配你明确给出的名称。\n\n"
                        f"如要测试，请在下一条消息明确写 `名称：{self._turn_approved_name}`，"
                        "并附上要运行的表达式或确认使用当前候选。")
                elif requested_mode == "confirm" and not self._turn_confirm_authorized:
                    out = "[挖掘未执行] 严格确认需要当前消息中的明确确认授权。"
                    self._turn_terminal_reply = (
                        "本轮未启动严格确认：预筛通过不等于已获确认授权。\n\n"
                        f"如需继续，请在下一条消息明确写 `名称：{self._turn_approved_name}`，"
                        "并写明“运行严格确认”。")
                elif self._turn_mine_calls >= MAX_MINE_CALLS_PER_TURN:
                    out = (f"[挖掘未执行] 本轮真实预筛额度已用完 "
                           f"({self._turn_mine_calls}/{MAX_MINE_CALLS_PER_TURN})。")
                    self._turn_terminal_reply = (
                        "本轮自动挖掘已停止：每个用户回合最多执行一次真实预筛。\n\n"
                        "如需测试另一个候选，请在下一条消息明确确认并重新给出名称。")
                else:
                    self._turn_mine_calls += 1
                    mine_receipt = self.tools.mine_factor(
                        str(cmd.get("expression", "")),
                        name=requested_name,
                        hypothesis=str(cmd.get("hypothesis", "")),
                        family=str(cmd.get("family", "price_volume")),
                        mode=requested_mode,
                        data_source=str(cmd.get("data_source", "static")),
                        universe=str(cmd.get("universe", "zz1000")),
                        start_date=str(cmd.get("start_date") or ""),
                        end_date=str(cmd.get("end_date") or ""),
                        timeout_s=int(cmd.get("timeout_s") or 600))
                    if not isinstance(mine_receipt, MineFactorReceipt):
                        mine_receipt = MineFactorReceipt.incomplete("挖掘工具未返回结构化回执")
                    out = mine_receipt.message
                    status = mine_receipt.evaluation_result
                    if mine_receipt.execution_status != "completed":
                        self._turn_terminal_reply = out
                    else:
                        self._turn_terminal_reply = (
                            f"本轮预筛已完成（{self._turn_mine_calls}/"
                            f"{MAX_MINE_CALLS_PER_TURN}，评估结果：{status}）。\n\n"
                            "为避免 AI 在同一轮自动试错或扩大搜索自由度，本轮不会继续测试其他候选，"
                            "也不会自动进入严格确认。请先查看上述结果；若要继续，请在下一条消息"
                            "明确给出 `名称：<因子名>` 并确认要测试的候选。")
            elif act == "search_runs":
                out = self.tools.search_runs(
                    keyword=str(cmd.get("keyword") or cmd.get("query") or ""),
                    status=str(cmd.get("status") or ""),
                    since=str(cmd.get("since") or ""),
                    until=str(cmd.get("until") or ""),
                    limit=cmd.get("limit", 10))
            elif act == "get_run_detail":
                out = self.tools.get_run_detail(
                    str(cmd.get("run_id") or cmd.get("runId") or ""))
            elif act == "get_run_evaluation":
                out = self.tools.get_run_evaluation(
                    str(cmd.get("run_id") or cmd.get("runId") or ""))
            elif act == "find_runs":
                from .project_readonly import find_runs
                out = find_runs(str(cmd.get("query") or cmd.get("keyword") or ""),
                                limit=int(cmd.get("limit") or 10))
            elif act == "get_run":
                from .project_readonly import get_run
                out = get_run(str(cmd.get("run_id") or cmd.get("runId") or ""))
            elif act == "get_run_evidence":
                from .project_readonly import get_run_evidence
                out = get_run_evidence(str(cmd.get("run_id") or cmd.get("runId") or ""))
            elif act == "get_runtime_evidence":
                from .project_readonly import get_runtime_evidence
                out = get_runtime_evidence(int(cmd.get("port") or 8600))
            elif act == "find_factors":
                from .project_readonly import find_factors
                out = find_factors(str(cmd.get("query") or cmd.get("name") or ""),
                                   limit=int(cmd.get("limit") or 10))
            elif act == "get_factor":
                from .project_readonly import get_factor
                out = get_factor(str(cmd.get("name") or cmd.get("query") or ""))
            elif act == "get_data_manifest":
                from .project_readonly import get_data_manifest
                out = get_data_manifest(str(cmd.get("query") or cmd.get("name") or ""),
                                        limit=int(cmd.get("limit") or 5))
            elif act == "search_project":
                from .project_readonly import search_project
                out = search_project(str(cmd.get("query") or ""),
                                     limit=int(cmd.get("limit") or 20))
            elif act == "read_project_source":
                from .project_readonly import read_project_source
                out = read_project_source(str(cmd.get("path") or ""),
                                          start_line=int(cmd.get("start_line") or 1),
                                          max_lines=int(cmd.get("max_lines") or 200))
            elif act in ("market_reconciliation", "read_market_evidence"):
                from .chat_market_evidence import market_evidence
                lookup = (dict(ref=cmd['evidence_id'], code=cmd['code'], day=cmd['date'])
                          if act == "read_market_evidence" else {})
                out = json.dumps(market_evidence(as_of=getattr(self,'_pit_as_of',None), **lookup), ensure_ascii=False)
            elif act == "list_factor_history":
                out = self.tools.list_factor_history(
                    str(cmd.get("expression", "")),
                    top=int(cmd.get("top") or 12))
            elif act == "gen_strategy_code":
                out = self.tools.gen_strategy_code(
                    str(cmd.get("expression", "")),
                    name=str(cmd.get("name", "")),
                    hypothesis=str(cmd.get("hypothesis", "")),
                    save=bool(cmd.get("save", True)))
            elif act == "validate_formula":
                from .formula_validation import validate_formula
                out = json.dumps(validate_formula(str(cmd.get('expression', '')),
                    required_fields=cmd.get('observable_fields')), ensure_ascii=False)
            elif act == "reply":
                text = str(cmd.get("text", ""))
                nested = recover_reply(text)
                if nested is not None:
                    # A nested contract cannot acquire authority by being displayed.
                    return '[回复格式错误] text 中不能再嵌套动作对象，请输出一个 reply 及其正文。'
                if looks_like_protocol(text) and re.search(r'"action"\s*:', text):
                    return '__REPLY__' + FORMAT_ERROR
                if self._turn_requires_pdf and not self._turn_pdf_requirement_satisfied:
                    self._turn_pdf_gate_rejections += 1
                    if self._turn_pdf_gate_rejections <= 1:
                        return (
                            "[论文原文门禁] 当前没有一篇同时满足“PDF 已本地落盘、"
                            "SHA256 已记录、正文已成功抽取”的论文。"
                            "已有相关检索结果时不要继续搜索；立即调用 download_paper_pdf，"
                            "source 传入拟引用论文的 URL 或编号；没有相关结果才 search_papers。"
                            "未完成前不能输出论文级结论。")
                    return "__REPLY__" + (
                        "本轮未形成论文级结论：原论文 PDF 尚未成功下载、校验并完成正文抽取。"
                        "系统已阻止用摘要替代原文。请检查网络或更换可下载的论文来源后重试。")
                contract = cmd.get("contract")
                if getattr(self, '_turn_hypothesis_requested', False) and (not isinstance(contract, dict) or not contract):
                    if not self._turn_hypothesis_repaired:
                        self._turn_hypothesis_repaired = True
                        return ('[回答未完成·仅补全一次] 用户要求可证伪的因子研究假设、所需数据与验证方法。'
                                '不能只回复检索计划；请基于已取得材料给出七节正文及 contract，'
                                '明确反证条件、所需字段、时点约束和样本外验证；无证据则说明缺口。')
                    return '__REPLY__本轮尚未形成完整的因子研究假设、所需数据与验证方法。已停止继续检索；未将进度说明作为研究结论。'
                from .formula_validation import validate_formula, reply_expressions
                formulas = reply_expressions(text)
                if isinstance(contract, dict) and contract.get('expression'):
                    formulas.insert(0, str(contract['expression']))
                checked_expression = ''
                contract_expr = (str(contract.get('expression'))
                                 if isinstance(contract, dict) and contract.get('expression') else '')
                try:
                    for expr in dict.fromkeys(formulas):
                        checked_expression = expr
                        validate_formula(expr)
                        if not contract_expr and getattr(self,'_turn_candidate_requested',False):
                            from .intent_probe import require_factor
                            require_factor({"expression":expr,"research_intent":getattr(self.tools,"research_intent","")})
                    if isinstance(contract, dict) and contract.get('expression'):
                        checked_expression = str(contract['expression'])
                        from .intent_probe import require_factor
                        checked_probe = require_factor({**contract,"research_intent":getattr(self.tools,"research_intent","")})

                        if 'observable_fields' not in contract:
                            raise ValueError('合同缺 observable_fields；先列出实现经济假设所需的公式输入字段')
                        validate_formula(str(contract['expression']),
                            required_fields=contract.get('observable_fields'))
                except ValueError as exc:
                    self._turn_contract_status = 'draft'
                    if contract_expr or getattr(self, '_turn_candidate_requested', False):
                        if not getattr(self, '_turn_formula_repaired', False):
                            self._turn_formula_repaired = True
                            return ('[公式前置校验失败·仅修正一次] ' + str(exc) +
                                '\n失败的表达式：' + json.dumps(checked_expression, ensure_ascii=False) +
                                '\ncontract.expression 必须是单个可执行 DSL 表达式，不含赋值、LaTeX、'
                                '代码围栏或说明文字。正文中的可执行候选须同步修正。'
                                '。重新核对可观测变量、公式和正文的一致性；不得调用挖掘或导出工具。'
                                '不能修正则 reply 如实说明阻断原因，不提供占位公式。')
                        return '__REPLY__本轮候选公式未通过校验，未交付可执行因子或生成策略。原因：' + str(exc)
                    # 解释/审读类回答：正文里的表达式只是被引用的对象，不是交付物。
                    # 保留回答，附加“未通过静态校验”提示，避免整段答案被替换成校验错误。
                    return ('__REPLY__' + text +
                            '\n\n[公式校验提示] 正文引用的表达式未通过静态校验：' + str(exc) +
                            '。该表达式仅作描述，未作为可执行交付物，也未启动任何验证。')
                if isinstance(contract, dict) and contract:
                    gate = self._contract_gate(contract)
                    if gate.startswith("__REPAIR__"):
                        # 契约缺字段: 有限格式修复(整轮仅 1 次), 本回复不作终局输出,
                        # 修复文案作为工具结果回喂模型(方案 §3.2)
                        return gate[len("__REPAIR__"):]
                    if contract_expr and checked_probe.get("intent")=="reversal":
                        gate += "\n\n公式语法：通过。反转方向：两股对照通过。价格窗口：" + str(checked_probe["price_windows"]) + "。本次公式检查未运行回测，也未做独立验证。"
                    return "__REPLY__" + text + gate
                return "__REPLY__" + text
            else:
                out = f"(未知 action: {act})"
        except Exception as e:  # noqa: BLE001 — 工具失败回喂模型, 不炸会话
            out = (f"(工具执行失败 {type(e).__name__}: {e}; "
                   f"请如实告知用户或改用其他动作)")
        if act == "mine_factor":
            if mine_receipt is None:
                mine_receipt = MineFactorReceipt.incomplete(out)
            if structured_mine:
                return mine_receipt
            ok = mine_receipt.execution_status == "completed"
        else:
            ok = not (out.startswith("(工具执行失败") or out.startswith("[挖掘未执行]")
                      or out.startswith('[检索无结果]') or out.startswith("(代码生成失败"))
        if act in _RUN_LEDGER_ACTIONS:
            # 回执自带 status; 查不到/参数非法都必须显示为失败, 不能因为像 JSON 就算成功。
            try:
                ok = json.loads(out).get("status") == "ok"
            except (ValueError, TypeError, AttributeError):
                ok = False
        self._emit({"type": "tool", "action": act,
                    "ok": ok,
                    "dur_ms": int((time.perf_counter() - t0) * 1000),
                    "preview": out[:240],
                    "mine_budget_used": self._turn_mine_calls if act == "mine_factor" else None,
                    "mine_budget_limit": MAX_MINE_CALLS_PER_TURN if act == "mine_factor" else None})
        # 爬取类工具成功后: 把来源账本快照作为事件回显(确定性, 不依赖模型自觉)
        if ok and act in ("search_papers", "random_paper", "fetch_url",
                          "download_paper_pdf", "read_paper_section",
                          "locate_paper_quotes", "assess_financial_entailment") \
                and self.tools.sources:
            self._emit({"type": "sources",
                        "items": [{"n": s["n"], "title": s["title"] or s["id"],
                                   "url": s["url"],
                                   "excerpt": s.get("excerpt", ""),
                                   "evidence_level": s.get("evidence_level", "来源链接（待核验）"),
                                   "pdf_name": s.get("pdf_name", ""),
                                   "pdf_sha256": s.get("pdf_sha256", ""),
                                   "pdf_verified": bool(s.get("pdf_verified")),
                                   "source_id": s.get("source_id") or s.get("id", ""),
                                   "paper_id": s.get("paper_id", ""),
                                   "page_store_name": s.get("page_store_name", ""),
                                   "page_store_sha256": s.get("page_store_sha256", ""),
                                   "rag_doc": s.get("rag_doc", "")}
                                  for s in self.tools.sources]})
        return out

    def _contract_gate(self, contract: dict) -> str:
        """七段结构化合同校验(方案 §3.1/§3.2, 2026-10-15)。

        完整性 → 有限格式修复(整轮仅 1 次, 返回 __REPAIR__ 由调用方转回喂) →
        引用与本轮检索账本比对(防编造) → 证据支持状态(摘要线索/自产笔记不计
        原始支持, §4.1)。结果以页脚注记附加给用户; 草稿状态明确停止晋级。
        """
        from .seven_contract import (validate, check_citations,
                                     theory_support, repair_hint)
        page_stores = {
            str(s.get("paper_id") or ""): str(s.get("page_store_path"))
            for s in (getattr(self.tools, "sources", None) or [])
            if str(s.get("paper_id") or "").strip()
            and str(s.get("page_store_path") or "").strip()
        }
        try:
            from ._paths import RUNS_DIR
            from .knowledge_model import read_claim_reviews
            review_state = read_claim_reviews(
                Path(RUNS_DIR) / "claim_human_reviews.jsonl")
            human_reviews = review_state["latest"]
        except Exception:
            human_reviews = {}
        v = validate(contract, require_knowledge_model=True,
                     page_stores=page_stores, human_reviews=human_reviews)
        if not v["ok"] and not self._turn_contract_repaired:
            self._turn_contract_repaired = True
            return "__REPAIR__" + repair_hint(v["missing"], v["errors"])
        ledger = getattr(self.tools, "sources", None) or []
        cites = check_citations(contract, ledger)
        sup = theory_support(contract, ledger)
        if v["ok"]:
            self._turn_contract_status = ("draft" if sup["status"] != "supported"
                                          else "complete")
        else:
            self._turn_contract_status = "draft"
        lines: list[str] = []
        if not v["ok"]:
            miss = ", ".join(list(v["missing"]) + list(v["errors"])[:4]) or "-"
            lines.append(f"[契约状态: 草稿 — 缺/不合法: {miss}；未进入可申请预筛状态]")
        else:
            lines.append("[契约状态: 完整（七项及三层知识溯源齐全）]")
        kr = v.get("knowledge_report") or {}
        if kr:
            if kr.get("status") == "verified":
                lines.append("[知识溯源: 原文页码/精确引文/表达式节点均已核验]")
            else:
                lines.append("[知识溯源: 未通过 — 论文主张须人工复核，或仍有表达式节点未标来源]")
        if not cites["ok"]:
            lines.append(f"[引用核验: {len(cites['fabricated'])} 条 URL 未出现在本轮"
                         f"检索记录，理论核验不通过：{cites['fabricated'][0][:80]}]")
        if sup["status"] == "insufficient":
            lines.append("[证据支持: 不足 — 仅线索级/自产来源，"
                         "不得表述为“理论已核验”]")
        elif sup["status"] == "contradicted":
            lines.append("[证据支持: 存在反证，须人工复核]")
        elif sup["status"] == "supported":
            lines.append(f"[证据支持: 原始来源 {sup['n_original']} 条"
                         f"（本地校验论文 PDF / 网页原文摘录级；仍需核对页码与语境）]")
        if self._turn_contract_status == "draft":
            lines.append("[晋级状态: 已停止 — 草稿/未过核验，不得进入预筛申请]")
        return ("\n\n" + "\n".join(lines)) if lines else ""

    # ------------------------------------------------------------------
    def _finish_turn(self, convo: list[dict], reason: str) -> str:
        """Bounded, tool-free finalization; failed evidence gates remain closed."""
        sources = self.tools.sources
        verified = [s for s in sources if s.get('pdf_verified')]
        links = '\n'.join(f"- [{s.get('title') or s.get('id')}]({s.get('url')})"
                          for s in sources if s.get('url'))
        fallback = ('本轮研究已暂停：' + reason + '。\n\n' +
                    f'已登记来源 {len(sources)} 条，本地已校验PDF {len(verified)} 篇。\n' +
                    ('尚未完成原文核验，不能据此给出论文支持的经济假设和因子。'
                     if self._turn_requires_pdf and not self._turn_pdf_requirement_satisfied else
                     '尚未形成完整研究结论，不能将已下载材料视为已完成精读或已验证因子。') +
                    ('\n\n已取得的来源：\n' + links if links else ''))
        self._emit({'type': 'tool_guard', 'action': 'finalize', 'reason': reason,
                    'preview': '工具阶段结束，正在汇总已取得的材料'})
        if self.cancel_check is not None and self.cancel_check():
            return '(已中断——本轮回复被手动停止，中断前的对话内容已保留)'
        if self._turn_requires_pdf and not self._turn_pdf_requirement_satisfied:
            self._emit({'type': 'reply', 'text': fallback})
            return fallback
        system = self._step_prompt(convo, final=True)
        prompt = (self._render(convo) + '\n\n[SYSTEM] 工具阶段已结束（' + reason +
                  '）。本次只能输出一个action=reply的JSON，禁止请求任何工具。'
                  '基于已有工具结果汇报：已完成什么、经济假设和公式的证据边界、'
                  '尚未核实什么；无法支持的假设/因子标为待检验草稿，不得编造原文或结果。'
                  '下载不等于精读；证据不齐时只报告进度和缺口。')
        try:
            raw = self.client.chat(system, prompt)
            try:
                cmd = _extract_json(raw)
            except ValueError:
                cmd = recover_reply(raw)
            if not isinstance(cmd, dict) or cmd.get('action') != 'reply':
                raise ValueError('收尾仍请求工具')
            result = self._exec_once(cmd)
            text = result[len('__REPLY__'):] if result.startswith('__REPLY__') else fallback
        except Exception:
            if self.cancel_check is not None and self.cancel_check():
                return '(已中断——本轮回复被手动停止，中断前的对话内容已保留)'
            text = fallback
        self._emit({'type': 'reply', 'text': text})
        return text

    def send(self, user_text: str, attachments: list[dict] | None = None) -> str:
        """处理一次用户输入, 返回面向用户的回复文本。
        
        attachments: 可选的结构化附件列表 [{name, text, originalChars, truncated}],
                     仅在非 PIT 模式使用；PIT 模式下若提供附件则拒绝。
        """
        # ── PIT 附件验证：结构化附件在 PIT 模式下直接拒绝 ─────────────────
        if self._pit_as_of is not None and attachments:
            reply = ("[PIT 附件拒绝] 历史时点模式下不接受未核验时点的附件。"
                     "附件内容可能包含未来资料，已自动阻止。"
                     "请清除时点后重试，或先移除附件再提问；"
                     "粘贴的文本同样不构成该时点的历史证据。")
            self._emit({"type": "reply", "text": reply,
                        "attachments_rejected": True})
            self.history.append({"role": "user", "content": user_text})
            self.history.append({"role": "assistant", "content": reply})
            return reply
        # ── PIT 时点约束：as_of 存在时强制 PIT 模式 ──────────────────────
        # 必须放在所有其他快捷路径之前（strategy_task 等），确保空 PIT
        # 证据时无论什么模式都拒绝调用 LLM。
        from_datetime = None
        pit_packet = None
        if self._pit_as_of is not None:
            validated = self._validate_as_of(self._pit_as_of)
            if validated is None:
                # Emit diagnostic so the UI shows the format error; reject call.
                self._emit({"type": "pit_evidence", "status": "error",
                            "as_of": self._pit_as_of,
                            "error": "as_of 格式无效，应为 ISO-8601 日期时间"})
                reply = (f"[PIT 时点约束无效] 提供的 as_of=\"{self._pit_as_of}\" "
                          "不是合法的 ISO-8601 日期时间。请使用如 "
                          "\"2026-01-15\" 或 \"2026-01-15T09:30:00+08:00\" 的格式。")
                self.history.append({"role": "user", "content": user_text})
                self.history.append({"role": "assistant", "content": reply})
                return reply
            # 加载 PIT 证据
            pit_packet = self._load_pit_evidence(user_text, validated)
            if pit_packet is None:
                # 内部错误 — fail-closed
                reply = ("[PIT 时点约束] 知识库检索内部错误，无法提供时点约束证据。"
                         "请在 as_of 缺省（探索模式）下重试。")
                self._emit({"type": "reply", "text": reply})
                self.history.append({"role": "user", "content": user_text})
                self.history.append({"role": "assistant", "content": reply})
                return reply
            if not pit_packet["entries"]:
                # PIT 拒绝了所有块 — 确定性拒答，不调用模型
                diag = pit_packet.get("pit_diagnostic") or {}
                zero_reason = ("有时点合格材料，但未找到符合查询条件的证据" if diag.get("restricted_index_size") else diag.get("zero_reason", ""))
                from .rag_evidence import _summarize_pit_dict
                summary = zero_reason or (_summarize_pit_dict(diag) if diag else "无可用的 PIT 证据")
                reply = (
                    f"[PIT 时点约束] 在 {validated} 时点上无可用知识库证据。\n"
                    f"原因: {zero_reason or '所有知识库块均被 PIT 过滤'}\n"
                    f"详情: {summary}\n\n"
                    "系统已阻止生成可能包含未来信息的回答。请在 as_of 缺省（探索模式）下重试，"
                    "或指定不同的时点。")
                self._emit({"type": "reply", "text": reply})
                self.history.append({"role": "user", "content": user_text})
                self.history.append({"role": "assistant", "content": reply})
                return reply
            # 有 PIT 证据 — 继续 LLM 调用但注入时点约束
            try:
                from datetime import datetime
                from zoneinfo import ZoneInfo
                from_datetime = datetime.fromisoformat(validated)
            except (ValueError, TypeError):
                from_datetime = None
        # ── end PIT ──────────────────────────────────────────────────────

        # strategy_task：as_of 存在时阻止策略评估（可能读取未来市场数据）
        if self._pit_as_of is not None:
            # 即使有 PIT 证据，strategy_agent 的 assess() 仍然读取 iFinD 等
            # 实时市场数据，未受 as_of 约束。在正式合同验证该组合前默认阻断。
            if getattr(self, 'strategy_task', None):
                reply = ("[PIT 时点约束阻断] 当前指定了 as_of，策略评估（strategy_task）"
                         "可能从 iFinD 等源读取未来市场数据，已自动阻止。"
                         "请清除 as_of 后在探索模式下执行策略评估。")
                self.history.append({"role": "user", "content": user_text})
                self.history.append({"role": "assistant", "content": reply})
                return reply

        # strategy_task：不调 LLM，仅在 PIT 未拒绝时运行
        if getattr(self, 'strategy_task', None):
            from .strategy_agent import assess, render_observation, guard_question
            try:
                guard_question(self.strategy_task, user_text)
            except ValueError as exc:
                return str(exc)
            self.strategy_observation = assess(self.strategy_task,
                expected_evidence=getattr(self, 'strategy_evidence_identity', None))
            if not getattr(self, 'strategy_evidence_identity', None) and self.strategy_observation['evidence']:
                self.strategy_evidence_identity = self.strategy_observation['evidence']
            self._emit({'type':'strategy_observation', 'result':self.strategy_observation})
            if self.strategy_observation['status'] == 'data_insufficient':
                reply = render_observation(self.strategy_observation)
                self.history.extend([{'role':'user','content':user_text}, {'role':'assistant','content':reply}])
                return reply

        # ── PIT 模式：有证据时的静态对话构建 —— 早返回，不调用动态状态 ──────
        if self._pit_as_of is not None and pit_packet is not None and pit_packet["entries"]:
            from .rag_evidence import render_packet
            from .rag_answer_scope import bounded_answer
            from .rag_numeric_review import review_empirical
            bound = bounded_answer(user_text, pit_packet["entries"])
            if bound is not None:
                self._emit({"type": "reply", "text": bound})
                self.history.extend([{"role":"user","content":user_text},{"role":"assistant","content":bound}])
                return bound
            from ._paths import NOTES_DIR
            pit_context = render_packet(pit_packet, notes_dir=NOTES_DIR)
            # 固定构造: 仅 CHAT_SYSTEM + PIT 约束 + PIT 证据 + 用户消息
            # 不可调用: workflow.prompt / skills_prompt / source_context /
            #           restore_sources / is_followup / history / 其他动态状态
            convo = [
                {"role": "system", "content": CHAT_SYSTEM},
                {"role": "system", "content":
                    self._PIT_SYSTEM_CONSTRAINT.format(as_of=self._pit_as_of)},
                {"role": "system", "content":
                    "[PIT 检索结果]\n" + pit_context},
                {"role": "system", "content":
                    "[用户输入边界] 下一条 user 消息是提问或用户提供的材料，"
                    "未经历史时点核验，不得作为 PIT 证据，也不得据此断言历史事实；"
                    "依赖它的结论必须标注“未经历史来源核验”。"},
                {"role": "user", "content": user_text},
            ]
            # 直接进入 LLM 工具循环
            reply_text = ""
            json_retried = False
            budget = self.max_turns
            for turn in range(budget):
                if self.cancel_check is not None and self.cancel_check():
                    reply_text = "(已中断——本轮回复被手动停止，中断前的对话内容已保留)"
                    break
                try:
                    raw = self.client.chat(self._step_prompt(convo), self._render(convo))
                except Exception:
                    if self.cancel_check is not None and self.cancel_check():
                        reply_text = "(已中断——本轮回复被手动停止，中断前的对话内容已保留)"
                        break
                    raise
                try:
                    cmd = _extract_json(raw)
                    if not isinstance(cmd, dict):
                        raise ValueError('工具命令必须是JSON对象')
                except ValueError:
                    recovered = recover_reply(raw)
                    if recovered is not None:
                        out = self._exec_once(recovered)
                        if out.startswith('__REPLY__'):
                            reply_text = out[len('__REPLY__'):]
                            break
                        convo.append({'role': 'assistant', 'content': raw})
                        convo.append({'role': 'user', 'content': out})
                        continue
                    if not json_retried and looks_like_protocol(raw):
                        json_retried = True
                        convo.append({"role": "assistant", "content": raw})
                        convo.append({"role": "user",
                            "content": "请输出一个 JSON 工具/回复命令"})
                        continue
                    reply_text = recover_reply(raw, strict=False)
                    break
                act = str(cmd.get("action", ""))
                if act == "reply":
                    reply_text = str(cmd.get("text", "") or cmd.get("reply", ""))
                    break
                out = self._exec_once(cmd)
                if out.startswith('__REPLY__'):
                    reply_text = out[len('__REPLY__'):]
                    break
                convo.append({"role": "assistant", "content": _fmt_json(cmd)})
                convo.append({"role": "user", "content": out})
            # ── PIT 引用完整性守卫 ──────────────────────────────────────
            # 两层：① 引用编号存在性（必须来自本轮证据包）② 摘录与回答的共享内容
            # 检查（启发式，不足以确认支持时标为未核验，绝不声称已核验）。
            # 证据编号格式固定为 KB<数字>；不再用宽松的 [A-Z]{2,}[\d-]+，
            # 以免把 HS300/CSI300 等普通代码误判为证据编号并整条拒答。
            # 安全原则：reply_text 在通过守卫前绝不 emit reply 事件。
            if self._pit_as_of is not None and pit_packet and reply_text:
                valid_ids = {str(e.get("evidence_id", "")) for e in
                             pit_packet.get("entries", []) if e.get("evidence_id")}
                valid_ids.discard("")
                cited_ids = {m.group(1).upper() for m in
                             re.finditer(r"(?<![A-Za-z0-9])(KB\d+)(?![0-9])",
                                         reply_text, re.IGNORECASE)}
                invalid_citations = cited_ids - valid_ids
                if invalid_citations:
                    # 引用了不在本轮证据包中的编号：无法区分“编造”与“误解”，
                    # 但任何伪造引用都意味着事实主张可能不受证据支持 → 整条拒绝。
                    bad_list = ", ".join(sorted(invalid_citations))
                    reply_text = (
                        f"[PIT 安全拒绝] 模型回复中包含在 PIT 证据包中不存在"
                        f"的证据编号（{bad_list}），表明模型可能编造了"
                        f"不受检索结果支持的陈述。该回复已被系统拦截并清空。\n"
                        f"\n问题重现：{user_text}\n"
                        f"\n请重新提问。PIT 约束模式下必须严格基于提供的检索结果作答。"
                    )
                    self._emit({'type': 'reply', 'text': reply_text})
                    self.history.append({"role": "user", "content": user_text})
                    self.history.append({"role": "assistant", "content": reply_text})
                    return reply_text
                # 内容支持性：仅做共享内容启发式，结论最多标到“未核验”。
                by_id = {str(e.get("evidence_id", "")): e for e in
                         pit_packet.get("entries", []) if e.get("evidence_id")}
                unsupported = sorted(
                    cid for cid in (cited_ids & valid_ids)
                    if _citation_overlap(reply_text, str(by_id[cid].get("excerpt", ""))) <= 0.0)
                notes = []
                reply_text, empirical_checks = review_empirical(reply_text, pit_packet["entries"])
                unbound = [row["sentence"] for row in empirical_checks]
                if unbound:
                    notes.append("第 " + "、".join(map(str,unbound)) + " 句的实证陈述未逐句绑定原文，数字、单位及范围待核验")
                if invalid_citations or unsupported:
                    notes.append("引用内容支持性未通过自动核验")
                if not (cited_ids & valid_ids):
                    notes.append("本回答未引用本轮 PIT 证据")
                if notes:
                    reply_text = (reply_text.rstrip() +
                        "\n\n[系统标注] " + "；".join(notes) +
                        "。相关历史事实性结论视为未核验，不作为已证实陈述。")
                    if self.verbose:
                        print(f"\n[PIT Chat] {reply_text}")
                    self._emit({'type': 'reply', 'text': reply_text,
                                'citation_check': {
                                    'status': 'unverified',
                                    'cited': sorted(cited_ids & valid_ids),
                                    'unsupported': unsupported,
                                    'sentence_checks': empirical_checks,
                                    'note': "；".join(notes)}})
                    self.history.append({"role": "user", "content": user_text})
                    self.history.append({"role": "assistant", "content": reply_text})
                    return reply_text
            # 通过引用完整性守卫后，才 emit reply
            if self.verbose:
                print(f"\n[PIT Chat] {reply_text or '(空)'}")
            if reply_text:
                self._emit({'type': 'reply', 'text': reply_text})
            self.history.append({"role": "user", "content": user_text})
            self.history.append({"role": "assistant", "content": reply_text})
            return reply_text

        # ── 非 PIT 模式（或 PIT 零证据早返回），正常动态对话构造 ──────────
        # 仅认可当前这条用户输入中的显式命名；不沿用旧名称，防止陈旧授权在后续轮次
        # 被模型拿来触发真实预筛。
        self._turn_mine_calls = 0
        self._turn_approved_name = _user_approved_factor_name(user_text)
        self._turn_confirm_authorized = _user_approved_confirmation(user_text)
        self._turn_terminal_reply = ""
        self._turn_hypothesis_requested = bool(_HYPOTHESIS_REQUEST_RE.search(user_text))
        # An explicit request for a candidate makes a formula in reply text a deliverable.
        # A quoted formula in a review or explanation may legitimately be invalid.
        self._turn_candidate_requested = bool(re.search(
            r'(?:^|[。！？；\n])\s*(?:请\s*)?(?:帮我|为我)?(?:给出|提出|生成|设计|写出|修正|修复)'
            r'(?:一个|一条|一组|几个|新的|可执行的|因子|量化|的|\s)*'
            r'(?:候选|公式|表达式)', user_text))
        if re.search(r'(生成|给我|设计|写|给出|提出|构造|修正|要).{0,22}(反转|超跌|均值回归).{0,12}(因子|公式|表达式)',user_text):
            self._turn_candidate_requested=True
        self._turn_hypothesis_repaired = False
        self._turn_workflow_repaired = False
        self._turn_tool_cache = {}
        self._turn_repeat_streak = 0
        from .chat_research_state import is_followup, source_context, restore_sources
        self._costeer_used = False
        self._turn_continuation = is_followup(user_text, self.history)
        self.tools.research_intent = str(user_text)
        if self._turn_continuation or self._turn_approved_name:
            from .direction_check import _declared_family
            if not _declared_family(str(user_text)):
                prior=next((m["content"] for m in reversed(self.history) if m.get("role")=="user" and _declared_family(str(m.get("content","")))), "")
                if prior: self.tools.research_intent = str(prior)+" "+str(user_text)
        self._turn_search_redirects = 0
        self.tools.sources = restore_sources(self.tools.sources, self.tools.notes_dir)
        self._turn_requires_pdf = bool(_PAPER_INTENT_RE.search(str(user_text or ""))) and not self._turn_continuation
        # Preserve paper provenance across follow-up naming/selection turns.
        self.tools.paper_context_required = bool(self._turn_requires_pdf or
            getattr(self.tools, "paper_context_required", False))
        self._turn_pdf_gate_rejections = 0
        self._turn_pdf_requirement_satisfied = self.tools.has_verified_pdf() if self._turn_continuation else False
        # 七段合同校验状态(方案 §3.2, 2026-10-15): 每轮复位, 修复仅限 1 次
        self._turn_contract_repaired = False
        self._turn_contract_status = ""
        self._turn_formula_repaired = False
        convo = [
            {"role": "system", "content": CHAT_SYSTEM},
            {"role": "system", "content":
                f"[Hermes 技能清单]\n{self.tools.bridge.skills_prompt()}"
                "\n[技能路由] 因子定义/前视/数据时点/成本 → read_skill certalpha-factor-research；"
                "审读或比较实验、判断结论能否写入报告 → certalpha-experiment-review；"
                "功能实现、指标口径、部署是否生效 → certalpha-project-qa。"
                "混合问题可依次加载两个技能；简单定义性问题不必加载。"
                "使用技能后必须在回答中写明用了哪个技能、读到了哪些证据、哪些缺失。"},
            *self.history,
            {"role": "user", "content": user_text},
        ]
        if self.workflow is not None:
            convo.insert(1, {'role': 'system', 'content': self.workflow.prompt()})
        # 非 PIT 模式：注入探索模式标注
        if self._pit_as_of is None and convo[1]["content"].startswith("[Hermes 技能清单]"):
            skill_prompt = convo[1]["content"]
            convo[1] = {"role": "system", "content":
                skill_prompt + "\n\n[探索模式] 当前未指定 as_of（时点约束），"
                "可用工具以本步骤清单为准。"}
        if not getattr(self, 'strategy_task', None) and re.search(r'行情|快照|同花顺|分红|交叉验证|全市场|akshare|baostock|baoshare', user_text, re.I):
            from datetime import datetime
            from zoneinfo import ZoneInfo
            market_clock = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
            convo.insert(1, {'role': 'system', 'content':
                '[行情任务] 当前上海时间 ' + market_clock +
                '。先 read_skill market-data-operations。当日有限标的行情使用 market_snapshot，'
                '按真实工具回执报告时间、单位和校验状态。未调用成功不得编造价格；'
                '与金融论文研究无关的行情请求无需搜论文。'})
        if getattr(self, 'strategy_task', None):
            convo.insert(1, {'role':'system', 'content':
                '[只读策略问股] 仅解释以下服务器数据观察。不能据此给出已确认的买卖许可或胜率。'
                '当前模式不能预筛、生成代码、写知识库或提交确认；需要这些操作时说明进入相应研究流程。'
                'assess_strategy 工具无参数，复用本轮凭证。低波动是相对因子，单只值不能确定买入。'
                '多策略方向来自不同期限和机制，冲突时逐条说明，禁止多数票或自造置信概率。\n' +
                json.dumps(self.strategy_observation, ensure_ascii=False)})
        convo.insert(2, {'role': 'system', 'content': source_context(self.tools.sources)})
        if getattr(self.tools,'observation_refs',[]):
            refs=list(self.tools.observation_refs)[:8]
            convo.insert(2,{'role':'system','content':'本轮已绑定的问股观察，仅作假设来源。计划自动带上这些引用，禁止另选历史编号。'+json.dumps(refs,ensure_ascii=False)})
        if self._turn_continuation:
            convo.insert(3, {'role': 'system', 'content':
                '[本轮为前文追问] 延续历史中的论文、经济假设与候选，禁止重新搜索或随机换论文。'
                '已有原文从会话来源账本读取；旧回答不等于证据。只要求表达式时不要先索要名称。'
                '缺少具体字段就报告缺口，不得用价格占位式替换原经济机制。'})
        if self._turn_hypothesis_requested:
            convo.append({'role': 'system', 'content':
                '[本轮交付] 用户需要一个可证伪假设、所需数据和验证方法。'
                '完成必要的原文阅读后交付七节研究草稿及 contract。'
                '验证方法是设计说明，不等于批准执行；不要为回答问题调用挖掘、导出、'
                '保存、金融NLI等需要计划批准的动作，未运行的验证标为待核验。'})
        if self.tools.paper_context_required:
            from .nature_skills import reading_guidance
            try:
                guidance = reading_guidance()
            except (OSError, ValueError, KeyError) as exc:
                guidance = ("[Nature Skills 未加载] " + str(exc)[:160] +
                    "。不可声称已运行 Nature Skills 工作流；继续原项目证据与数据检查。")
            convo.insert(2, {"role": "system", "content": guidance})
        reply_text = ""
        json_retried = False
        budget = PAPER_MAX_TURNS if self._turn_requires_pdf and self._default_turn_budget else self.max_turns
        for turn in range(budget):
            # 中断检查(2026-10-06): 用户点「停止」后不再发起下一次模型调用,
            # 直接以中断说明收口 —— 上方 history/messages 中断前内容原样保留。
            if self.cancel_check is not None and self.cancel_check():
                reply_text = "(已中断——本轮回复被手动停止，中断前的对话内容已保留)"
                break
            try:
                raw = self.client.chat(self._step_prompt(convo), self._render(convo))
            except Exception:            # noqa: BLE001
                if self.cancel_check is not None and self.cancel_check():
                    reply_text = "(已中断——本轮回复被手动停止，中断前的对话内容已保留)"
                    break
                raise
            try:
                cmd = _extract_json(raw)
                if not isinstance(cmd, dict):
                    raise ValueError('工具命令必须是JSON对象')
            except ValueError:
                recovered = recover_reply(raw)
                if recovered is not None:
                    # Recovery is reply-only and still uses all normal gates.
                    out = self._exec_once(recovered)
                    if out.startswith('__REPLY__'):
                        reply_text = out[len('__REPLY__'):]
                        self._emit({'type': 'reply', 'text': reply_text})
                        break
                    convo.append({'role': 'assistant', 'content': raw})
                    convo.append({'role': 'user', 'content': out})
                    continue
                # 协议自愈(2026-09-10 部署审计): 模型偶尔在动作轮吐出畸形 JSON
                # (如 "max":5" 多一个引号)。此前直接把原始 JSON 当"人话"回给用户 ——
                # 评委端表现为 agent 突然说机器话。先纠偏重试一次, 仍失败才回退。
                if not json_retried and looks_like_protocol(raw):
                    json_retried = True
                    convo.append({"role": "assistant", "content": raw})
                    convo.append({"role": "user", "content":
                        "[SYSTEM] 上一条 JSON 格式错误无法解析。请重新输出**一个合法**的"
                        " JSON 动作对象(注意引号配对), 或改用 {\"action\":\"reply\",\"text\":...} "
                        "用人话汇报。"})
                    continue
                if looks_like_protocol(raw):
                    reply_text = FORMAT_ERROR
                    self._emit({'type': 'reply', 'text': reply_text})
                    break
                if self._turn_requires_pdf and not self._turn_pdf_requirement_satisfied:
                    self._turn_pdf_gate_rejections += 1
                    if self._turn_pdf_gate_rejections <= 1:
                        convo.append({"role": "assistant", "content": raw})
                        convo.append({"role": "user", "content":
                            "[SYSTEM] 论文原文门禁未通过：禁止直接用人话结束。请输出合法 JSON，"
                            "先 search_papers，再 download_paper_pdf；只有本地 PDF 校验且正文"
                            "抽取成功后才可 reply。"})
                        continue
                    reply_text = ("本轮未形成论文级结论：原论文 PDF 尚未成功下载、校验并"
                                  "完成正文抽取。系统已阻止用摘要替代原文。")
                    break
                # Plain-text fallbacks must pass the same formula gate as JSON replies.
                out = self._exec_once({'action': 'reply', 'text': raw.strip()})
                if out.startswith('__REPLY__'):
                    reply_text = out[len('__REPLY__'):]
                    self._emit({'type': 'reply', 'text': reply_text})
                    break
                convo.append({'role': 'assistant', 'content': raw})
                convo.append({'role': 'user', 'content': out})
                continue
            out = self._exec(cmd)
            if out.startswith("__REPLY__"):
                reply_text = out[len("__REPLY__"):]
                self._emit({"type": "reply", "text": reply_text})
                break
            if self._turn_terminal_reply:
                reply_text = self._turn_terminal_reply
                self._emit({"type": "reply", "text": reply_text})
                break
            if self.verbose:
                print(f"  [tool] {cmd.get('action')} → {out[:120]}...")
            convo.append({"role": "assistant", "content": raw})
            convo.append({"role": "user",
                          "content": f"[工具结果]\n{out}\n\n请继续(每轮一个 JSON)。"
                                     f"剩余工具轮次 {budget-turn-1}；复用已有材料，不重复相同调用。"})
            if self._turn_repeat_streak >= 2:
                reply_text = self._finish_turn(convo, '模型连续重复相同工具请求，已阻止重复执行')
                break
        else:
            reply_text = self._finish_turn(convo, '本轮工具预算已用完')
        # Persist generated prose separately from the immutable original card.
        # This is a machine draft receipt, never a workflow approval or certificate.
        if (getattr(self.tools, 'workflow_isolated', False)
                and getattr(self.tools, 'paper_context_required', False)
                and reply_text and not reply_text.startswith('(已中断')):
            primary = next((s for s in self.tools.sources if s.get('pdf_verified')
                            and s.get('rag_doc') and s.get('library_status') != 'RECYCLED'), None)
            if primary:
                try:
                    from .literature_library import save_machine_draft
                    primary['machine_draft_doc'] = save_machine_draft(
                        self.tools.shared_notes_dir, primary['rag_doc'], reply_text,
                        str(self.workflow.state['task_id']))
                except (OSError, ValueError, TimeoutError) as exc:
                    reply_text += '\n\n[机器草稿未保存] ' + str(exc)
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": reply_text})
        return reply_text

    @staticmethod
    def _render(convo: list[dict]) -> str:
        """把对话压平成 client.chat(system, user) 的 user 串。"""
        parts = []
        for m in convo:
            if m["role"] == "system":
                parts.append(f"[SYSTEM] {m['content']}")
            else:
                parts.append(f"[{m['role'].upper()}] {m['content']}")
        return "\n\n".join(parts)
