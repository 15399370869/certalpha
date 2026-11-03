"""对话式研究助手 — 与模型对话爬取论文/文章并产出精读概要.

架构: 多轮对话 + JSON-command 工具协议(与 llm_adapter._extract_json 同风格)。
模型每轮输出 {"action": ..., ...}; ChatSession 执行动作并把观测回喂,
直到模型输出 {"action": "reply", "text": ...} 面向用户的话。

动作面(模型可见):
    search_papers {query, max}   检索论文(Hermes arxiv 技能脚本优先)
    fetch_url     {url}          抓网页/文章正文(urllib + 剥标签)
    random_paper  {topic?}       按主题随机抓一篇(无主题则随机金融分类)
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
from urllib import request as _urlreq

from .hermes_bridge import HermesBridge
from .llm_adapter import _extract_json

MAX_TURNS = 8                 # 一次用户输入内最多工具往返
# 真实预筛会写入研究台账并消耗计算预算，不能让模型在同一用户回合内试错搜索。
# 批量探索必须另走显式、预注册且用户确认的工作流，不能借对话工具循环隐式发生。
MAX_MINE_CALLS_PER_TURN = 1
FETCH_CHARS = 14000           # 回喂给模型的单页正文上限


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
        # evidence_level 描述来源可支持的范围；不把摘要检索误作已验证结论。
        self.sources: list[dict] = []   # [{n, id, url, title, excerpt, evidence_level}]
        self.last_results: list[dict] = []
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
                    evidence_level="论文摘要检索线索（未完成原文核验）")

    def search_papers(self, query: str, max_results: int = 5) -> str:
        try:
            out = self.bridge.run_script("arxiv", "scripts/search_arxiv.py",
                                         [query, "--max", str(max_results)])
        except Exception:  # noqa: BLE001 — 技能脚本不可用 → 直连 API 兜底
            return self._arxiv_direct(query, max_results)
        # skill 输出同样登记来源账本, 保证回复能附链接
        if out:
            self._register_skill_results(out)
        return out or "(检索无结果)"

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
                evidence_level="论文摘要检索线索（未完成原文核验）")
            results.append({"id": aid, "url": url, "title": title})
            lines.append(f"[{aid}] {title}\n  摘要: {summ}\n  全文: {url}")
        self.last_results = results or self.last_results
        return "\n\n".join(lines) or "(检索无结果)"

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
        except Exception:  # noqa: BLE001 — 技能不可用 → 直连兜底
            pass
        return self._arxiv_random_direct(cat)

    def _arxiv_random_direct(self, cat: str) -> str:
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
            evidence_level="论文摘要检索线索（未完成原文核验）")
        return (f"(随机分类 {cat})\n[{aid}] {title}\n摘要: {summ}\n"
                f"全文: https://arxiv.org/abs/{aid}")

    # ------------------------------------------------------------------
    def _register_source(self, sid: str, url: str, title: str, *,
                         excerpt: str = "",
                         evidence_level: str = "来源链接（待核验）") -> int:
        for s in self.sources:
            if s["id"] == sid:
                if excerpt and not s.get("excerpt"):
                    s["excerpt"] = excerpt[:500]
                if evidence_level.startswith("网页原文"):
                    s["evidence_level"] = evidence_level
                return s["n"]
        n = len(self.sources) + 1
        self.sources.append({"n": n, "id": sid, "url": url, "title": title,
                             "excerpt": excerpt[:500],
                             "evidence_level": evidence_level})
        return n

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

    def mine_factor(self, expression: str, name: str = "", hypothesis: str = "",
                    family: str = "price_volume", mode: str = "prescreen",
                    timeout_s: int = 600, data_source: str = "static",
                    universe: str = "zz1000", start_date: str = "",
                    end_date: str = "", demo: bool = False) -> str:
        """因子挖掘全链验证: 复用工作台同一执行器(_ws_run_factor.py 子进程)。

        与「回测进程」页完全同口径: 同一表达式白名单沙箱、同一预筛契约阈值、
        同一 trial ledger 记账(失败同等入档)、同一待确认队列。
        mode=prescreen 预筛(秒级~分钟级); mode=confirm 严格确认(全链:
        前视检测/DSR/PBO/holdout 一次性封存终审)。
        data_source=static 本地HS300快照 | wind Wind日线世界(data_wind/,
        用户裁定 2026-09-13: 全面禁用 akshare)。
        demo=True(无行情缓存的纯代码包环境) → 合成面板离线演示, 与网页
        「回测进程」页同一回退口径(2026-09-10 部署审计: 修复对话内挖掘
        在无缓存环境直接报错、而网页却有演示回退的不对称)。
        """
        import json as _json
        import subprocess as _sp
        import tempfile as _tf
        import uuid as _uuid
        from ._paths import RUNS_DIR
        expr = str(expression or "").strip()
        if not expr:
            return "(mine_factor 需要非空 expression)"
        if mode not in ("prescreen", "confirm"):
            mode = "prescreen"
        run_dir = Path(RUNS_DIR) / "workspace" / f"chat_{_uuid.uuid4().hex[:8]}"
        run_dir.mkdir(parents=True, exist_ok=True)
        started_at = time.strftime("%Y-%m-%d %H:%M:%S")
        script = Path(__file__).resolve().parents[1] / "scripts" / "_ws_run_factor.py"
        # 修复: 用项目 venv 解释器(与 workspace_server 同逻辑)——服务器进程的
        # sys.executable 可能没有 pandas(如 Hermes venv), 子进程会 ModuleNotFoundError。
        _venv_py = script.parent.parent / ".venv" / "Scripts" / "python.exe"
        py = str(_venv_py) if _venv_py.exists() else sys.executable
        cmd = [py, str(script), "--mode", mode,
               "--factor-id", f"chat_{_uuid.uuid4().hex[:8]}",
               "--name", (name or expr)[:60], "--expression", expr,
               "--family", family or "price_volume",
               "--hypothesis", (hypothesis or "对话式挖掘候选")[:200],
               "--mechanism", "", "--workdir", str(run_dir)]
        # 离线演示回退(2026-09-10 部署审计): 无行情缓存的纯代码包环境,
        # 与网页「回测进程」页同一合成面板口径; 结果如实标注 demo=True。
        # 例外: 用户显式要求 wind 真实数据时绝不降级为演示(缺数据即如实报错)。
        effective_demo = (bool(demo) or self.demo_fallback) and (data_source != "wind")
        if effective_demo:
            cmd.append("--demo")
        # wind 数据源透传(与回测进程页同参数)
        elif data_source and data_source != "static":
            cmd += ["--data-source", data_source, "--universe", universe or "zz1000"]
            if start_date:
                cmd += ["--start-date", start_date]
            if end_date:
                cmd += ["--end-date", end_date]
        try:
            proc = _sp.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           timeout=timeout_s, cwd=str(script.parent.parent))
        except _sp.TimeoutExpired:
            return f"(挖掘超时 {timeout_s}s; 表达式已入台账目录 {run_dir.name})"
        result = None
        for line in reversed((proc.stdout or "").splitlines()):
            if line.startswith("##WS_RESULT## "):
                try:
                    result = _json.loads(line[len("##WS_RESULT## "):])
                except _json.JSONDecodeError:
                    pass
                break
        if result is None:
            err = (proc.stderr or "")[-300:]
            return f"(挖掘执行失败 exit={proc.returncode}: {err})"
        st = result.get("status", "failed")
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
        hist_note = self._record_chat_run(
            run_dir, mode=mode, status=st, result=result, expr=expr,
            name=name, hypothesis=hypothesis, family=family,
            started_at=started_at, stdout_tail=(proc.stdout or "")[-2500:],
            stderr_tail=(proc.stderr or "")[-1200:])
        lines.append(f"[可复查] {hist_note}")
        return "\n".join(lines)

    @staticmethod
    def _record_chat_run(run_dir: Path, *, mode: str, status: str, result: dict,
                         expr: str, name: str, hypothesis: str, family: str,
                         started_at: str, stdout_tail: str, stderr_tail: str) -> str:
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
        exec_mode = "对话式挖掘（AI 对话 mine_factor）"
        # demo 如实标注(2026-09-10 部署审计): 此前硬编码 False, 合成面板演示的
        # 对话挖掘在历史页被伪装成真实回测 —— 违反「理论/合成成分如实标注」纪律。
        _is_demo = bool(result.get("demo"))
        # 1) 历史行(与 _append_history 同字段)
        entry = {"runId": run_id, "kind": mode, "status": status,
                 "startedAt": started_at, "finishedAt": finished_at,
                 "executionMode": exec_mode, "demo": _is_demo, "factor": factor,
                 "reason": str(result.get("reason", "")),
                 "protocol_hash": result.get("protocol_hash") or fp.get("protocol", ""),
                 "protocol_name": fp.get("protocol_name", "") or "",
                 "protocol_version": fp.get("protocol_version", "") or "",
                 "stderr_tail": stderr_tail[-500:]}
        hist_file = run_dir.parent / "history.jsonl"
        try:
            hist_file.parent.mkdir(parents=True, exist_ok=True)
            with open(hist_file, "a", encoding="utf-8") as f:
                f.write(_json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as e:
            return f"历史写入失败({e})"
        # 2) 报告快照(与 _snapshot_report 同字段) → 「报告」按钮可读
        snap = {"runId": run_id, "kind": mode, "status": status,
                "factor": factor, "metrics": result.get("metrics", {}),
                "series": result.get("series", {}), "chart": result.get("chart", {}),
                "reason": str(result.get("reason", "")), "fingerprints": fp,
                "n_trials": result.get("n_trials"), "elapsed_s": result.get("elapsed_s"),
                "data": result.get("data", {}), "fwd_timing": result.get("fwd_timing"),
                "executionMode": exec_mode, "stdout": stdout_tail,
                "stderr": stderr_tail, "exitCode": 0,
                "startedAt": started_at, "finishedAt": finished_at}
        try:
            (run_dir / "report_snapshot.json").write_text(
                _json.dumps(snap, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass
        return f"已写入「历史结果」页 runId={run_id}"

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
                    f"请修正表达式后重试——只允许白名单算子与 close/volume/high/low/open/amount 及估值变量(pe_ttm/pb/ps 等, 需数据源挂载)")
        saved_path = ""
        if save:
            sdir = Path(RUNS_DIR) / "workspace" / "strategies"
            sdir.mkdir(parents=True, exist_ok=True)
            safe = "".join(c for c in fname if c.isalnum() or c in "_- ") or "chat_factor"
            p = sdir / f"{safe}.py"
            p.write_text(code, encoding="utf-8")
            saved_path = str(p)
        n_lines = len(code.splitlines())
        head = (f"[回测代码已生成] 因子「{fname}」表达式={normalize_expression(expr)}\n"
                f"[存储] {'已存入策略库: ' + saved_path if saved_path else '未存储'}\n"
                f"[完整性] {n_lines} 行, 含下单API探测层/get_price三态适配/分批取数/"
                f"涨跌停停牌ST四重守卫/T+1开盘成交/traceback诊断, 可整文件粘贴聚宽\n"
                f"[提示] 用户在「回测进程」页可完整查看/编辑/重命名此代码\n"
                f"```python\n{code[:1200]}\n```\n(代码较长, 上方为节选; 全文已存策略库)")
        return head

    def save_digest(self, title: str, problem: str, method: str,
                    evidence: str, conclusion: str, factor_ideas: str,
                    citations: list) -> str:
        """精读概要落盘 → data/reading_notes_chat_*.md(自动进 KB RAG 语料)。"""
        lines = [f"# 精读概要: {title}",
                 "",
                 f"> 来源: 对话式研究助手 ｜ 生成时间: "
                 f"{time.strftime('%Y-%m-%d %H:%M:%S')}",
                 "",
                 "## 问题", problem, "",
                 "## 方法", method, "",
                 "## 数据与实证", evidence, "",
                 "## 结论", conclusion, "",
                 "## 可挖掘因子方向", factor_ideas, "",
                 "## 引用来源"]
        for c in citations:
            try:
                idx = int(re.sub(r"\D", "", str(c)) or c)
            except (ValueError, TypeError):
                idx = 0
            src = next((s for s in self.sources if s["n"] == idx), None)
            if src:
                lines.append(f"- [{src['n']}] {src['title']} — {src['url']}")
            elif str(c).startswith("http"):
                lines.append(f"- {c}")
            # 账本外编号不落盘(防编造), 静默丢弃
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        fname = f"reading_notes_chat_{time.strftime('%Y%m%d_%H%M%S')}.md"
        path = self.notes_dir / fname
        k = 2
        while path.exists():              # 同秒多次落盘不覆盖
            path = self.notes_dir / f"reading_notes_chat_{time.strftime('%Y%m%d_%H%M%S')}_{k}.md"
            k += 1
        path.write_text("\n".join(lines), encoding="utf-8")
        return f"已保存: {path} (已进入知识库 RAG 语料)"


# ---------------------------------------------------------------------------
# ChatSession
# ---------------------------------------------------------------------------

CHAT_SYSTEM = """你是 CertAlpha 对话式研究助手。用户会让你检索/爬取指定论文或
随机抓取文章, 并产出精读概要。你每轮只输出一个 JSON 对象:
{"action": "...", ...}
可用 action:
- {"action":"search_papers","query":"关键词","max":5}      检索论文
- {"action":"fetch_url","url":"https://..."}               抓取网页正文
- {"action":"random_paper","topic":"可选主题"}              随机抓一篇
- {"action":"list_skills"} / {"action":"read_skill","name":"技能名"}  Hermes技能
- {"action":"mine_factor","expression":"rank(...)","name":"因子名",
   "hypothesis":"一句话假设","family":"reversal|lowvol|momentum|volume|
   price_volume|liquidity|event|fundamental","mode":"prescreen|confirm",
   可选 "subfamily":"value|quality|growth|earnings|balance|cashflow|investment"
   (fundamental 族建议给, 其他族不给),
   "data_source":"static|wind","universe":"hs300|zz500|zz1000"}
   因子挖掘全链验证(与回测进程页同口径同台账): prescreen=预筛(RankIC/ICIR/
   覆盖度/换手, 分钟级); confirm=严格确认(前视/DSR/PBO/holdout 全链, 较慢)。
   data_source=wind 时用本机 data_wind/ 的 Wind 日线世界(用户裁定 09-13, 禁 akshare)。
   本机无行情缓存时自动以合成面板离线演示执行(结果如实标注 demo), 不必因此拒挖——
   直接 mine_factor 即可拿到预筛链全指标的演示读数, 汇报时注明「合成面板演示」。
   表达式必须只用下方「表达式硬边界」白名单算子; 编译失败会被清晰拒绝并回喂原因。
- {\"action\":\"list_factor_history\",\"expression\":\"可选当前表达式\",\"top\":12}
   翻阅本工作台全部因子历史成功率(成功/被拒/重复分布 + 按算子族分组 + 成功因子清单)。
   传 expression 时额外: 对比当前表达式与历史成功因子的算子重叠度, 给出同族达标因子。
   **必须主动使用**: 凡评估/讨论/优化任一因子, 先调本工具查历史胜率, 再下结论——
   尤其是 mine_factor 结果被拒后, 必须调用它对比历史: 若当前因子被拒但历史同类通过,
   要指出「信号退化/拥挤/窗口不当」并给出改进为历史验证形态(如量价背离)的建议。
- {"action":"gen_strategy_code","expression":"rank(...)","name":"用户命名",
   "hypothesis":"一句话假设","save":true}
   把已验证/已讨论的因子表达式生成**完整可粘贴聚宽策略代码**(含下单探测/
   三态行情适配/涨跌停停牌ST守卫/T+1成交), 并自动存入策略库。
   **name 必须使用用户亲自命名的名字**——生成代码前先问用户"这个策略叫什么名字?",
   用户没给名字之前不得调用本动作(不得替用户起名)。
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

纪律: citations 只允许引用本轮工具结果中出现过的来源编号/URL, 禁止编造;
正文只基于已抓取文本; 精读概要的"可挖掘因子方向"须说明经济机制与数学形式。
**引用来源必须来自本轮 search_papers/fetch_url 爬取到的真实网页, 格式:
"标题 | https://…" 并给出可点击链接; 禁止引用本地知识库文档, 禁止编造链接。**
**经济理论假设生成契约（必须逐项输出，不得跳项或先给公式）**：当用户要求提出、改写或
评估因子假设时，先检索至少一条相关来源；随后在最终 reply 中固定使用以下七个小节：
1. 市场异常或经济机制；2. 可证伪假设；3. 可观测变量；4. 因子表达式；5. 已知失效场景；
6. 所需验证口径；7. 证据来源与可信等级。第 7 节每条来源都必须给出“论文标题、完整链接、
不超过 60 字的原文/摘要摘录、证据等级”。证据等级只能使用：
“网页原文摘录（须人工核验）”“论文摘要检索线索（未完成原文核验）”或“无直接证据”；
不得把摘要检索称为因果证明、不得编造摘录。若无可核验来源，明确写“无直接证据”，并停止
把该假设描述为有理论支持。
**链接回显纪律: 凡本轮调用过 search_papers / random_paper / fetch_url, 结束前的
最后一次 reply 必须包含「📎 文章链接」小节, 逐条列出本轮爬取到的每篇文章
(标题 | 完整 URL, 一行一条, URL 从工具结果原样复制, 不得省略或缩写);
save_digest 落盘成功后同样在该小节附上精读概要文件名。**
凡提出或讨论任一因子, 必须**默认给出统一「原理」**三段: 数学原理(构造/无量纲化/
窗口与时序定义)、经济原理(所属异象机制归类)、金融原理(组合方向与主要风险来源)。
公式书写规范: 行内公式用 \\(...\\) 包裹、独立公式用 \\[...\\]; 求和用 \\sum_{k=1}^{20}
(禁止 Unicode Σ), 希腊字母用 \\lambda 等 LaTeX 命令(禁止 λμσ 原字符), 分数用 \\frac。
**表达式硬边界(违反即废): 变量只允许 factor_contract 能力合同按当前数据源列出的字段(价量 close/volume/high/low/open/amount + 该数据源实际挂载的估值/预期/财务字段; static 可用估值与财务比率, wind 可用 Wind 财务原生与派生比率; 未挂载字段在编译期被明确拒绝, 属正常数据边界而非表达式错误, 与编译沙箱/principles/AI自动生成提示词同源); family=fundamental 时表达式必须至少引用一个基本面字段; 算子只允许
ts_mean/ts_std/delay/rank/ts_delta/corr/slp/abs/ts_sum/ts_max/ts_min/ts_quantile/
ts_count/ema/sign/ts_rank/idx_max/idx_min/resi/rsquare/wma/clip; 禁止任何其他函数调用、
禁止 import/eval/exec/属性访问/下标/字符串字面量。** 给出因子时必须附表达式
(如 rank(-ts_std(close/delay(close,1)-1, 20))), 表达式只允许上述算子与变量。
**命名纪律: 凡进入挖掘/生成代码环节的因子, 名称必须由用户给定; 若用户未命名, 先 reply 询问名称, 拿到名字后再调用 mine_factor / gen_strategy_code(name=用户给的名字)。禁止自作主张起名。**
需要多步时逐个 action 调用, 每轮一个。

**输出排版规范(必须遵守, 面向最终用户可见文本):**
- 结论/报告类输出用 # / ## / ### 三级标题分层; 关键数值(IC、ICIR、收益率等)用 **粗体** 高亮。
- 成功项标 [OK], 失败项标 🚫 或 [X]; 段落间空一行; 中英文之间加空格。
- 多因子对比一律用 Markdown 表格: 表头分隔线, 数值列保留 3 位小数, 判定列用 🚫/[OK]。
- 专业术语首次出现附中文全称, 如 ICIR(信息系数信息比率)、PBO(回撤缓冲区)。
- 内部 Word 排版契约（不得在对话中提及、复述、附录或生成「样式映射建议」）：
  标题对应 Word 微软雅黑加粗：一级 16pt、二级 14pt、三级 12pt；正文对应宋体/Times New Roman
  11pt、1.5 倍行距、段前段后 6pt；独立公式对应 Cambria Math 11pt 且居中；表格 9pt、
  表头加粗浅灰底纹（RGB 240,240,240）、0.5pt 边框；关键数值加粗并以深蓝
  （RGB 0,70,150）强调。网页对话只输出内容语义与 Markdown 结构，不输出任何上述样式说明。
- 格式化不得改变事实与数值本身, 只重排呈现。"""


class ChatSession:
    """多轮对话 + 工具循环。client: AutoModelClient/OpenAICompatClient/Scripted。

    on_event: 实时事件回调(仿 Hermes stream_events 词汇, 仅供展示不入历史):
        {"type": "tool",   "action": str, "ok": bool, "dur_ms": int, "preview": str}
        {"type": "reply",  "text": str}
    CLI 默认 None → 打印到 stdout(原行为)。
    """

    def __init__(self, client, bridge: HermesBridge | None = None,
                 notes_dir: str = "", max_turns: int = MAX_TURNS,
                 verbose: bool = True, on_event=None, cancel_check=None):
        self.client = client
        self.tools = _Tools(bridge=bridge, notes_dir=notes_dir)
        self.max_turns = max_turns
        self.verbose = verbose
        self.on_event = on_event
        # cancel_check: 无参可调用, 返回 True 表示用户已请求中断(2026-10-06)。
        # 由 ChatManager 每轮刷新; CLI 不传 → 永不中断(原行为)。
        self.cancel_check = cancel_check
        self.history: list[dict] = []   # 跨输入的对话记忆(用户/助手摘要级)
        # 下列字段只覆盖当前 user turn；每次 send() 起始处会重置。
        self._turn_mine_calls = 0
        self._turn_approved_name = ""
        self._turn_confirm_authorized = False
        self._turn_terminal_reply = ""

    def _emit(self, ev: dict):
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:  # noqa: BLE001 — 展示事件失败不阻塞对话
                pass

    # ------------------------------------------------------------------
    def _exec(self, cmd: dict) -> str:
        act = str(cmd.get("action", ""))
        t0 = time.perf_counter()
        try:
            if act == "search_papers":
                out = self.tools.search_papers(
                    str(cmd.get("query", "")), int(cmd.get("max", 5)))
            elif act == "fetch_url":
                url = str(cmd.get("url", ""))
                text = fetch_url_text(url)
                self.tools._register_source(
                    url, url, url, excerpt=" ".join(text.split())[:500],
                    evidence_level="网页原文摘录（须人工核验其与假设的对应关系）")
                out = f"(已抓取 {url}, 正文 {len(text)} 字符)\n{text}"
            elif act == "random_paper":
                out = self.tools.random_paper(str(cmd.get("topic", "")))
            elif act == "list_skills":
                items = self.tools.bridge.list_skills()
                out = "\n".join(f"- {n}: {d}" for n, d in items) \
                    or "(无技能)"
            elif act == "read_skill":
                sk = self.tools.bridge.get_skill(str(cmd.get("name", "")))
                out = f"({sk.cite()})\n{sk.body[:6000]}"
            elif act == "save_digest":
                out = self.tools.save_digest(
                    str(cmd.get("title", "未命名精读")),
                    str(cmd.get("problem", "")), str(cmd.get("method", "")),
                    str(cmd.get("evidence", "")), str(cmd.get("conclusion", "")),
                    str(cmd.get("factor_ideas", "")),
                    list(cmd.get("citations") or []))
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
                    out = self.tools.mine_factor(
                        str(cmd.get("expression", "")),
                        name=requested_name,
                        hypothesis=str(cmd.get("hypothesis", "")),
                        family=str(cmd.get("family", "price_volume")),
                        mode=requested_mode,
                        data_source=str(cmd.get("data_source", "static")),
                        universe=str(cmd.get("universe", "zz1000")),
                        timeout_s=int(cmd.get("timeout_s") or 600))
                    status_m = re.search(r"\[挖掘结果\]\s*status=([a-z_]+)", out)
                    status = status_m.group(1) if status_m else "completed"
                    self._turn_terminal_reply = (
                        f"本轮真实预筛已完成（{self._turn_mine_calls}/"
                        f"{MAX_MINE_CALLS_PER_TURN}，状态：{status}）。\n\n"
                        "为避免 AI 在同一轮自动试错或扩大搜索自由度，本轮不会继续测试其他候选，"
                        "也不会自动进入严格确认。请先查看上述结果；若要继续，请在下一条消息"
                        "明确给出 `名称：<因子名>` 并确认要测试的候选。")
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
            elif act == "reply":
                return "__REPLY__" + str(cmd.get("text", ""))
            else:
                out = f"(未知 action: {act})"
        except Exception as e:  # noqa: BLE001 — 工具失败回喂模型, 不炸会话
            out = (f"(工具执行失败 {type(e).__name__}: {e}; "
                   f"请如实告知用户或改用其他动作)")
        ok = not (out.startswith("(工具执行失败") or out.startswith("[挖掘未执行]"))
        self._emit({"type": "tool", "action": act,
                    "ok": ok,
                    "dur_ms": int((time.perf_counter() - t0) * 1000),
                    "preview": out[:240],
                    "mine_budget_used": self._turn_mine_calls if act == "mine_factor" else None,
                    "mine_budget_limit": MAX_MINE_CALLS_PER_TURN if act == "mine_factor" else None})
        # 爬取类工具成功后: 把来源账本快照作为事件回显(确定性, 不依赖模型自觉)
        if ok and act in ("search_papers", "random_paper", "fetch_url") \
                and self.tools.sources:
            self._emit({"type": "sources",
                        "items": [{"n": s["n"], "title": s["title"] or s["id"],
                                   "url": s["url"],
                                   "excerpt": s.get("excerpt", ""),
                                   "evidence_level": s.get("evidence_level", "来源链接（待核验）")}
                                  for s in self.tools.sources]})
        return out

    # ------------------------------------------------------------------
    def send(self, user_text: str) -> str:
        """处理一次用户输入, 返回面向用户的回复文本。"""
        # 仅认可当前这条用户输入中的显式命名；不沿用旧名称，防止陈旧授权在后续轮次
        # 被模型拿来触发真实预筛。
        self._turn_mine_calls = 0
        self._turn_approved_name = _user_approved_factor_name(user_text)
        self._turn_confirm_authorized = _user_approved_confirmation(user_text)
        self._turn_terminal_reply = ""
        convo = [
            {"role": "system", "content": CHAT_SYSTEM},
            {"role": "system", "content":
                f"[Hermes 技能清单]\n{self.tools.bridge.skills_prompt()}"},
            *self.history,
            {"role": "user", "content": user_text},
        ]
        reply_text = ""
        json_retried = False
        for _ in range(self.max_turns):
            # 中断检查(2026-10-06): 用户点「停止」后不再发起下一次模型调用,
            # 直接以中断说明收口 —— 上方 history/messages 中断前内容原样保留。
            if self.cancel_check is not None and self.cancel_check():
                reply_text = "(已中断——本轮回复被手动停止，中断前的对话内容已保留)"
                break
            try:
                raw = self.client.chat(CHAT_SYSTEM, self._render(convo))
            except Exception:            # noqa: BLE001
                if self.cancel_check is not None and self.cancel_check():
                    reply_text = "(已中断——本轮回复被手动停止，中断前的对话内容已保留)"
                    break
                raise
            try:
                cmd = _extract_json(raw)
            except ValueError:
                # 协议自愈(2026-09-10 部署审计): 模型偶尔在动作轮吐出畸形 JSON
                # (如 "max":5" 多一个引号)。此前直接把原始 JSON 当"人话"回给用户 ——
                # 评委端表现为 agent 突然说机器话。先纠偏重试一次, 仍失败才回退。
                if not json_retried and raw.strip().startswith("{"):
                    json_retried = True
                    convo.append({"role": "assistant", "content": raw})
                    convo.append({"role": "user", "content":
                        "[SYSTEM] 上一条 JSON 格式错误无法解析。请重新输出**一个合法**的"
                        " JSON 动作对象(注意引号配对), 或改用 {\"action\":\"reply\",\"text\":...} "
                        "用人话汇报。"})
                    continue
                reply_text = raw.strip()[:2000]   # 模型直接说了人话
                break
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
                          "content": f"[工具结果]\n{out}\n\n请继续(每轮一个 JSON)。"})
        else:
            reply_text = "(工具往返达上限, 本轮结束)"
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": reply_text[:500]})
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
