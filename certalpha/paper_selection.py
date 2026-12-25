"""Identity and relevance checks shared by chat paper providers.

A work can have multiple discovery records and versions. Keep the exact original
and its digest for reading. Only use a work-level match for discovery/novelty.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re
import unicodedata
from urllib.parse import unquote, urlsplit

from .free_sources import doi, title_key


_ARXIV = r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?"
_ARXIV_SITE = re.compile(r"ar(?:xiv|ivx|vix)", re.I)
_ARXIV_ID = re.compile(rf"(?<![a-z0-9.])({_ARXIV})(?:\.pdf)?(?![a-z0-9])", re.I)
_DOI = re.compile(r"10\.\d{4,9}/[-._;()/:a-z0-9]+", re.I)
_MORE = re.compile(r"(?:再来|再给|再找|再搜|另找|另外|换|再获取|再推荐).{0,6}篇|另一篇|再来一篇|another paper", re.I)


def arxiv_id(value: str) -> str:
    """Accept only a literal ID or an arXiv URL. Retain any version pin."""
    raw = str(value or "").strip()
    if "://" in raw:
        url = urlsplit(raw)
        if url.hostname not in ("arxiv.org", "www.arxiv.org", "export.arxiv.org"):
            return ""
        raw = re.sub(r"^/(abs|pdf|html)/", "", url.path, flags=re.I).removesuffix(".pdf")
    raw = re.sub(r"^arxiv:\s*", "", raw, flags=re.I)
    return raw.lower() if re.fullmatch(_ARXIV, raw, re.I) else ""


def work_id(aid: str) -> str:
    return re.sub(r"v\d+$", "", aid, flags=re.I)


def arxiv_row(identifier, title, excerpt="", published="", categories=""):
    aid = arxiv_id(identifier)
    if not aid:
        raise ValueError("无效的 arXiv 编号")
    return dict(id=aid, url=f"https://arxiv.org/abs/{aid}", provider="arxiv",
                pdf_url=f"https://arxiv.org/pdf/{aid}", title=" ".join(title.split()),
                excerpt=" ".join(excerpt.split())[:900], published=published[:10],
                categories=categories)


def atom_rows(root):
    rows = []
    for entry in root.findall("{*}entry"):
        aid = arxiv_id(entry.findtext("{*}id", ""))
        title = entry.findtext("{*}title", "").strip()
        if aid and title:
            row = arxiv_row(aid, title, entry.findtext("{*}summary", ""),
                            entry.findtext("{*}published", ""),
                            " ".join(c.get("term", "") for c in entry.findall("{*}category")))
            row["doi"] = entry.findtext("{*}doi", "")
            rows.append(row)
    return rows


def arxiv_of(row: dict) -> str:
    for k in ("arxiv_id", "id", "source_id", "url", "pdf_url"):
        aid = arxiv_id(row.get(k))
        if aid:
            return aid
    return ""


def doi_of(row: dict) -> str:
    for k in ("doi", "id", "source_id", "url"):
        value = re.sub(r"^(?:crossref|doi):", "", str(row.get(k) or ""), flags=re.I)
        key = doi(unquote(value))
        if key:
            return key
    return ""


def same_work(a: dict, b: dict, *, allow_title=True) -> bool:
    """Never equate conflicting provider identities just because titles match."""
    if a.get("pdf_sha256") and a["pdf_sha256"] == b.get("pdf_sha256"):
        return True
    left, right = arxiv_of(a), arxiv_of(b)
    if left and right:
        return work_id(left) == work_id(right)
    d1, d2 = doi_of(a), doi_of(b)
    if d1 and d2:
        return d1 == d2
    if a.get("id") and str(a["id"]).casefold() == str(b.get("id") or "").casefold():
        return True
    if a.get("url") and a["url"] == b.get("url"):
        return True
    if not allow_title:
        return False
    name = title_key(str(a.get("title") or ""))
    return len(name) >= 14 and name == title_key(str(b.get("title") or ""))


def resolve_source(rows: list[dict], source) -> dict | None:
    """Resolve an explicit ledger number or an unambiguous registered identifier."""
    raw = str(source or "").strip()
    if not raw:
        return None
    if raw.isdigit():
        return next((s for s in rows if str(s.get("n")) == raw), None)
    matches = [s for s in rows if raw in (s.get("id"), s.get("source_id"), s.get("url"),
                                          s.get("pdf_url"), s.get("web_url"), s.get("paper_id"))]
    if not matches:
        aid, key = arxiv_id(raw), doi_of({"id": raw})
        matches = [s for s in rows if (aid and (aid == arxiv_of(s) or
                   aid == work_id(arxiv_of(s)))) or (key and key == doi_of(s))]
    return matches[0] if len(matches) == 1 else None


def check_pdf_identity(path, row):
    """Check the actual file before publishing anything to the shared library."""
    import pymupdf
    with pymupdf.open(path) as pdf:
        if not pdf.is_pdf or not pdf.page_count:
            raise ValueError("缺少可核对的 PDF 首页")
        first = pdf[0].get_text()
        front = first + ("\n" + pdf[1].get_text() if pdf.page_count > 1 else "")
    # arXiv stamps its ID on the first page. An ordinary bibliography link is
    # not a stamp. A conflicting stamp always wins over the index's title.
    stamp = re.search(rf"(?im)^\s*arxiv:\s*({_ARXIV})\s*(?:\[|$)", first)
    aid = arxiv_of(row)
    if aid and stamp:
        actual = stamp[1].casefold()
        if aid not in (actual, work_id(actual)):
            raise ValueError("PDF 首页 arXiv 编号与所选论文不符")
    if not row.get("provider"):
        return  # Legacy, manually registered sources have no search metadata contract.
    title = row["title"]
    flat = title_key(unicodedata.normalize("NFKC", front))
    if title_key(unicodedata.normalize("NFKC", title)) in flat:
        return
    # arXiv also indexes English titles for Chinese-language manuscripts. Require
    # agreement on independent concepts (e.g. market and model) across languages.
    if (aid and re.search("[\u4e00-\u9fff]", first) and not re.search("[\u4e00-\u9fff]", title)
            and len(themes(title) & themes(front)) >= 2):
        return
    words = {w for w in re.findall(r"[a-z0-9]{3,}", title.casefold())
             if w not in {"the", "for", "and", "with", "from"}}
    if not words or sum(w in flat for w in words) * 3 < len(words) * 2:
        raise ValueError("PDF 前两页与所选论文题名不符，未摄入")


# Each term has a query translation and a metadata test. General words such as
# "factor", "returns", and "finance" cannot satisfy a specific theme.
_THEMES = {
    "fundamental analysis": r"基本面|财务报表|财报|财务指标|\bfundamentals?\b(?!\s+(?:theorem|law|physics|principles?)\b)|\bfinancial (?:statements?|ratios?)\b|\baccounting (?:data|information|ratios?|variables?)\b",
    "momentum": r"(?<!主)动量(?!化)|\bmomentum\b",
    "reversal": r"反转|均值回归|\breversals?\b|\bmean[- ]reversion\b",
    "volatility": r"波动率|波动性|波动|\bvolatilit(?:y|ies)\b|\bvariance\b",
    "low volatility": r"低波动|低波(?:因子|异象)|\blow[- ](?:volatility|variance|risk)\b",
    "idiosyncratic volatility": r"特质波动|\bidiosyncratic (?:risk|volatility|variance)\b|\bivol\b",
    "volatility swaps": r"波动率互换|\bvolatility swaps?\b",
    "liquidity": r"流动性|\b(?:il)?liquidity\b",
    "sentiment": r"情绪|\bsentiment\b",
    "price volume": r"量价|价量|(?=.*\bprices?\b)(?=.*\bvolumes?\b)",
    "turnover": r"换手率|\bturnover\b",
    "profitability": r"盈利能力|盈利因子|\bprofitability\b",
    "value": r"价值因子|价值投资|价值效应|价值策略|估值|账面市值比|\bvalue\b|\bbook[- ]to[- ]market\b|\bvaluation\b",
    "size": r"规模因子|规模效应|市值因子|小市值|\bsize\b|\bsmall[- ]cap\b",
    "quality": r"质量因子|质量投资|\bquality\b",
    "dividend": r"股息|分红|\bdividends?\b",
    "asset pricing": r"资产定价|\basset[- ]pricing\b|\bcapm\b",
    "high frequency trading": r"高频交易|\bhigh[- ]frequency trading\b|\bhft\b",
    "mergers and acquisitions": r"并购|兼并收购|\bmergers?\b|\bacquisitions?\b|\bm&a\b",
    "market microstructure": r"市场微观结构|\bmarket microstructure\b",
    "margin trading": r"融资融券|两融|\bmargin (?:trading|financing)\b",
    "hidden Markov model": r"隐马尔可夫|(?<![a-z])hmms?(?![a-z])|\bhidden markov\b",
    "intraday": r"日内|\bintraday\b",
    "daily": r"日频|日度|日线|按日|(?:每日|日)(?:收盘|收益|回报|交易数据|行情|价格|数据)|\bdaily\b(?!\s+(?:periodicity|seasonality|cycles?|patterns? of intraday)\b)|\bend[- ]of[- ]day\b",
    "transaction costs": r"交易成本|\btransaction costs?\b",
    "post earnings announcement drift": r"盈余公告后漂移|盈余公告漂移|财报漂移|\bpead\b|\bpost[- ]earnings[- ]announcement drift\b",
    "reinforcement learning": r"强化学习|\breinforcement learning\b",
    "genetic programming": r"遗传规划|遗传编程|\bgenetic programming\b",
    "alpha mining": r"因子挖掘|挖掘因子|\b(?:alpha|factor) (?:mining|discovery)\b",
    "portfolio optimization": r"组合优化|\bportfolio optimi[sz]ation\b",
    "ESG": r"(?<![a-z])esg(?![a-z])|环境[、,]?社会[和与、,]?治理",
    # "shares of agriculture in China" and "a share of ..." are not equities.
    "China A shares": (
        r"[aＡ]\s*股|沪深|中国股市|中国股票|上交所|深交所|"
        r"\bA[-‐‑–]shares?\b|\bA\s+shares\b|\bA\s+share\s+(?:market|stocks?|returns?|prices?|index)\b|"
        r"\b(?:china|chinese|shanghai|shenzhen)\b.{0,32}\b(?:stocks?|equity|equities|securities)\b|"
        r"\b(?:stocks?|equity|equities)\b.{0,32}\b(?:china|chinese|shanghai|shenzhen)\b"
    ),
    "US stocks": r"美股|美国股市|美国股票|\b(?:u\.?s\.?|united states|american) (?:stock|equity|shares?)|\b(?:nyse|nasdaq|s&p 500)\b",
    "cryptocurrency": r"虚拟币|数字货币|加密(?:货币|资产)|比特币|以太坊|\b(?:cryptocurrenc(?:y|ies)|crypto|bitcoin|ethereum)\b",
    "machine learning": r"机器学习|\bmachine learning\b",
    "deep learning": r"深度学习|\bdeep learning\b",
    "large language models": r"大语言模型|大模型|\bllms?\b|\blarge language models?\b",
    "LSTM": r"(?<![a-z])lstm(?![a-z])|长短期记忆|\blong short[- ]term memory\b",
    "GARCH": r"(?<![a-z])garch(?![a-z])|广义自回归条件异方差",
}
_THEMES = {key: re.compile(value, re.I) for key, value in _THEMES.items()}
_FINANCE = re.compile(
    r"股票|证券|债券|股市|期权|金融|市场|资产|投资|收益|因子|交易|[aA]股|"
    r"\b(?:stocks?|equity|equities|assets?|returns?|portfolios?|invest\w*|"
    r"financ\w*|trading|traders?|factors?|bonds?|options?|securities|shares?|"
    r"futures|swaps?|capm|dividends?|exchange rates?|etfs?|funds?|markets?)\b", re.I)
_IGNORED = set(("a an and as by for in is of on or the to with from about find get one another "
                "please search paper papers literature article arxiv arivx arvix factor factors "
                "finance financial research study market markets stock stocks returns "
                "asset pricing trading new latest").split())


def themes(text: str) -> set[str]:
    return {k for k, pattern in _THEMES.items() if pattern.search(text)}


def terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z][a-z0-9]{1,}", text.casefold())) - _IGNORED


_MARKETS = {"China A shares", "US stocks", "cryptocurrency"}
_FREQUENCIES = {"daily", "intraday"}
_REFINEMENTS = {"momentum", "reversal", "liquidity", "volatility", "turnover",
                "sentiment", "price volume", "profitability", "dividend"}
_NON_PAPER_TITLE = re.compile(r"^\s*(?:(?:fig(?:ure)?\.?|table|chart)\s*\d+|[图表]\s*\d+)", re.I)


def is_paper_record(title, kind=""):
    """A scholarly DOI may identify a figure, dataset or correction, not a paper."""
    return bool(title and not _NON_PAPER_TITLE.match(title) and
                kind not in {"component", "dataset", "peer-review", "reference-entry",
                             "paratext", "erratum", "grant", "journal-issue", "journal-volume"})


def may_choose_original(intent: str, spec) -> bool:
    """Only the user's request can authorize choosing among different works."""
    if not spec or spec.pinned or spec.latest:
        return False
    if re.search(r"不要下载|不用下载|无需下载|先不下载|不下载|禁止下载|仅列|只列|只要|仅需|"
                 r"只(?:查|搜|看|找|检索)|摘要即可|先让我选|我来选|来源\s*#?\s*\d+|"
                 r"第[一二三四五六七八九十\d]+篇|[两二三四五六七八九十2-9]篇|对比|比较|"
                 r"do not download|without downloading|titles? only", intent, re.I):
        return False
    return bool(re.search(r"随便|随意|任选|任意|随机|选取一篇|挑一篇|\b(?:any|random) (?:one )?paper\b",
                          intent, re.I)
                and re.search(r"获取|下载|精读|分析|阅读|研读|原文|提出|构造|给出因子|"
                              r"\b(?:download|read|analy[sz]e)\b", intent, re.I))


def _another_request(previous, text):
    """Carry search conditions forward without carrying an old ID or quoted title."""
    current = request_for(text, "")
    if current.pinned:
        return text
    inherited = []
    if previous.arxiv_only and not re.search(r"OpenAlex|Crossref|不限来源", text, re.I):
        inherited.append("arXiv")
    # A new subject replaces the old subject. A change of market, date or
    # exclusions alone refines the previous subject instead.
    if not (current.required - _MARKETS - _FREQUENCIES or current.literal or current.keywords):
        keep = previous.required - current.excluded
        if current.required & _MARKETS:
            keep = keep - _MARKETS
        if current.required & _FREQUENCIES:
            keep = keep - _FREQUENCIES
        inherited.extend(sorted(keep))
        if previous.literal:
            inherited.append("关于" + previous.literal + "的论文")
        elif previous.keywords:
            inherited.extend(sorted(previous.keywords))
        inherited.extend("排除" + k for k in sorted(previous.excluded - current.required))
        if not (current.start or current.end):
            if previous.start and previous.end:
                inherited.append(f"{previous.start}至{previous.end}年")
            elif previous.start:
                inherited.append(f"{previous.start}年以来")
            elif previous.end:
                inherited.append(f"{previous.end}年以前")
            if previous.latest:
                inherited.append("最新")
    return "，".join([*inherited, text])


def paper_intent(text, history):
    """Replay only user search requests since the last independent paper topic."""
    if not _MORE.search(text):
        return text
    requests = []
    for m in reversed(history):
        if m.get("role") != "user":
            continue
        previous = str(m.get("content") or m.get("text") or "")
        if _MORE.search(previous):
            requests.append(previous)
            continue
        if not re.search(r"论文|文献|[一两二三四五几\d]篇|《|ar(?:xiv|ivx|vix)|doi[:.]|\b(?:papers?|article)\b",
                         previous, re.I):
            continue
        if re.search(r"继续读|接着读|解释这篇|这篇论文里|这篇论文中|基于刚才|不要重新", previous):
            continue
        requests.append(previous)
        break
    if not requests:
        return text
    context = requests.pop()
    for more in [*reversed(requests), text]:
        context = _another_request(request_for(context, ""), more)
    return context


@dataclass(frozen=True)
class PaperRequest:
    query: str
    required: frozenset[str]
    excluded: frozenset[str]
    keywords: frozenset[str]
    arxiv_only: bool = False
    aid: str = ""
    doi: str = ""
    title: str = ""
    start: int = 0
    end: int = 0
    latest: bool = False
    another: bool = False
    literal: str = ""
    refinements: frozenset[str] = frozenset()

    @property
    def pinned(self):
        return bool(self.aid or self.doi or self.title)

    def arxiv_query(self) -> str:
        """The skill and direct API both prepend all: to this expression."""
        if self.title:
            return '"' + self.title.replace('"', ' ') + '"'
        if not self.required:
            return self.query
        # A raw list of words is too broad. Combine distinct concepts with AND.
        groups = {
            "China A shares": '("A-shares" OR all:"A-share" OR all:"Shanghai Stock Exchange" OR all:"Shenzhen Stock Exchange" OR all:"Chinese stock market")',
            "fundamental analysis": '("fundamental analysis" OR all:"financial statements" OR all:"accounting fundamentals" OR all:"stock fundamentals" OR all:"fundamental factors")',
            "price volume": '(price AND all:volume)',
            "US stocks": '("US stocks" OR all:"S&P 500" OR all:NYSE OR all:NASDAQ)',
        }
        required = set(self.required | self.refinements)
        if required & {"low volatility", "idiosyncratic volatility", "volatility swaps"}:
            required.discard("volatility")
        clauses = ['"' + k + '"' for k in sorted(required) if k not in groups]
        result = clauses.pop(0) if clauses else "stock"
        result += "".join(" AND all:" + c for c in clauses)
        result += "".join(" AND (all:" + groups[k][1:] for k in sorted(required & groups.keys()))
        if self.start or self.end:
            result += f" AND submittedDate:[{self.start or 1991}01010000 TO {self.end or date.today().year}12312359]"
        if required & {"volatility", "momentum", "reversal", "value", "size", "quality", "liquidity", "sentiment"}:
            result += ' AND (all:stock OR all:financial OR all:portfolio OR all:"asset pricing" OR all:options)'
        return result

    def accepts(self, row: dict) -> bool:
        if not is_paper_record(row.get("title"), row.get("type", "")):
            return False
        aid = arxiv_of(row)
        if self.arxiv_only and not aid:
            return False
        if self.aid and self.aid not in (aid, work_id(aid)):
            return False
        if self.doi and self.doi != doi_of(row):
            return False
        if self.title and title_key(self.title) != title_key(row["title"]):
            return False
        if self.start or self.end or self.latest:
            year = str(row.get("published") or "")[:4]
            if not year.isdigit() or not self.start <= int(year) <= (self.end or 9999):
                return False
        text = unicodedata.normalize("NFKC", " ".join(
            (row["title"] + " " + (row.get("excerpt") or "")).split()))
        hits = themes(text)
        if self.literal and title_key(self.literal) not in title_key(text):
            return False
        if self.excluded & hits or not self.required.issubset(hits):
            return False
        if self.pinned:
            return True
        if self.required & {"fundamental analysis", "momentum", "reversal", "volatility",
                            "liquidity", "value", "size", "quality", "sentiment"}:
            if not _FINANCE.search(text) and "q-fin." not in str(row.get("categories") or ""):
                return False
        return not self.keywords or len(self.keywords & terms(text)) * 2 >= len(self.keywords)


def request_for(intent: str, query: str) -> PaperRequest:
    """Bind to the user's constraints even if the proposed tool query drifts."""
    user = unicodedata.normalize("NFKC", intent or "").strip()
    query = unicodedata.normalize("NFKC", query or "").strip()
    # A subsequent factor-design instruction is not a restriction on a paper's title.
    focus = re.split(r"然后|接着|并(?:给出|提出|生成|设计)|[，,。；;]\s*(?:给出|提出|生成|设计|构造)", user)[0]
    evidence = focus or query
    excluded = set()
    def remove_negative(m):
        excluded.update(themes(m[1]))
        return " "
    positive = re.sub(r"(?:排除|不要|不含|不考虑|不包括|不涉及|非(?=加密|虚拟|数字货币|美股|A股)|excluding|without)\s*([^，。；,;]+)",
                      remove_negative, evidence, flags=re.I)
    aid_match = _ARXIV_ID.search(positive)
    doi_match = _DOI.search(positive)
    title = re.search(r"《([^》]+)》|(?:题名|标题|题为|titled)\s*(?:为|是|叫|:)?\s*[“「\x22]([^”」\x22]+)[”」\x22]", positive, re.I)
    aid = aid_match[1].lower() if aid_match and not doi_match else ""
    key = doi_match[0].lower().rstrip(".,;") if doi_match else ""
    named = (title[1] or title[2]) if title else ""
    required = themes(positive)
    literal = ""
    topic = re.search(r"(?:关于|有关|主题为)\s*([^，,。；;]{2,40}?)(?:相关)?(?:的)?(?:研究)?(?:论文|文献|文章|(?=[，,。；;])|$)", positive)
    if topic and not themes(topic[1]) and not (aid or named or key):
        # A free-form Chinese subject must not silently become e.g. 'asset pricing'.
        subject = topic[1].strip()
        if (re.search("[\u4e00-\u9fff]", subject) or terms(subject)) and subject not in {"股票", "金融", "因子", "市场", "量化", "投资"}:
            literal = subject
    if not required and not (aid or named or key or literal):
        # Preserve translations for unfamiliar topics but never let the tool lift exclusions.
        required = themes(query) - excluded
    keywords = set()
    if not required and not (aid or named or key or literal):
        keywords = terms(positive) or terms(query)
    if not (aid or named or key):
        if re.search(r"^价值(?:\s*因子)?$", positive):
            required.add("value")
        if re.search(r"^规模(?:\s*因子)?$", positive):
            required.add("size")
        if re.search(r"^质量(?:\s*因子)?$", positive):
            required.add("quality")
    year = re.search(r"(?<![0-9.])((?:19|20)\d{2})(?:\s*年?\s*(?:至|到|[-—~])\s*((?:19|20)\d{2}))?\s*(年|以来|以后|之后|之前|以前|published\b)", positive, re.I)
    start = end = 0
    if year and not (aid or key):
        start, end = int(year[1]), int(year[2] or year[1])
        if re.match(r"(?:以来|以后|之后)", positive[year.end(1):].lstrip("年 ")):
            end = 0
        elif re.match(r"(?:以前|之前)", positive[year.end(1):].lstrip("年 ")):
            start = 0
    recent = re.search(r"(?:最近|近|过去)\s*([一二三四五六七八九十]|\d{1,2})\s*年", positive)
    if recent:
        n = int(recent[1]) if recent[1].isdigit() else "〇一二三四五六七八九十".index(recent[1])
        start, end = date.today().year - n + 1, date.today().year
    proposed = query
    refinements = set()
    if named or aid or key or literal:
        proposed = named or aid or key or literal
    elif "China A shares" in required:
        # The literal translation "China A shares" retrieves economic shares
        # and charts. Use stock-market terminology in free-text indexes.
        # A narrower search may add a finance topic, never drop user filters.
        extra = themes(query) - required - excluded
        if not (extra & (_MARKETS | _FREQUENCIES)) and required <= _MARKETS | _FREQUENCIES:
            refinements = extra & _REFINEMENTS
        other = (required | refinements) - {"China A shares"}
        proposed = " ".join(["Chinese stock market", *(k for k in _THEMES if k in other)])
    elif required and (not required.issubset(themes(query)) or re.search("[\u4e00-\u9fff]", query)):
        proposed = " ".join(k for k in _THEMES if k in required)
        if required == {"fundamental analysis"}:
            proposed += " stock returns"
        elif "因子" in positive and not re.search(r"给出|提出|生成", positive):
            proposed += " factor"
    return PaperRequest(proposed, frozenset(required), frozenset(excluded), frozenset(keywords),
                        bool(_ARXIV_SITE.search(positive) or aid), aid, key, named, start, end,
                        bool(re.search(r"最新|latest|most recent", positive, re.I)),
                        bool(_MORE.search(user)), literal, frozenset(refinements))
