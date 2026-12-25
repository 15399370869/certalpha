"""Narrow bilingual bibliographic and sample-size lookups on PIT-eligible originals."""
from collections import defaultdict
from dataclasses import dataclass
import re

from .rag_fusion import _TERMS

# Vocabulary maps concepts, never titles, dates, answers or document identifiers.
TERMS = dict(_TERMS) | {
    "因子动量": "factor momentum", "股票动量": "stock momentum", "股票收益": "stock returns",
    "日内规律": "intraday patterns", "日内模式": "intraday patterns", "债券流动性": "bond liquidity",
    "资产定价": "asset pricing", "神经网络": "neural network", "市值因子": "size factor",
    "股票市场": "stock market", "波动率指数": "volatility index",
}
UNITS = {"因子":"factors", "股票":"stocks", "公司":"firms"}


@dataclass(frozen=True)
class TopicRequest:
    terms: tuple
    unit: str = ""


def parse_topic_request(query):
    """Consume the whole question; never discard a market, negation or cost qualifier."""
    q = query.strip().rstrip("？?。").strip()
    q = re.sub(r"^(?:请问|请帮我|帮我)", "", q)
    bib = (re.fullmatch(r"(?:有哪些|查找|找一下|寻找)(?:相关)?(?:文献|论文)(?:研究|讨论|涉及|关于)(.+)", q)
           or re.fullmatch(r"(?:关于|研究)(.+?)的(?:论文|文献)有哪些",q))
    count = re.fullmatch(r"(.+?)(?:的研究|研究)(?:的)?(?:样本(?:中)?(?:包含|覆盖|有|使用了)?|使用了|用了)(?:多少|几)(?:个|只|家)?(因子|股票|公司)", q)
    if not (bib or count):
        return None
    parts = re.split(r"(?:以及|和|与|、)", (bib or count)[1])
    if not 1 <= len(parts) <= 4 or any(p.strip() not in TERMS for p in parts):
        return None
    return TopicRequest(tuple(dict.fromkeys(TERMS[p.strip()] for p in parts)), UNITS[count[2]] if count else "")


def topic_hits(request, clean_chunks, receipts, budget):
    """Return exact offsets only. A title qualifies identity, never a sample count."""
    titles = {}
    for c in clean_chunks:
        receipt = receipts.get(c.doc)
        if c.char_start or not receipt or receipt["document_sha256"] != c.document_sha256:
            continue
        head = c.text.partition("\n")[0]
        prefix = "# 原始文献: "
        if head.startswith(prefix) and len(head) <= budget and all(
            re.search(r"(?<![a-z0-9])"+re.escape(word)+r"(?![a-z0-9])",head[len(prefix):],re.I)
            for word in request.terms):
            titles[c.doc] = (c, head)
    observations = defaultdict(list)
    ambiguous = set()
    if request.unit:
        # Require the authors' own sample statement; comparisons and third-party
        # sample counts are not an answer to this narrowly defined request.
        count = re.compile(r"^(?:using a sample of|we (?:use|study|analy[sz]e) a sample of|"
                           r"our sample (?:consists of|contains|includes))\s+([1-9]\d*)\s+"+
                           request.unit+r"\b",re.I)
        for c in clean_chunks:
            if (c.doc not in titles or c.document_sha256 != receipts[c.doc]["document_sha256"]
                    or not re.search(r" / PDF 原文第 \d+ 页",c.heading)):
                continue
            # No reconstruction of partial sentences across chunk boundaries.
            for m in re.finditer(r"(?:^|(?<=[.!?])\s+)([^.!?]+[.!?])(?=\s|$)", c.text):
                raw=m[1]
                line=raw.strip()
                match=count.match(line)
                if not match:
                    continue
                if line.lower().startswith("using a sample of") and not re.search(r",\s*we\b",line,re.I):
                    continue
                if re.search(r"\b(?:and|or|versus|to)\s+\d+\b",line[match.end():],re.I) or re.search(
                        r"\b\d+\s+"+request.unit+r"\b",line[match.end():],re.I):
                    ambiguous.add(c.doc)
                    continue
                offset = c.char_start + m.start(1) + len(raw)-len(raw.lstrip())
                observations[c.doc].append((match[1], c, line, offset))
    out=[]
    for doc in sorted(titles):
        c, head=titles[doc]
        found=observations[doc]
        eligible = [row for row in found if len(row[2]) <= budget]
        if doc not in ambiguous and eligible and len({row[0] for row in found}) == 1:
            _,c,line,start=eligible[0]
            out.append((c,"sample_quote",line,start))
        else:
            out.append((c,"sample_title_only" if request.unit else "topic_title",head,0))
    return out
