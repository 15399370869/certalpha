"""Sentence-level quantitative citation checks for PIT chat. No arithmetic inference."""
from collections import Counter
import re

_SPLIT = re.compile(r"(?<=[。！？!?])|(?<=\.)\s+|\n")
_REF = re.compile(r"\[(KB\d+)\]|(?<![A-Za-z0-9])(KB\d+)(?![A-Za-z0-9])",re.I)
_EMPIRICAL = re.compile(r"收益|成本|显著|因果|导致|夏普|样本|回撤|基点|因子数|相关系数|"
    r"净值|return|significan|caus|cost|sample|sharpe|drawdown|rank\s*ic|\bicir\b|p\s*[-值=<>≤≥]|"
    r"\d\s*(?:[%％]|percent\b|bps?\b|个因子|只股票)",re.I)
_NUMBER = re.compile(r"(?:(<=|>=|<|>|≤|≥)\s*)?(?<![A-Za-z0-9_.])([+\-−]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?)"
                     r"(?:[ \t]*(percentage points?|percent\b|basis points?|个?百分点|个?基点|bps?\b|[%％]|"
                     r"factors?\b|个因子|stocks?\b|只股票|firms?\b|家公司))?",re.I)
_TITLE = {"exact_title","topic_title","sample_title_only"}
_UNITS = {"％":"%", "percent":"%", "basis point":"bp","basis points":"bp","bps":"bp","基点":"bp","个基点":"bp",
          "percentage point":"pp","percentage points":"pp","百分点":"pp","个百分点":"pp",
          "个因子":"factor","factors":"factor","只股票":"stock","stocks":"stock","家公司":"firm","firms":"firm"}


def quantities(text):
    return Counter(({"≤":"<=", "≥":">="}.get(op,op), v.replace("−","-").replace(",","").lower(),
                    _UNITS.get(u.lower(),u.lower())) for op,v,u in _NUMBER.findall(text))


def _clean(s):
    return " ".join(s.split()).strip(" ：:。!“”").rstrip(".")


def review_empirical(reply, entries):
    """Return display text and evidence IDs for each flagged sentence; never log its raw text."""
    evidence = {e.get("evidence_id"):e for e in entries}
    issues, replacements = [], []
    for n,sentence in enumerate(filter(str.strip,_SPLIT.split(reply)),1):
        content = _clean(_REF.sub("",sentence))
        if not _EMPIRICAL.search(content):
            replacements.append(sentence)
            continue
        ids = list(dict.fromkeys((a or b).upper() for a,b in _REF.findall(sentence)))
        excerpts = [evidence[i].get("excerpt","") for i in ids if i in evidence
                    and evidence[i].get("retrieval_confidence") not in _TITLE]
        if any(content == _clean(part) for ex in excerpts for part in _SPLIT.split(ex)):
            replacements.append(sentence)
            continue
        nums = quantities(content)
        withheld = bool(nums and not any(nums <= quantities(ex) for ex in excerpts))
        issues.append(dict(sentence=n,cited=ids,reason=("quantity_not_in_citation" if withheld else "scope_unverified"),
                           withheld=withheld))
        replacements.append(f"[第 {n} 句的数值陈述已省略：本句引文未支持所列数字及单位。]" if withheld else sentence)
    return (reply if not any(i["withheld"] for i in issues) else "\n".join(replacements)), issues
