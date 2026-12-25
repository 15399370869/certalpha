"""Separate today's research desk from the strictly dated evidence sent to historical search."""
from collections import Counter
from datetime import datetime, timezone, timedelta
import json
import re

from .free_catalog import STORE, load
from .free_hub import experiments
from .paper_formulas import paper, TAGS, PROFILE_SHA
from .search_evidence_journal import digest

TERMS = {
    "reversal":r"reversal|contrarian|mean reversion|反转",
    "trend":r"momentum|trend following|动量",
    "volume":r"turnover|volume|liquidity|换手|成交量",
    "low_vol":r"volatility|low risk|波动",
}
# Family-level taxonomy alone confuses short and long reversal, or
# cash-flow volatility and stock-return volatility. Keep related leads explicit.
LEADS = {
    "reversal":("OSAP:STreversal","JKP:ret_1_0","PKU:6.123"),
    "trend":("OSAP:Mom6m","JKP:ret_6_1","PKU:1.11"),
    "volume":("OSAP:ShareVol","JKP:turnover_126d","PKU:6.53"),
    "low_vol":("OSAP:RealizedVol","JKP:rvol_21d","PKU:6.33"),
}
TITLE_FOCUS = {
    "reversal":r"short.term reversal|short.run reversal|return reversal|短期反转",
    "trend":r"price momentum|stock momentum|momentum strateg|价格动量",
    "volume":r"trading volume|share turnover|成交量",
    "low_vol":r"stock volatility|stock return volatility|low.volatility|股价波动",
}
FAMILY = {"momentum":"trend", "lowvol":"low_vol", "price_volume":"volume","rev":"reversal"}
LOCAL = timezone(timedelta(hours=8))


def timestamp(s, *, workstation=False):
    try:
        d=datetime.fromisoformat(s)
        if d.tzinfo is None and workstation and len(s)>=19:
            d=d.replace(tzinfo=LOCAL)
        return d if d.tzinfo is not None else None
    except (ValueError,TypeError,OverflowError):
        return None


def dated_paper(family, cutoff):
    book=paper()
    at=timestamp(book.get("available_at"))
    if not at or at>cutoff:
        return []
    return [dict(number=x["number"],page=x["page"],expression=x["expression"],fields=x["fields"])
            for x in book["rows"] if x["number"] in TAGS[family] and x.get("expression")]


def historical(families, start):
    # v3 has its own release timestamp. Today's catalogue, paper search, market
    # returns, trial outcomes and untrusted prose never enter the historical prompt.
    cutoff=datetime.fromisoformat(str(start)[:10]).replace(tzinfo=LOCAL)
    cards={f:dated_paper(f,cutoff) for f in sorted(set(families))}
    data=dict(schema="research-preparation/v1",as_of=cutoff.isoformat(),profile=PROFILE_SHA,
              paper_version="1601.00991v3",families=cards)
    return dict(data,sha256=digest(data))


def desk(history, families, now=None):
    if not isinstance(families,list) or not 1<=len(families)<=len(TERMS) or any(
            not isinstance(f,str) or f not in TERMS for f in families):
        raise ValueError("未知因子家族")
    cutoff=now or datetime.now(timezone.utc)
    if cutoff.tzinfo is None:
        raise ValueError("缺少时区")
    book=paper()
    catalog=load(STORE/"catalog.json",{})
    collected=timestamp(catalog.get("collected"))
    published={}
    for path in sorted((STORE/"topics").glob("*.json")):
        batch=load(path,{})
        t=timestamp(batch.get("collected"))
        if not t or t>cutoff:
            continue
        for row in batch.get("rows",[]):
            # Titles are for the user only. Discovery dates are not PIT proof.
            url=row.get("url","")
            if re.fullmatch(r"https://(?:arxiv\.org|openalex\.org|www\.semanticscholar\.org)/\S+", url):
                published.setdefault(row.get("doi") or url,dict(name=row["name"][:180],url=url))
    available={r["id"]:r for r in catalog.get("rows",[]) if r["url"].startswith("https://")} \
        if collected and collected<=cutoff else {}
    recent=[]
    for r in experiments(history):
        t=timestamp(r.get("finishedAt"),workstation=True)
        if t and t<=cutoff:
            recent.append((t,r))
    recent.sort(key=lambda v:v[0],reverse=True)
    cards={}
    for family in families:
        match=re.compile(TERMS[family],re.I).search
        focus=re.compile(TITLE_FOCUS[family],re.I).search
        literature=[v for v in published.values() if match(v["name"]) or focus(v["name"])]
        literature.sort(key=lambda v:not bool(focus(v["name"])))
        related=[{k:available[key][k] for k in ("id","name","url")}
                 for key in LEADS[family] if key in available]
        failures=[]
        for _,r in recent:
            key=r["factor"].get("family")
            if FAMILY.get(key,key)==family and r["status"] not in ("success","passed"):
                failures.append(dict(id=r["runId"],state=r["status"]))
        cards[family]=dict(sources=related,literature=literature[:3],
                           counts=Counter(x["state"] for x in failures),recent=failures[:3],
                           formulas=dated_paper(family,cutoff))
    return dict(cards=cards,as_of=cutoff.isoformat(),url=book["url"],sha256=book["sha256"])


class ContextModel:
    """Augment a single existing request. Keep the identity checks on the actual client."""
    def __init__(self, client, packet, family):
        self.client=client
        self.context=dict(as_of=packet["as_of"],paper_version=packet["paper_version"],
                          references=packet["families"][family],digest=packet["sha256"])

    def __getattr__(self,key):
        return getattr(self.client,key)

    def chat(self,system,user):
        data=json.loads(user)
        data["prior_literature"]=self.context
        return self.client.chat(system+" Literature is background only, never performance evidence. "
                                "Use the registered choices and reply schema only.",
                                json.dumps(data,ensure_ascii=False,allow_nan=False))
