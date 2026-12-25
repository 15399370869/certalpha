"""Read-only research inventory. Never feed the unbounded history view to models."""
from collections import Counter
import re
from threading import BoundedSemaphore

from .failure_diagnosis import diagnosis
from .free_catalog import STORE, load, DOIS
from .pool_state_card import formula_keys, mechanism

_external = BoundedSemaphore(2)
FIELD_HINTS = {
    "OSAP:Size": "total_mv · 核对月末总市值单位，正值取对数",
    "OSAP:Mom12m": "close · 用含分红复权月末价格核对 t−12 至 t−1 的收益",
    "OSAP:Mom6m": "close · 用含分红复权月末价格核对 t−6 至 t−1 的收益",
    "OSAP:STreversal": "close · 用含分红复权月末价格核对上月收益与反转方向",
}
_STATES = {"success","passed","rejected","interrupted","failed","duplicate","not_evaluated"}


def experiments(history):
    unique = {}
    for row in history:
        if not isinstance(row,dict) or row.get("kind")!="prescreen" or row.get("demo") or row.get("evaluation_only"):
            continue
        rid = row.get("runId")
        if not isinstance(rid,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,120}",rid) or row.get("status") not in _STATES:
            continue
        if not isinstance(row.get("factor"),dict):
            continue
        if rid not in unique or row.get("hyp_id"):
            unique[rid]=row
    return list(unique.values())


def near(factor, history):
    """Cross-scope warnings only. The existing exact settings gate remains authoritative."""
    exact,shape=formula_keys(factor.get("expression",""))
    mech=mechanism(factor)[0]
    found=[]
    for row in experiments(history):
        f=row["factor"]
        try:
            other,family=formula_keys(f.get("expression",""))
            reason=("同公式" if exact and exact==other else "同结构不同窗口" if shape and shape==family
                    else "同机制" if mech and mech==mechanism(f)[0] else "")
        except (ValueError,AttributeError,TypeError,RecursionError):
            continue
        if reason:
            found.append(dict(id=row["runId"],match=reason,state=row["status"],name=f.get("name") or row["runId"]))
    found.reverse()
    found.sort(key=lambda i:("同公式","同结构不同窗口","同机制").index(i["match"]))
    return dict(counts=Counter(r["match"] for r in found),examples=found[:5])


def failures(history):
    for row in reversed(experiments(history)):
        if row["status"] in ("passed","success"):
            continue
        f=row["factor"]
        scope=row.get("dateRange") or {}
        status=row["status"]
        label=("预筛拒绝" if status=="rejected" and row.get("evaluated") is not False else
               "运行异常" if status in ("failed","interrupted") else "未评价或重复")
        rid=row["runId"]
        period=[scope.get(k) or f.get(k+"_date") or "待补全" for k in ("start","end")]
        yield dict(source="历史",diagnosis=diagnosis(row),id=rid,name=f.get("name") or rid,group=label,
                   detail=" · ".join(str(v or "待补全") for v in [f.get("universe")," 至 ".join(period),
                          f.get("data_source"),row.get("protocol_name"),row.get("protocol_hash")]),
                   definition=f.get("expression") or "",reason=str(row.get("reason") or "")[:280] if label=="预筛拒绝" else status,
                   url="?page=task&runId="+rid)


def index(history):
    catalog=load(STORE/"catalog.json",{"rows":[]})
    pairs=load(STORE/"markets.json",{}).get("pairs",{})
    papers={}
    for path in sorted((STORE/"topics").glob("*.json")):
        for r in load(path,{})["rows"]:
            key=r.get("doi") or r["url"]
            if key not in papers or r.get("original"):
                papers[key]=r
    for path in sorted((STORE/"papers").glob("*.json")):
        r=load(path,{})
        papers[r["doi"]]=r
    events={}
    for path in sorted((STORE/"disclosures").glob("*.json")):
        batch=load(path,{})
        for r in batch["rows"]:
            events[r["id"]]=dict(r,collected=batch["collected"])
    rows=catalog["rows"]
    for r in rows:
        if r["id"] in FIELD_HINTS:
            r["mapping"]=FIELD_HINTS[r["id"]]
        if r["id"] in pairs:
            r["pair"]=pairs[r["id"]]
    for k,r in papers.items():
        group="、".join(x["source"] for x in r.get("origins",[])) or "跨库核对"
        original=r.pop("original",None)
        if original:
            r["document"]=dict(pages=len(original["pages"]),sha256=original["sha256"],url=original["url"])
        rows.append(dict(r,source="论文",id=k,group=group,detail=r.get("date","")))
    for r in events.values():
        rows.append(dict(r,source="披露",group="投资者关系" if r["kind"]=="relation" else "公司公告",
                         detail=r["code"]+" · "+r["date"]+" · 采集 "+r["collected"][:10]))
    rows.extend(failures(history))
    return dict(rows=rows,counts=Counter(i["source"] for i in rows),collected=catalog.get("collected"),
                links=DOIS)


def online(body):
    from .free_sources import search,verify_paper,disclosures
    if not _external.acquire(blocking=False):
        raise ValueError("正在检索，请稍后再试")
    try:
        action=body.get("action")
        if action=="search":
            return search(body["query"])
        if action=="doi":
            return verify_paper(body["doi"])
        if action=="events":
            return disclosures(body["kind"],body["start"],body["end"],body.get("stock",""),int(body.get("page",1)))
        raise ValueError("unknown action")
    finally:
        _external.release()
