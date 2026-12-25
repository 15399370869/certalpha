"""Snapshot only. Recompute development ranks, never reuse trial scores or audit-period returns."""
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import re
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pandas as pd

from .factor_repair import execute, CONDITIONS
from .free_catalog import ROOT, STORE, save
from .free_hub import experiments
from .research_preparation import timestamp
from .search_evidence_journal import digest
from .signal_neighbors import output, panel_data, POLICY, THRESHOLD

CACHE=STORE/"signal_archive"
VERSION="research-ranks-v1"


def hash_file(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def code_key(spec):
    if (not isinstance(spec,dict) or spec.get("condition") not in ("none",*CONDITIONS)
            or spec.get("curve") not in ("linear","tails","clip")
            or spec.get("modifier")!=CONDITIONS.get(spec["condition"])):
        raise ValueError("unsupported signal transformation")
    text=spec["expression"]
    if not isinstance(text,str) or not 0<len(text)<=480:
        raise ValueError("invalid expression")
    tree=ast.parse(text,mode="eval")
    nodes=list(ast.walk(tree))
    if len(nodes)>130 or any(isinstance(n,(ast.Pow,ast.Mod)) or (
            isinstance(n,ast.Constant) and (type(n.value) not in (int,float) or not -250<=n.value<=250))
            for n in nodes):
        raise ValueError("expression outside preview range")
    return digest([ast.dump(tree),spec["condition"],spec["curve"]])


def journal_cards(folder,now):
    """Verify the local chain and tail before accepting any pre-freeze proposal."""
    summary=json.loads((folder/"summary.json").read_bytes())
    protocol=summary["protocol"]
    if (protocol.get("schema")!="certalpha.autoresearch/v2" or protocol.get("pool_admitted") is not False
            or protocol.get("independent_validation") is not False):
        raise ValueError("unrecognized scope")
    previous="0"*64
    cards=[]
    frozen=False
    with (folder/"events.jsonl").open("rb") as stream:
        for i,line in enumerate(stream):
            e=json.loads(line)
            checksum=e.pop("sha256")
            at=timestamp(e["at_utc"])
            if (not at or at>now or e["sequence"]!=i or e["previous"]!=previous or digest(e)!=checksum
                    or (i==0 and (e["kind"]!="RUN" or e["payload"]!=protocol))):
                raise ValueError("invalid journal")
            previous=checksum
            if e["kind"]=="FREEZE":
                frozen=True
            if not frozen and e["kind"]=="PROPOSAL":
                p=e["payload"]
                if "code" in p and not p.get("invalid"):
                    cards.append((p["candidate_id"],p["code"]))
    if not frozen or not cards or previous!=summary["tail"] or e["kind"]!="END":
        raise ValueError("unsealed development journal")
    if e["payload"].get("summary_digest")!=digest({k:v for k,v in summary.items() if k!="tail"}):
        raise ValueError("journal summary mismatch")
    return cards,previous


def candidates(history,runs,now):
    book={}
    skipped=Counter()
    origins=Counter()
    tails={}
    def add(spec,source,item):
        origins[source]+=1
        try:
            key=code_key(spec)
        except (SyntaxError,ValueError,TypeError,KeyError,RecursionError):
            skipped["invalid"]+=1
            return
        if key not in book:
            book[key]=dict(code=spec,source=source,**item)
    for row in experiments(history):
        fact=row["factor"]
        dt=timestamp(row.get("finishedAt"),workstation=True)
        if not dt or dt>now or row.get("track") not in (None,"","exploratory"):
            skipped["scope"]+=1
            continue
        if fact.get("data_source") not in ("csmar",None,""):
            skipped["other_market"]+=1
            continue
        add(dict(expression=fact.get("expression"),condition="none",curve="linear",modifier=None),
            "prescreen" if fact.get("data_source") else "legacy",dict(id=row["runId"]))
    for folder in sorted(runs.glob("autoresearch_v2_*")):
        if not re.fullmatch(r"autoresearch_v2_[a-zA-Z0-9_-]{1,80}",folder.name) or not folder.is_dir():
            continue
        # Separate stock partitions and event channels cannot be reconstructed by
        # the legacy expression-only preview. Do not read their validation files.
        if folder.name.startswith("autoresearch_v2_cohort_"):
            skipped["cohort"]+=1
            continue
        if not all((folder/name).resolve().parent==folder.resolve() and folder.resolve().parent==runs.resolve()
                   for name in ("events.jsonl","summary.json")):
            skipped["journal"]+=1
            continue
        try:
            cards,tail=journal_cards(folder,now)
        except (ValueError,TypeError,KeyError,AttributeError,OSError,RecursionError):
            skipped["journal"]+=1
            continue
        tails[folder.name]=tail
        for cid,code in cards:
            add(code,"study",dict(id=folder.name+"/"+cid,study=folder.name))
    return book,dict(skipped=dict(skipped),inputs=dict(origins),journals=len(tails),chain_hash=digest(tails),tails=tails)


def encode_ranks(x):
    if len(x.columns)>32767:
        raise ValueError("too many instruments")
    # Twice the within-day average rank is lossless even for ties. Zero is a missing marker.
    return (x.rank(axis=1,method="average")*2).fillna(0).to_numpy(dtype="<u2")


def build(history,runs=ROOT/"certalpha_runs",cache=CACHE):
    """Reconcile all sources, retaining unchanged, verified rank blocks."""
    from .task_control import file_lock
    with file_lock(cache/"writer",timeout=60) as acquired:
        if not acquired:
            raise TimeoutError("signal archive busy")
        now=datetime.now(timezone.utc)
        book,stats=candidates(history,runs,now)
        return publish(book,stats,now,cache)


def parts(index):
    return index.get("parts",[[index["sha256"],len(index["rows"])]])


def checked_blocks(index,cache):
    # Previous segments are immutable. Old sessions can finish on the exact same bytes.
    blocks=[]
    for checksum,count in parts(index):
        if (not isinstance(checksum,str) or not re.fullmatch("[a-f0-9]{64}",checksum)
                or type(count) is not int or count<=0 or len(blocks)+count>len(index["rows"])):
            raise ValueError("invalid rank segment")
        path=cache/(checksum+".bin")
        shape=(count,*index["shape"])
        if path.stat().st_size!=2*int(np.prod(shape)) or hash_file(path)!=checksum:
            raise ValueError("history rank cache mismatch")
        blocks.extend(np.asarray(np.memmap(path,mode="r",dtype="<u2",shape=shape)))
    if not blocks or len(blocks)!=len(index["rows"]) or parts(index)[0][0]!=index["sha256"]:
        raise ValueError("incomplete rank segments")
    return blocks


def publish(book,stats,now,cache,*,previous=None):
    panel,eligible,fp=panel_data()
    grid=eligible.loc["2019":"2020"]
    shape=grid.shape
    axis=digest([list(map(str,grid.index)),list(grid.columns)])
    cache.mkdir(parents=True,exist_ok=True)
    incremental=previous is not None
    reuse={}
    try:
        old=previous if incremental else read_index(cache)[0]
        if old["fingerprint"]!=fp or old["grid"]!=axis or old["shape"]!=list(shape):
            raise ValueError("development grid changed")
        saved=checked_blocks(old,cache)
        reuse={r["key"]:i for i,r in enumerate(old["rows"])}
    except (OSError,ValueError,KeyError,TypeError):
        if incremental:
            raise
    tmp=cache/(uuid4().hex+".tmp")
    rows=[]
    reused=0
    failures=Counter(stats.get("excluded",{}))
    try:
        with tmp.open("xb") as f:
            for key,meta in book.items():
                spec=meta["code"]
                if key in reuse:
                    if incremental:
                        if reuse[key]!=len(rows):
                            raise ValueError("archive order changed")
                    else:
                        f.write(saved[reuse[key]].tobytes())
                    rows.append(dict(meta,key=key))
                    reused+=1
                    continue
                try:
                    if meta["source"]=="study":
                        obj=SimpleNamespace(code=lambda s=spec:s,curve=spec["curve"],condition=spec["condition"])
                        sig=execute(obj,panel,eligible,{}).loc["2019":"2020"]
                    else:
                        sig=output(spec["expression"],panel,eligible)
                    if not sig.index.equals(grid.index) or not sig.columns.equals(grid.columns):
                        raise ValueError("grid")
                    valid=(sig.count(axis=1)>=POLICY["min_common_stocks"])&sig.max(axis=1).gt(sig.min(axis=1))
                    if int(valid.sum())<POLICY["min_common_days"]:
                        failures["insufficient"]+=1
                        continue
                    block=encode_ranks(sig)
                except (SyntaxError,ValueError,TypeError,RecursionError,ArithmeticError,KeyError,AttributeError,IndexError):
                    failures["incompatible"]+=1
                    continue
                f.write(block.tobytes())
                rows.append(dict(meta,key=key))
        if not rows:
            raise ValueError("no usable history")
        if stats["inputs"].get("study") and not any(r["source"]=="study" for r in rows):
            raise ValueError("no study signals could be reconstructed")
        segments=list(parts(previous)) if incremental else []
        added=len(rows)-reused if incremental else len(rows)
        if added:
            checksum=hash_file(tmp)
            target=cache/(checksum+".bin")
            if not target.exists() or hash_file(target)!=checksum:
                tmp.replace(target)
            segments.append([checksum,added])
        index=dict(schema=VERSION,as_of=now.isoformat(),fingerprint=fp,shape=list(shape),
                   sha256=segments[0][0],parts=segments,
                   grid=axis,tails=stats.pop("tails",{}),stats=dict(
                       stats,distinct=len(book)+sum(stats.get("excluded",{}).values()),stored=len(rows),
                       reused=reused,computed=len(rows)-reused,excluded=dict(failures),
                       stored_by_source=dict(Counter(r["source"] for r in rows))),rows=rows)
        snapshot=dict(index,index_sha=digest(index))
        save(cache/"snapshots"/(snapshot["index_sha"]+".json"),snapshot)
        save(cache/"index.json",snapshot)
        return index["stats"]
    finally:
        tmp.unlink(missing_ok=True)


def extend(folder,cache=CACHE):
    """Commit a sealed study once. Neither labels nor audit outcomes are added."""
    from .task_control import file_lock
    if not re.fullmatch(r"autoresearch_v2_[a-zA-Z0-9_-]{1,80}",folder.name):
        raise ValueError("unexpected study path")
    with file_lock(cache/"writer",timeout=60) as acquired:
        if not acquired:
            raise TimeoutError("signal archive busy")
        now=datetime.now(timezone.utc)
        cards,tail=journal_cards(folder,now)
        index,key=read_index(cache)
        tails=dict(index.get("tails",{}))
        if len(tails)!=index["stats"]["journals"] or digest(tails)!=index["stats"]["chain_hash"]:
            raise ValueError("archive needs a full reconciliation")
        if folder.name in tails:
            if tails[folder.name]!=tail:
                raise ValueError("source replaced, reconcile before appending")
            checked_blocks(index,cache)
            return dict(status="unchanged",added=0,stored=len(index["rows"]),index=key)
        tails[folder.name]=tail
        stats=index["stats"].copy()
        origins=Counter(stats["inputs"])
        skipped=Counter(stats["skipped"])
        book={r["key"]:r for r in index["rows"]}
        for cid,code in cards:
            origins["study"]+=1
            try:
                code_id=code_key(code)
            except (SyntaxError,ValueError,TypeError,KeyError,RecursionError):
                skipped["invalid"]+=1
                continue
            book.setdefault(code_id,dict(code=code,source="study",study=folder.name,id=folder.name+"/"+cid))
        stats.update(tails=tails,chain_hash=digest(tails),journals=len(tails),inputs=dict(origins),
                     skipped=dict(skipped))
        result=publish(book,stats,now,cache,previous=index)
        return dict(status="updated",added=result["computed"],stored=result["stored"],
                    reused=result["reused"],index=read_index(cache)[1])


def read_index(cache=CACHE):
    item=json.loads((cache/"index.json").read_bytes())
    key=item.pop("index_sha")
    if (item.get("schema")!=VERSION or digest(item)!=key or not re.fullmatch("[a-f0-9]{64}",item["sha256"])
            or not timestamp(item["as_of"]) or timestamp(item["as_of"])>datetime.now(timezone.utc)):
        raise ValueError("history snapshot mismatch")
    return item,key


_results={}


def comparison(target,index,fp,cache=CACHE):
    if (fp!=index["fingerprint"] or list(target.shape)!=index["shape"]
            or index["grid"]!=digest([list(map(str,target.index)),list(target.columns)])):
        raise ValueError("history panel mismatch")
    saved=checked_blocks(index,cache)
    q=encode_ranks(target)
    key=digest([digest(index),digest(POLICY),THRESHOLD,hashlib.sha256(q.tobytes()).hexdigest()])
    if key in _results:
        return _results[key]
    matches=[]
    enough=((q>0).sum(axis=1)>=POLICY["min_common_stocks"]).sum()>=POLICY["min_common_days"]
    for meta,ref in zip(index["rows"],saved) if enough else ():
        values=correlations(q,np.asarray(ref))
        if len(values)<POLICY["min_common_days"]:
            continue
        avg=float(values.mean())
        absolute=float(np.abs(values).mean())
        matches.append(dict(id=meta["id"],study=meta.get("study"),source=meta["source"],
            expression=meta["code"]["expression"],condition=meta["code"]["condition"],curve=meta["code"]["curve"],
            days=len(values),mean=avg,absolute=absolute,flag="same" if avg>=THRESHOLD else
            "inverse" if avg<=-THRESHOLD else "mixed" if absolute>=THRESHOLD else "ordinary"))
    matches.sort(key=lambda x:(-x["absolute"],-abs(x["mean"]),x["id"]))
    result=dict(start=str(target.index[0])[:10],end=str(target.index[-1])[:10],policy=POLICY,
                threshold=THRESHOLD,tested=len(index["rows"]),comparable=len(matches),
                nearest=matches[:3],status="computed" if matches else "insufficient",
                flagged=dict(Counter(x["flag"] for x in matches)),as_of=index["as_of"],archive=index["stats"])
    if len(_results)>=72:
        _results.clear()
    _results[key]=result
    return result


def _daily(q,ref,min_stocks):
    """Count doubled ranks on each common cross section, including tied values."""
    days,stocks=q.shape
    width=2*stocks+1
    left=np.empty(width,dtype=np.int64)
    right=np.empty(width,dtype=np.int64)
    values=np.empty(days)
    total=0
    for day in range(days):
        left.fill(0)
        right.fill(0)
        n=0
        for j in range(stocks):
            x,y=q[day,j],ref[day,j]
            if x and y:
                left[x]+=1
                right[y]+=1
                n+=1
        if n<min_stocks:
            continue
        # Twice the average tied rank, centered by twice the sample mean.
        for counts in (left,right):
            seen=0
            for j in range(1,width):
                count=counts[j]
                counts[j]=2*seen+count-n
                seen+=count
        xx=yy=xy=0.
        for j in range(stocks):
            x,y=q[day,j],ref[day,j]
            if x and y:
                a,b=left[x],right[y]
                xx+=a*a
                yy+=b*b
                xy+=a*b
        if xx and yy:
            values[total]=max(-1.,min(1.,xy/np.sqrt(xx*yy)))
            total+=1
    return values[:total]


@lru_cache(maxsize=1)
def _fast():
    try:
        from numba import njit
    except ImportError:
        return None
    return njit(nogil=True)(_daily)


def correlations(q,ref):
    # The two inputs come from the checked local archive and the current panel.
    # Validate the bounds before using doubled ranks as array indexes.
    if q.dtype!=np.uint16 or ref.dtype!=np.uint16 or q.shape!=ref.shape or max(q.max(),ref.max())>2*q.shape[1]:
        raise ValueError("invalid rank array")
    kernel=_fast()
    if kernel is not None:
        return kernel(q,ref,POLICY["min_common_stocks"])
    common=(q>0)&(ref>0)
    n=common.sum(axis=1)
    def centered(r):
        a=pd.DataFrame(np.where(common,r,np.nan)).rank(axis=1).to_numpy()*2
        return np.where(common,a-(n+1)[:,None],0.)
    x,y=centered(q),centered(ref)
    norm=np.sqrt(np.einsum("ij,ij->i",x,x)*np.einsum("ij,ij->i",y,y))
    valid=(n>=POLICY["min_common_stocks"])&(norm>0)
    return (np.einsum("ij,ij->i",x,y)[valid]/norm[valid]).clip(-1,1)
