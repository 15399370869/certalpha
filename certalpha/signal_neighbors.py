"""Label-free, advisory comparisons. No calls to the evaluator or to the trial ledger."""
import ast
from collections import OrderedDict
from datetime import datetime, timezone
from hashlib import file_digest
import json
from threading import BoundedSemaphore
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .factor_diversity import daily_cross_section_similarity
from .factor_repair import Formula, execute
from .free_catalog import ROOT
from .free_hub import experiments
from .orchestrator import compile_expression
from .paper_formulas import paper, FIELDS
from .research_preparation import timestamp
from .search_evidence_journal import digest

LOCK=BoundedSemaphore(1)
POLICY=dict(min_common_days=20,min_common_stocks=30)
THRESHOLD=.95


def compare(signal, references):
    rows=[]
    for key,reference in references.items():
        stats=daily_cross_section_similarity(signal,reference,**POLICY)
        if stats["status"]!="computed":
            continue
        coeff=[d["rank_corr"] for d in stats["daily"] if d["rank_corr"] is not None]
        avg=float(np.clip(np.mean(coeff),-1,1))
        absolute=min(1.,stats["mean_abs_cross_section_rank_corr"])
        rows.append(dict(id=key,days=len(coeff),mean=avg,absolute=absolute,
                         flag="same" if avg>=THRESHOLD else "inverse" if avg<=-THRESHOLD
                         else "mixed" if absolute>=THRESHOLD else "ordinary"))
    rows.sort(key=lambda x:(-x["absolute"],-abs(x["mean"]),x["id"]))
    return dict(policy=POLICY,threshold=THRESHOLD,start=str(signal.index[0])[:10],
                end=str(signal.index[-1])[:10],tested=len(references),comparable=len(rows),
                status="computed" if rows else "insufficient",nearest=rows[:3])


class Trail:
    """One trail per search branch. Only the already clipped development period is used."""
    def __init__(self,period,root_id,root):
        self.period=getattr(period,"_period",period)
        self.root_id=root_id
        self.signals=OrderedDict([(root_id,self.compute(root))])

    def compute(self,formula):
        p=self.period
        return execute(formula,p.panel,p.eligible,p.data).loc[p.ix]

    def check(self,cid,formula,parent_id,parent):
        signal=self.compute(formula)
        if parent_id not in self.signals:
            self.signals[parent_id]=self.compute(parent)
        result=compare(signal,self.signals)
        self.signals[cid]=signal
        while len(self.signals)>5:
            del self.signals[next(k for k in self.signals if k!=self.root_id)]
        return result


def panel_data():
    """Same fixed bucket as the standard study. No returns, outcome data or audit period."""
    import pyarrow.parquet as pq
    directory=ROOT/"data/pku_csmar_after_close_dev_v6"
    expected={r["rel"]:r["sha256"] for r in json.loads((directory/"manifest.json").read_bytes())["files"]}
    hashes={}
    blocks={}
    codes=None
    for key in sorted(FIELDS|{"is_tradable","universe_member","amount"}):
        rel=f"panel_train/{key}.parquet"
        with (directory/rel).open("rb") as source:
            hashes[rel]=file_digest(source,"sha256").hexdigest()
            if hashes[rel]!=expected[rel]:
                raise ValueError("行情文件校验失败")
            source.seek(0)
            if codes is None:
                codes=[c for c in pq.ParquetFile(source).schema.names if c.isdigit() and int(c)%17==0]
                source.seek(0)
            df=pd.read_parquet(source,columns=codes,filters=[("dt",">=",pd.Timestamp("2018-01-01")),
                                                          ("dt","<",pd.Timestamp("2021-01-01"))])
        if (df.empty or not df.index.is_unique or not df.index.is_monotonic_increasing
                or not df.columns.is_unique or list(df.columns)!=codes or
                (blocks and not df.index.equals(next(iter(blocks.values())).index))):
            raise ValueError("交易日或证券未对齐")
        if key in FIELDS:
            df=df.where(np.isfinite(df)&(df.ge(0) if key=="volume" else df.gt(0)))
        blocks[key]=df
    eligible=blocks["is_tradable"].eq(1)&blocks["universe_member"].eq(1)
    blocks["universe_member"]=eligible.astype(int)
    return pd.concat(blocks,axis=1),eligible,digest(hashes)


def output(expr,panel,eligible):
    if not isinstance(expr,str) or len(expr)>480:
        raise ValueError("公式长度异常")
    tree=ast.parse(expr,mode="eval")
    nodes=list(ast.walk(tree))
    if len(nodes)>130 or any(isinstance(n,(ast.Pow,ast.Mod)) or (
            isinstance(n,ast.Constant) and (type(n.value) not in (int,float) or not -250<=n.value<=250))
            for n in nodes):
        raise ValueError("超出只读预览范围")
    fn=compile_expression(SimpleNamespace(expression=expr),panel)
    return fn(panel).where(eligible).replace([np.inf,-np.inf],np.nan).loc["2019":"2020"]


def history_candidates(history):
    now=datetime.now(timezone.utc)
    dated=[]
    for r in experiments(history):
        t=timestamp(r.get("finishedAt"),workstation=True)
        f=r["factor"]
        if t and t<=now and f.get("data_source")=="csmar" and isinstance(f.get("expression"),str):
            dated.append((t,r["runId"],f["expression"]))
    seen=set()
    for _,key,expr in sorted(dated,reverse=True):
        if not expr or len(expr)>480:
            continue
        try:
            k=ast.dump(ast.parse(expr,mode="eval"))
        except (SyntaxError,ValueError,RecursionError):
            continue
        if k not in seen:
            seen.add(k)
            yield key,expr


def paper_signal(entry,panel,eligible):
    if entry.get("engine")=="paper":
        from .paper_runtime import calculate
        return calculate(entry["expression"],panel,eligible).loc["2019":"2020"]
    return output(entry["expression"],panel,eligible)


def coverage(signal):
    usable=(signal.count(axis=1)>=POLICY["min_common_stocks"])&signal.max(axis=1).gt(signal.min(axis=1))
    return dict(signal_days=int(usable.sum()),observations=int(signal.count().sum()))


def catalog():
    from .history_signals import read_index
    result=paper(extended=True)
    try:
        index,key=read_index()
        result["archive"]=dict(index["stats"],as_of=index["as_of"],key=key)
    except (OSError,ValueError,TypeError,KeyError,AttributeError):
        result["archive"]=None
    return result


def preview(history,number):
    """Only allow pinned IDs. The historical comparison uses a verified local snapshot."""
    from .history_signals import comparison,read_index
    if type(number) is not int:
        raise ValueError("公式编号无效")
    entry=next((r for r in paper(extended=True)["rows"] if r["number"]==number and r.get("expression")),None)
    if not entry:
        raise ValueError("尚未映射")
    if not LOCK.acquire(blocking=False):
        raise ValueError("已有只读检查")
    try:
        index,key=read_index()
        panel,eligible,base=panel_data()
        fingerprint=base
        if {"industry","vwap"}.intersection(entry["fields"]):
            from .research_inputs import supplement
            panel,eligible,fingerprint=supplement(panel,eligible,base)
        signal=paper_signal(entry,panel,eligible)
        counts=coverage(signal)
        grid=eligible.loc["2019":"2020"]
        fields={f:int((panel[f].loc["2019":"2020"].notna()&grid).sum().sum()) for f in entry["fields"]}
        return dict(comparison(signal,index,base),**counts,panel_hash=fingerprint,archive_hash=key,
                    eligible=int(grid.sum().sum()),field_coverage=fields,source_hash=entry["source_hash"],number=number)
    finally:
        LOCK.release()
