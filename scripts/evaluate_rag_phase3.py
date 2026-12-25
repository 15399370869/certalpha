"""Local ranking comparison and blind human judgements. Never infer missing grades."""
import argparse
import json
from pathlib import Path
import random
from statistics import mean, median
from time import perf_counter

from certalpha._paths import NOTES_DIR, RUNS_DIR
from certalpha.rag_evidence import get_index, build_evidence_packet
from certalpha.rag_neural import LocalSearch
from certalpha.rag_trial import fingerprint, save
from scripts.evaluate_rag_discovery import PROBES

OUT = Path(RUNS_DIR)/"rag_phase3"/"ranking"
BLIND = (
    "高换手策略的净收益对调仓频率是否敏感",
    "机器学习选股如何处理训练集和测试集之间的重叠",
    "分析师共同覆盖构建关联网络时有哪些偏差",
    "极端行情下低风险股票的表现",
    "不同时间窗口的动量因子是否存在反转",
    "成交量下降能否解释短周期价格走势",
    "特征数量增加何时会损害样本外效果",
    "经济周期变化与行业轮动",
)
METHODS = ("fusion","discovery","neural")


def grades(labels, mapping):
    rows = labels["items"]
    ids = [x["id"] for x in rows]
    if (len(ids)!=len(set(ids)) or set(ids)!=set(mapping["keys"])
            or any(mapping["keys"][x["id"]]["digest"] != fingerprint([x["query"],x["text"]]) for x in rows)):
        raise ValueError("盲评样本缺失、重复或被替换")
    valid = [r for r in rows if type(r.get("grade")) is int and r["grade"] in (0,1,2)]
    if len(valid)!=len(rows):
        return dict(status="待人工标注",complete=len(valid),total=len(rows))
    if not labels.get("reviewer","").strip():
        raise ValueError("必须填写实际评审人")
    from math import log2
    scores = {}
    for method in METHODS:
        values = []
        for q in BLIND:
            subset = [x for x in rows if x["query"]==q]
            def dcg(g):
                return sum((2**v-1)/log2(i+2) for i,v in enumerate(g[:4]))
            ideal = dcg(sorted([x["grade"] for x in subset],reverse=True))
            if not ideal:
                continue
            order = {mapping["keys"][x["id"]]["ranks"][method]:x["grade"] for x in subset
                     if method in mapping["keys"][x["id"]]["ranks"]}
            values.append(dcg([order.get(i,0) for i in range(1,5)])/ideal)
        scores[method] = dict(ndcg4=mean(values) if values else None, defined=len(values), total=len(BLIND))
    return dict(status="已标注", reviewer=labels["reviewer"],scores=scores)


def evaluate():
    import torch
    torch.set_num_threads(4)
    ix = get_index(str(NOTES_DIR))
    start = perf_counter()
    model = LocalSearch(ix)
    elapsed = perf_counter()-start
    print("index",len(model.cards),round(elapsed,2),flush=True)
    seeds = [json.loads(line) for line in (Path(RUNS_DIR)/"rag_eval_v1/seed.jsonl").read_text(
        encoding="utf8").splitlines() if line.strip()]
    cases = [("regression",s["query"],s["expected_docs"]) for s in seeds if s.get("labeled") is True]
    cases += [("title",q,[doc] if doc else []) for q,doc in PROBES]
    cases += [("blind",q,None) for q in BLIND]
    rows, samples = [], {}
    for group,q,targets in cases:
        row = dict(group=group,query=q,targets=targets)
        for method in METHODS:
            start = perf_counter()
            if method=="neural":
                hits = model.search(q)
            else:
                model.check_version()
                hits = build_evidence_packet(q,ix,top_k=4,fusion=True,include_weak=True,
                                             discovery=method=="discovery")["entries"]
            docs = [h["doc"] for h in hits]
            row[method] = dict(docs=docs,ms=round((perf_counter()-start)*1000,2),
                rank=next((i for i,d in enumerate(docs,1) if targets and d in targets),None))
            if group=="blind":
                for rank,item in enumerate(hits,1):
                    c = ix.chunks[ix.positions[item["chunk_id"]]]
                    samples.setdefault((q,c.chunk_id),dict(text=c.text,doc=c.doc,ranks={}))["ranks"][method]=rank
        print(group,q,[row[m]["rank"] for m in METHODS],flush=True)
        rows.append(row)
    items,keys = [],{}
    pairs = list(samples.items())
    random.Random(383).shuffle(pairs)
    for i,((q,cid),e) in enumerate(pairs):
        ident = f"B{i+1:03}"
        items.append(dict(id=ident,query=q,text=e["text"],grade=None))
        keys[ident] = dict(chunk_id=cid,doc=e["doc"],ranks=e["ranks"],digest=fingerprint([q,e["text"]]))
    labels = dict(reviewer="",instructions="评估段落对问题的直接帮助，0 无关，1 部分相关，2 直接回答。全部完成后填写评审人。",items=items)
    mapping = dict(version=ix.corpus_version, keys=keys)
    summary = {}
    for method in METHODS:
        summary[method] = {g:sum(bool(r[method]["rank"]) for r in rows if r["group"]==g) for g in ("regression","title")}
        summary[method].update(refused=sum(not r[method]["docs"] for r in rows if r["targets"]==[]),
                               median_ms=round(median(r[method]["ms"] for r in rows),1))
    data = dict(corpus=ix.corpus_version, models=model.hashes, build_seconds=elapsed, cases=rows,
                summary=summary, human=grades(labels,mapping))
    OUT.mkdir(parents=True)
    save(OUT/"judgements.json",labels)
    save(OUT/"mapping.json",mapping)
    save(OUT/"ranking.json",data)
    print(summary,data["human"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--score",type=Path)
    args = p.parse_args()
    if args.score:
        print(grades(json.loads(args.score.read_bytes()),json.loads((OUT/"mapping.json").read_bytes())))
    else:
        evaluate()
