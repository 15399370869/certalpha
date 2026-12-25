"""Local research graph. No new calls, no feedback to the generator."""
from collections import Counter
import argparse
import json

from . import comparison_diversity as div
from .rag_trial import ROOT, ARMS, fingerprint, rc, save
from .rag_trial_report import NAMES
from .rag_trial_diagnostic import replay


def formula_id(key):
    return "formula/"+fingerprint(key)[:20]


def mechanism(key):
    """Same atoms and signs, ignoring lookback. This is a proxy, not a semantic verdict."""
    return tuple(sorted((atom,1 if n>0 else -1) for atom,_,n,_ in key if n))


def graph(root=ROOT):
    plan, rows = replay(root)
    result = rc.read(root/"diagnostic.json")
    if (result["plan"] != fingerprint(plan) or result["seal"] != rc.digest(root/"calls_seal.json")
            or [r["id"] for r in result["attempts"]] != [r["id"] for r in rows]):
        raise ValueError("生成、评估和计划未绑定")
    nodes,edges,failures,families = {},[],{},{}
    def connect(a,rel,b):
        if a not in nodes or b not in nodes:
            raise ValueError("缺少节点")
        edges.append(dict(source=a,relation=rel,target=b))
    def add_formula(key):
        fid = formula_id(key)
        nodes[fid] = dict(kind="formula",key=key)
        for atom,w,n,d in key:
            factor = f"atom/{atom}/{w}"
            nodes[factor] = dict(kind="atom",name=atom,window=w)
            connect(fid,"weight="+str(n)+"/"+str(d),factor)
        return fid
    for name,s in plan["sources"].items():
        nodes["report/"+name]=dict(kind="report",**s)
    path = rc.OUT/"factorial"
    for arm,attempts in rc.read(path/"attempts.json").items():
        for row in attempts:
            uid = "v1/"+row["id"]
            nodes[uid] = dict(kind="archive",arm=arm,stage=row["failure_stage"],
                              year=2022, source="research_comparison_v1/factorial/attempts.json")
            if row.get("terms"):
                key = div.formula(row["terms"])
                fid = add_formula(key)
                connect(uid,"proposed",fid)
                if (row["failure_stage"]=="2022成本后收益门槛" and row["development"]["net_return"]<=0):
                    failures.setdefault(fid,[]).append(uid)
                    families.setdefault(mechanism(key),[]).append(uid)
    counts = {arm:dict(tested=0,exact=0,same_family=0,citing=0) for arm in ARMS}
    for slot,row,res in zip(plan["slots"],rows,result["attempts"],strict=True):
        uid = "v3/"+slot["id"]
        nodes[uid] = dict(kind="proposal",arm=row["arm"],task=slot["request"]["task"],
                          stage=res["stage"],hypothesis=row.get("hypothesis"),
                          invalid_refs=row["invalid_refs"],contract=row["contract"])
        cited = False
        for record in slot["audit"]:
            key = "report/"+record["doc"]
            ref = uid+"/"+record["id"]
            nodes[ref] = dict(kind="excerpt",chunk=record["chunk"],offsets=record["offsets"])
            connect(ref,"from",key)
            connect(uid,"received",ref)
            if record["id"] in (row["refs"] or []):
                connect(uid,"cited",ref)
                cited = True
        stat = counts[row["arm"]]
        stat["citing"] += int(cited)
        if res["formula"]:
            key = row["key"]
            fid = add_formula(key)
            connect(uid,"proposed",fid)
            stats = result["formulas"][res["formula"]]
            if formula_id(stats["key"]) != fid:
                raise ValueError("公式与评价错位")
            ev = "2023/"+res["formula"]
            nodes[ev] = dict(kind="development_only",year=2023,raw_ic=stats["rankic"],
                             neutral_ic=stats["neutral"],days=stats["days"])
            connect(fid,"evaluated_in",ev)
            stat["tested"] += 1
            stat["exact"] += int(fid in failures)
            stat["same_family"] += int(mechanism(key) in families)
            for previous in families.get(mechanism(key),[]):
                connect(uid,"similar_to_2022_failure",previous)
    return dict(scope="Post-hoc wrapper-only replay. Historical HS300 development only. No claim validation.",
                archive_attempts_sha256=rc.digest(path/"attempts.json"),plan=fingerprint(plan),
                evaluation_sha256=rc.digest(root/"diagnostic.json"),counts=counts,nodes=nodes,
                edges=list({tuple(e.values()):e for e in edges}.values()))


def neighbors(g, node):
    if node not in g["nodes"]:
        raise KeyError(node)
    edges = [e for e in g["edges"] if node in (e["source"],e["target"])]
    ids = {node}|{key for e in edges for key in (e["source"],e["target"])}
    return dict(nodes={k:g["nodes"][k] for k in sorted(ids)},edges=edges)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--node")
    args = parser.parse_args()
    g = graph()
    if args.node:
        print(json.dumps(neighbors(g,args.node),ensure_ascii=False,indent=2))
        return
    lines = ["# 事后诊断 · 研报引用与开发失败记录的关联","",
        "|组别|可回测|与旧失败公式完全相同|同向同类特征组合|至少引用一条入选资料的尝试|",
        "|---|---:|---:|---:|---:|"]
    for a,s in g["counts"].items():
        lines.append(f"|{NAMES[a]}|{s['tested']}|{s['exact']}|{s['same_family']}|{s['citing']}|")
    lines += ["","对照对象为旧实验中 2022 年成本后收益未超过零的开发候选。同类只按特征及其符号比较，忽略窗口，包含完全相同项。该指标不能证明经济机制相同或新试验一定失败。引用只统计本次实际提供的编号。","",
              "## 逐条追溯","","|提案|收到的原件|引用的原件|同类开发失败记录|","|---|---|---|---|"]
    def targets(key,rel):
        return [e["target"] for e in g["edges"] if e["source"]==key and e["relation"]==rel]
    for key,node in g["nodes"].items():
        if node["kind"]!="proposal":
            continue
        def refs(rel):
            return "、".join(targets(x,"from")[0].split("/")[-1] for x in targets(key,rel)) or "—"
        failed = "、".join(targets(key,"similar_to_2022_failure")) or "—"
        lines.append(f"|{key}|{refs('received')}|{refs('cited')}|{failed}|")
    save(ROOT/"links.json",g)
    with (ROOT/"links.md").open("x",encoding="utf8") as out:
        out.write("\n".join(lines)+"\n")
    print("\n".join(lines[:8]))


if __name__=="__main__":
    main()
