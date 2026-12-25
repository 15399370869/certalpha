"""Verify local study evidence links without making any new model calls."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import json

from certalpha.rag_trial import ROOT, rc, fingerprint, save
from certalpha.rag_trial_links import graph
from certalpha.rag_trial_report import summary, report
from certalpha.rag_neural import preserve_baseline
from scripts.evaluate_rag_phase3 import OUT, METHODS, grades


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify():
    g = graph()
    require(fingerprint(g)==fingerprint(rc.read(ROOT/"links.json")), "证据图与提案不一致")
    plan = rc.read(ROOT/"plan.json")
    primary = rc.read(ROOT/"results.json")
    data = rc.read(ROOT/"diagnostic.json")
    require(report(primary)==(ROOT/"report.md").read_text(encoding="utf8"), "主报告不符")
    require(data["primary_sha256"]==rc.digest(ROOT/"results.json") and data["posthoc"],"诊断未绑定主报告")
    for result in [primary,data]:
        for name,sha in result["code"].items():
            file = Path(name).with_suffix(".py")
            require(rc.digest(Path(rc.__file__).with_name(file.name))==sha,"分析代码变化 "+name)
    for name,sha in data["style_hashes"].items():
        require(rc.digest(rc.ROOT/"data_csmar"/name)==sha,"风格数据变化")
    distance = {}
    for a,b in combinations(sorted(data["formulas"]),2):
        pair = data["pairs"][a+"/"+b]
        distance[a,b]=pair["closing_distance"]
        require(len(pair["daily"])==pair["signal_days"],"信号日期缺失")
    require(summary(data["attempts"],distance,plan["distance"])==data["summary"],"分母或汇总不符")
    require(all(len(plan["slots"])==len(x["attempts"])==12 for x in (primary,data)),"预算不一致")
    for s in plan["slots"]:
        for e,frag in zip(s["audit"],s["request"]["reports"],strict=True):
            text=(Path(rc.NOTES_DIR)/e["doc"]).read_bytes().decode("utf8")
            require(e["id"]==frag["id"] and "\n".join(text[a:b] for a,b in e["offsets"])==frag["text"],
                    "资料偏移与引用错位")
    d = rc.read(OUT/"ranking.json")
    derived = []
    for row in d["cases"]:
        docs = preserve_baseline(row["discovery"]["docs"],row["neural"]["docs"],4)
        derived.append(dict(group=row["group"],query=row["query"],docs=docs,targets=row["targets"],
                            hit=bool(set(docs)&set(row["targets"] or []))))
        require(docs[:1]==row["discovery"]["docs"][:1],"首位或拒答丢失")
    totals = {k:sum(r["hit"] for r in derived if r["group"]==k) for k in ("regression","title")}
    totals["refused"]=sum(r["targets"]==[] and not r["docs"] for r in derived)
    check = dict(posthoc=True,original_sha256=rc.digest(OUT/"ranking.json"),cases=derived,summary=totals)
    if not (OUT/"guarded.json").exists():
        save(OUT/"guarded.json",check)
    require(check==rc.read(OUT/"guarded.json"),"保护规则复算差异")
    human = grades(rc.read(OUT/"judgements.json"),rc.read(OUT/"mapping.json"))
    methods = {k:v for k,v in d["summary"].items()}
    methods["guarded"]=totals
    lines = ["# 第三期 · 本地检索对照","","|路径|原有指定文件命中|题名指定文件命中|正确拒答|单次中位耗时|",
             "|---|---:|---:|---:|---:|"]
    for k,label in zip((*METHODS,"guarded"),("第一期","第二期","向量与重排","事后保留第二期首位和拒答"),strict=True):
        m=methods[k]
        latency=str(m["median_ms"])+" ms" if "median_ms" in m else "仅复排存档"
        lines.append(f"|{label}|{m['regression']}/4|{m['title']}/9|{m['refused']}/3|{latency}|")
    lines += ["","每题最多四份文献。耗时覆盖 24 个查询，含当前语料及授权指纹检查，与第二期仅计热索引的计时范围不同。CPU 同期执行其他任务，时间仅供诊断。",
              "向量检索使用文档首段与标题，交叉编码器对候选片段重排。事后保护规则只对已保存的排序重放，未独立验证。","",
              f"独立问题盲评进度为 {human.get('complete',0)}/{human.get('total',0)}，未将开发题命中统计当成人工相关性评分。",
              "","## 每题指定文件的名次","","|检索问题|第一期|第二期|向量与重排|事后保护|","|---|---:|---:|---:|---:|"]
    for r,b in zip(d["cases"],derived,strict=True):
        if r["targets"] is None:
            continue
        def mark(docs):
            if not r["targets"]:
                return "误召回" if docs else "拒答"
            return next((str(i) for i,doc in enumerate(docs,1) if doc in r["targets"]),"未命中")
        lines.append("|"+"|".join([r["query"]]+[mark(r[k]["docs"]) for k in METHODS]+[mark(b["docs"])])+"|")
    text="\n".join(lines)+"\n"
    path=OUT/"report.md"
    if not path.exists():
        with path.open("x",encoding="utf8") as f:
            f.write(text)
    require(path.read_text(encoding="utf8")==text,"检索报告不一致")
    print("verified",len(g["nodes"]),len(g["edges"]),Counter(r["stage"] for r in data["attempts"]),human)


if __name__=="__main__":
    verify()
