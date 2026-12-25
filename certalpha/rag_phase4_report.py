"""Independent checks, diagnostics and deterministic report for the v4 development run."""
from __future__ import annotations

import argparse
from pathlib import Path
from math import erfc, sqrt

from . import rag_phase4 as pilot
from .rag_phase4 import ROOT,rc,save,fingerprint
from .rag_trial_report import evaluate, summary, NAMES, fmt
from .rag_trial import ARMS, TASKS
from .costeer_development import validate as compile_draft


def hac(series, lag=3):
    """One-sided positive mean, fixed Bartlett HAC lag, normal approximation."""
    n=len(series)
    if n<20:
        return None
    center=sum(series)/n
    z=[v-center for v in series]
    lrv=sum(x*x for x in z)/n
    for j in range(1,lag+1):
        lrv+=2*(1-j/(lag+1))*sum(x*y for x,y in zip(z,z[j:]))/n
    if lrv<=1e-15:
        return None
    return erfc(center/sqrt(2*lrv/n))/2


def adjust(formulas, budget):
    """Exploratory BH adjustment. Duplicate or unused slots do not reduce the budget."""
    scores={}
    for fid,f in formulas.items():
        p=hac([r["neutral"] for r in f["daily"] if r["neutral"] is not None and r["raw"] is not None])
        scores[fid]=dict(p=p,q=None)
    ranked=sorted((s["p"],fid) for fid,s in scores.items() if s["p"] is not None)
    ceiling=1.
    for i in range(len(ranked),0,-1):
        p,fid=ranked[i-1]
        ceiling=min(ceiling,p*budget/i)
        scores[fid]["q"]=ceiling
    return scores


def verified_rows():
    plan = rc.read(ROOT/"plan.json")
    if plan!=pilot.design():
        raise ValueError("计划、模型、原始语料或代码已变化")
    rows=pilot.validate(plan,ROOT)
    for r in rows:
        if r["stage"]=="eligible":
            if not compile_draft(r["expression"],"csmar")["ok"]:
                r.update(stage="compile_failed",contract=False)
    return plan,rows


def build():
    plan,rows=verified_rows()
    details,pairs,distances,files=evaluate(rows)
    return dict(schema="phase4-development-results/v1",plan=fingerprint(plan),
                seal=rc.digest(ROOT/"seal.json"),attempts=rows,formulas=details,pairs=pairs,
                summary=summary(rows,distances,plan["distance"]),style_hashes=files,
                stats=adjust(details,len(rows)),report_code=rc.digest(Path(__file__)),
                final_holdout_used=False,admission="NOT_REQUESTED")


def render(plan,data):
    lines=["# 第四期 · 受约束的因子提案","","固定历史沪深 300 开发样本，2023 年评价。每组 4 次，单次两个选择字符，含放弃选项，不重试。模型只选择预登记的机制、窗口和参考材料，程序生成公式及方向。","",
        "|组别|尝试|通过结构检查|可回测|独特公式|不同持仓|引用数|总 token|每个独特公式 token|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,v in data["summary"].items():
        lines.append("|"+"|".join(map(str,[NAMES[arm],v["attempts"],v["contracts"],v["backtested"],
                     v["distinct"],len(v["separated"]),v["refs"],v["tokens"],
                     round(v["tokens_per_distinct"]) if v["distinct"] else "—"]))+"|")
    lines+=["","## 同题比较","","|问题|两组材料一致|无研报|第一期|第二期|","|---|---|---|---|---|"]
    inputs={s["id"]:s["request"] for s in plan["slots"]}
    by_id={r["id"]:r for r in data["attempts"]}
    for i,q in enumerate(TASKS,1):
        same=inputs[f"fusion-{i}"]==inputs[f"discovery-{i}"]
        group=[by_id[f"{arm}-{i}"] for arm in ARMS]
        lines.append("|"+"|".join([q,"是" if same else "否"]+[r["formula"] or r["stage"] for r in group])+"|")
    lines+=["","## 公式与开发期诊断","","|编号|研究假设|窗口|原始 RankIC|双中性 RankIC|共同期数|原始扣费收益|双中性探索 q 值|",
            "|---|---|---|---:|---:|---:|---:|---:|"]
    for fid,f in data["formulas"].items():
        row=next(r for r in by_id.values() if r["formula"]==fid)
        lines.append(f"|{fid}|{row['mechanism']}|{row['terms'][0][1]} 日|{fmt(f['rankic'])}|{fmt(f['neutral'])}|{f['days']}|{f['net']:.2%}|{fmt(data['stats'][fid]['q'])}|")
    lines+=["","## 逐次提案与证据","","|提案|模型输出|公式或阶段|实际引用|同类历史记录数|预先移除选项数|",
            "|---|---|---|---|---:|---:|"]
    for r,s in zip(data["attempts"],plan["slots"],strict=True):
        refs=[e["doc"] for e in s["audit"] if e["id"] in (r["refs"] or [])]
        lines.append(f"|{r['id']}|{r['code']}|{r['formula'] or r['stage']}|{'、'.join(refs) or '无'}|{len(r.get('similar',[]))}|{len(s['removed'])}|")
    lines+=["","## 公式与方向",""]
    for fid in data["formulas"]:
        r=next(r for r in by_id.values() if r["formula"]==fid)
        lines += [f"**{fid}**　{r['hypothesis']}", "", chr(96)+r["expression"]+chr(96),""]
    lines+=["## 两两持仓差异","","|组合|排序相关性|前 30 名重合度|实际持仓距离|","|---|---:|---:|---:|"]
    for p,s in data["pairs"].items():
        lines.append(f"|{p}|{fmt(s['mean_spearman'])}|{fmt(s['mean_overlap'])}|{fmt(s['closing_distance'])}|")
    lines+=["","## 口径与限制","",
        "第三期原始纯 JSON 规则下 12 条均未通过。第四期沿用同题、同模型、同摘录，改变了搜索空间和解码方式。方向由程序逐项绑定，不能据此推断模型会自行解释机制。引用代表模型选择的线索，未经内容支持性核验。原件发布日期早于 2021-12-31，未证明当时已入本库。",
        "先在每个问题的 8 个选项内排除与旧实验及第三期诊断重复的排序公式，同类不同窗口只作提示。独特数按组内计算，跨组合并后按编号计一次。四题使用不同机制，组内多样性部分由设计决定。",
        "每 5 个交易日选前 30 名，下一交易日收盘成交，双边各 3 基点佣金，卖出印花税 5 基点，无滑点及冲击。不同持仓数按含现金日终权重平均半 L1 距离至少 20% 的最大子集统计。",
        "从可成交起点再过 5 个交易日收盘计算已成熟毛收益，原始与双中性 RankIC 采用相同完整截面。控制历史行业与流通市值。若平均原始 RankIC 不为正，本期不支持该假设。",
        "事后统计诊断对双中性日序列均值使用单侧正向检验，Bartlett HAC 滞后 3，正态近似，BH 按全部 12 个名额调整。样本短、同源依赖和既往搜索未消除，不能替代独立确证。不自动入池。"]
    return "\n".join(lines)+"\n"


def verify():
    plan,rows=verified_rows()
    data=rc.read(ROOT/"results.json")
    if (fingerprint(plan)!=data["plan"] or data["report_code"]!=rc.digest(Path(__file__))
            or data["seal"]!=rc.digest(ROOT/"seal.json") or data["final_holdout_used"] is not False):
        raise ValueError("结果指纹不一致")
    for name,sha in data["style_hashes"].items():
        if rc.digest(rc.ROOT/"data_csmar"/name)!=sha:
            raise ValueError("风格数据变化")
    for before,after in zip(rows,data["attempts"],strict=True):
        if before["stage"]=="eligible":
            if after["formula"]:
                if fingerprint(before["key"])!=fingerprint(data["formulas"][after["formula"]]["key"]):
                    raise ValueError("公式映射错误")
                before.update(stage="evaluated",formula=after["formula"])
            else:
                before["stage"]="flat_or_insufficient"
        if fingerprint(before)!=fingerprint(after):
            raise ValueError("调用与结果不符")
    distances={tuple(k.split("/")):v["closing_distance"] for k,v in data["pairs"].items()}
    if (summary(rows,distances,plan["distance"])!=data["summary"]
            or data["stats"]!=adjust(data["formulas"],len(rows))
            or render(plan,data)!=(ROOT/"report.md").read_text(encoding="utf8")
            or rc.read(ROOT/"result_seal.json")!={n:rc.digest(ROOT/n) for n in ("results.json","report.md","plan.json","seal.json")}):
        raise ValueError("归档统计或报告不一致")
    print("verified",len(rows),len(data["formulas"]),len(data["pairs"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    if not parser.parse_args().verify:
        data=build()
        text=render(rc.read(ROOT/"plan.json"),data)
        save(ROOT/"results.json",data)
        with (ROOT/"report.md").open("x",encoding="utf8") as stream:
            stream.write(text)
        save(ROOT/"result_seal.json",{n:rc.digest(ROOT/n) for n in ("results.json","report.md","plan.json","seal.json")})
        print(text[:610])
    verify()
