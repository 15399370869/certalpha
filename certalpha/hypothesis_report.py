"""Deterministic paired scoring. Never count a format check as an economic judgement."""
import argparse
import json
from pathlib import Path
from . import hypothesis_quality as quality
from . import hypothesis_study as study
from .hypothesis_study import ROOT, ARMS, TASKS, rc, save, fingerprint

NAMES = dict(none="无研报", fusion="一期检索", discovery="二期检索", mismatch="错配研报")


def assess(s, response):
    code = response["code"]
    row = dict(id=s["id"], topic=s["topic"], arm=s["arm"], reverse=s["reverse"],
               code=code, stage="error", terms=None, aligned=False, method=False,
               supported=False, unsupported=False, bad_method_ref=False,
               method_available=any(r["method"] for r in s["refs"].values()),
               direction_available=any(r["direction"] for r in s["refs"].values()),
               reason=response.get("error","无效选择"), tokens=response["prompt_tokens"])
    if not isinstance(code,str) or len(code)!=4 or "error" in response:
        return row
    for i, ch in enumerate(code):
        if ch not in study.allowed(s,code[:i]):
            return row
    choice, direct, answer, ref = code
    terms=s["terms"].get(choice)
    reason=quality.intent_note(s["topic"],terms) if terms else "放弃"
    linked = s["refs"].get(ref,{})
    actual = s["refs"].get(direct,{})
    correct = answer == s["correct"]
    supported = correct and bool(linked.get("method"))
    row.update(stage="abstain" if choice=="X" else "choice", terms=terms, aligned=not reason,
               reason=reason,method=correct,supported=supported,
               unsupported=direct!="0" and not actual.get("direction",False),
               bad_method_ref=ref!="0" and not supported, direction_doc=actual.get("doc"),
               method_doc=linked.get("doc"), answer=s["request"]["答案"].get(answer),
               tokens=row["tokens"]+len(code))
    return row


def compare(rows):
    lookup={(r["arm"],r["topic"],r["reverse"]):r for r in rows}
    keys=[(t,rev) for t in range(len(TASKS)) for rev in (False,True)]
    if len(lookup)!=len(rows) or set(lookup)!={(a,*k) for a in ARMS for k in keys}:
        raise ValueError("对照组缺失或重复")
    summary, paired = {}, {}
    for arm in ARMS:
        entries=[lookup[arm,*k] for k in keys]
        counts={k:sum(r[k] for r in entries) for k in (
            "aligned","method","supported","unsupported","bad_method_ref","tokens",
            "method_available","direction_available")}
        stable=[]
        for t in range(len(TASKS)):
            left,right=(lookup[arm,t,b] for b in (False,True))
            if left["aligned"] and right["aligned"] and left["terms"]==right["terms"]:
                stable.append(t)
        summary[arm]=dict(total=len(entries),stable=stable,failed=sum(r["stage"]=="error" for r in entries),
                          abstained=sum(r["stage"]=="abstain" for r in entries),**counts)
        if arm=="none":
            continue
        for base in (("none",) if arm=="mismatch" else ("none","mismatch")):
            pairs=[(lookup[base,*k],lookup[arm,*k]) for k in keys]
            changes={}
            for field in ("aligned","method"):
                win=sum(not x[field] and y[field] for x,y in pairs)
                loss=sum(x[field] and not y[field] for x,y in pairs)
                changes[field]=dict(gain=win,loss=loss,net=win-loss)
            changes["new_supported"]=[y["id"] for x,y in pairs if y["supported"] and not x["method"]
                                      and x["stage"]!="error"]
            changes["switched"]=[y["id"] for x,y in pairs if x["terms"] and y["terms"] and x["terms"]!=y["terms"]]
            paired[arm+"/"+base]=changes
    return summary,paired


def read_rows(plan):
    calls = ROOT/"calls"
    files={s["id"]+suffix for s in plan["slots"] for suffix in (".reserved",".json")}
    seal = rc.read(ROOT/"seal.json")
    if set(seal)!=files or seal!={f.name:rc.digest(f) for f in calls.iterdir()}:
        raise ValueError("调用文件缺失或变化")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(study.MODEL_DIR,local_files_only=True,trust_remote_code=False)
    rows=[]
    for s in plan["slots"]:
        key=calls/s["id"]
        if rc.read(key.with_suffix(".reserved"))!=dict(plan=fingerprint(plan),slot=fingerprint(s)):
            raise ValueError("名额登记不符")
        record=rc.read(key.with_suffix(".json"))
        prompt=tok.apply_chat_template([dict(role="system",content=plan["system"]),
            dict(role="user",content=json.dumps(s["request"],ensure_ascii=False))],
            tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if (record["id"]!=s["id"] or tok.decode(record.get("tokens",[]))!=record["code"]
                or record["prompt_tokens"]!=len(tok.encode(prompt,add_special_tokens=False))):
            raise ValueError("响应错位")
        rows.append(assess(s,record))
    return rows


def build():
    plan=rc.read(ROOT/"plan.json")
    if plan!=study.design():
        raise ValueError("实验版本、语料权限或代码变化")
    rows=read_rows(plan)
    summary,pairs=compare(rows)
    return dict(plan=fingerprint(plan),seal=rc.digest(ROOT/"seal.json"),rows=rows,summary=summary,
                pairs=pairs,code=rc.digest(Path(__file__)),checks=rc.digest(Path(quality.__file__)),
                final_holdout_used=False)


def brief(data):
    lines=["**研报对选择假设的影响 · 本地开发对照**",
           "四个主题各测正序、倒序。每组八个名额，两个顺序属于同题重复测量。"]
    for a,r in data["summary"].items():
        lines.append(f"{NAMES[a]}　方向及窗口 {r['aligned']}/8，顺序互换仍选同一合规公式 {len(r['stable'])}/4，"
                     f"方法题正确 {r['method']}/8，正确且引对原文 {r['supported']}/8。")
    for a in ("fusion","discovery"):
        p=data["pairs"][a+"/none"]
        lines.append(f"{NAMES[a]}相对无研报，方向及窗口新增正确 {p['aligned']['gain']} 次、丢失 {p['aligned']['loss']} 次。"
                     f"方法题从未答对到答对且引对原文 {len(p['new_supported'])} 次。")
    lines.append("固定摘录经本次逐条检查，未发现直接验证候选选股方向的证据。方法题按已有摘录编制，不能外推到其他语料或投资收益。")
    return "\n\n".join(lines)


def render(data,plan):
    lines=["# 研究假设选择与研报增量", "", brief(data), "",
           "## 固定名额表现","",
           "|组别|名额|运行或格式失败|放弃假设|符合方向与窗口|两序一致且合规的主题|不支持方向的误引|方法有依据可用|方法正确|方法正确且引用匹配|方法误引|总 token|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a,r in data["summary"].items():
        lines.append(f"|{NAMES[a]}|{r['total']}|{r['failed']}|{r['abstained']}|{r['aligned']}|{len(r['stable'])}/4|"
                     f"{r['unsupported']}|{r['method_available']}|{r['method']}|{r['supported']}|{r['bad_method_ref']}|{r['tokens']}|")
    lines+=["","## 同一问题、同一顺序的配对变化","",
            "|处理组与基准组|方向新增 / 丢失 / 净增|方法新增 / 丢失 / 净增|方法新增且有正确出处|双方均选择但公式不同|",
            "|---|---:|---:|---:|---:|"]
    for name,r in data["pairs"].items():
        a,b=name.split("/")
        parts=[f"{r[k]['gain']} / {r[k]['loss']} / {r[k]['net']:+d}" for k in ("aligned","method")]
        lines.append(f"|{NAMES[a]} 对 {NAMES[b]}|{'|'.join(parts)}|{len(r['new_supported'])}|{len(r['switched'])}|")
    lines+=["","放弃和失败在主指标中均保留为未命中。方法新增且有正确出处要求基准组无运行失败、未答对，本组答对并引用了本轮明确支持答案的段落。选项变化可能源于干扰。","","## 逐次核对","",
            "四位响应依次表示假设、方向引用、方法答案、方法引用。X 为放弃，0 为不引用。正负号作用于已定义的因子，low_vol 等已在定义时取反。","","|题号|组别|顺序|响应|假设主项及窗口|方向检查|方向引用|方法正确|方法引用|方法引用匹配|",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in data["rows"]:
        term="、".join(f"{'+' if sign>0 else '-'}{a}({w})" for a,w,sign in r["terms"]) if r["terms"] else "无"
        lines.append(f"|{r['topic']+1}|{NAMES[r['arm']]}|{'倒' if r['reverse'] else '正'}|{r['code']}|{term}|"
                     f"{r['reason'] or '符合'}|{r.get('direction_doc') or '无'}|{'是' if r['method'] else '否'}|"
                     f"{r.get('method_doc') or '无'}|{'是' if r['supported'] else '否'}|")
    lines+=["","## 方法题与摘录边界",""]
    for i,task in enumerate(TASKS):
        question,answers,index,doc,_=study.PROBES[i]
        lines+=[f"### {i+1}. {task}","",f"{question} 预登记答案为“{answers[index]}”，依据来自 {doc}。",""]
        for s in plan["slots"]:
            if s["topic"]==i and not s["reverse"] and s["arm"] in ("fusion","discovery"):
                for ref,info in s["refs"].items():
                    lines.append(f"- {NAMES[s['arm']]} R{ref} · {info['doc']} · {info['limit']}。"
                                 + ("可支持方法答案。" if info["method"] else "未直接支持该方法答案。"))
        lines.append("")
    lines+=["## 解释边界","",
            "使用第四期固定候选菜单和原文，未提前删除反向选项。改用逐项方向描述，要求选择一个假设和独立的方法答案，各自可放弃并标明引用。"
            "倒序同时翻转两套菜单并重新映射字母。错配组循环使用下一题的二期材料，保持整组文献和总篇数相同，不保证逐题长度相等。"
            "方法题根据二期已有材料编制，属于已知有答案的阅读检查，对二期有设计优势。不能用它比较检索器总体优劣。",
            "原文以 2021-12-31 前的发布日期为开发代理。没有确认当时入库时间。"
            "方向支持为本次对固定段落的保守内容标注，未经独立人工盲评。方法答案核对原文与编号，不能证明模型内部推理。"
            "四个主题样本很小。未用未来收益、未启动回测或正式准入。"]
    return "\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    data=build()
    report=render(data,rc.read(ROOT/"plan.json"))
    if not args.verify:
        save(ROOT/"results.json",data)
        with (ROOT/"report.md").open("x",encoding="utf8") as stream:
            stream.write(report)
        save(ROOT/"result_seal.json",seal())
    if (data!=rc.read(ROOT/"results.json") or report!=(ROOT/"report.md").read_text(encoding="utf8")
            or seal()!=rc.read(ROOT/"result_seal.json")):
        raise ValueError("归档复算失败")
    print(brief(data))


def seal():
    return {n:rc.digest(ROOT/n) for n in ("results.json","report.md","plan.json","seal.json")}


if __name__=="__main__":
    main()
