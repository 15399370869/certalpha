"""Explicit workbench commands for constrained drafts and locally audited evidence."""
import json
import re
from pathlib import Path
from . import factor_choices as fc
from .hypothesis_quality import challenge, intent_note
from .hypothesis_selection import prompt_choices, select, semantic_choices
from .rag_phase4 import ROOT, rc, fingerprint
from .rag_trial_report import unique_fields, NAMES, fmt

PROJECT = "第四期 · CSMAR 历史沪深300 · 2023 开发区间"
COMMANDS = ("因子证据","约束生成")


def study_summary(plan):
    from . import hypothesis_report as report
    from .hypothesis_study import ROOT as folder, PLAN_SHA
    try:
        if fingerprint(plan)!=PLAN_SHA or report.seal()!=rc.read(folder/"result_seal.json"):
            raise ValueError
        result=rc.read(folder/"results.json")
        if (result["plan"]!=fingerprint(rc.read(folder/"plan.json"))
                or result["seal"]!=rc.digest(folder/"seal.json") or result["final_holdout_used"] is not False
                or report.compare(result["rows"])!=(result["summary"],result["pairs"])):
            raise ValueError
        return report.brief(result)
    except (KeyError,ValueError,TypeError,OSError):
        return "研报增量对照缺失或校验未通过，暂不展示。"


def review_limit(plan, doc):
    from .hypothesis_study import LIMITS, PLAN_SHA
    if fingerprint(plan)!=PLAN_SHA:
        return "当前摘录未经核对"
    return LIMITS.get(doc.split("/")[-1].removesuffix(".txt"), "当前摘录未经核对")


def method_note(plan, topic):
    """Only a local method reminder. Never send original excerpts or this note to a provider."""
    from .hypothesis_study import PLAN_SHA, PREVIOUS, labels
    from .rag_usage import Usage
    if fingerprint(plan)!=PLAN_SHA:
        return None
    notes=(
        "提高相邻预测差异的惩罚可能同时降低换手和训练拟合。复核降低换手的代价。",
        "滚动训练依赖因子动量的假设可能失效。若使用滚动模型，分市场状态复核。",
        "提高调仓频率会增加对执行与流动性的要求。单列不可成交样本和成本敏感性。",
        "研报用重复测量方差分析比较重采样下的交叉验证结果。保留所有窗口，另核对过拟合风险。",
    )
    try:
        old=rc.read(PREVIOUS/"plan.json")
        if fingerprint(old)!=plan["previous_plan"]:
            return None
        s=next(s for s in plan["slots"] if s["arm"]=="discovery" and s["topic"]==topic)
        number,ref=next((n,r) for n,r in labels(topic,s).items() if r["method"])
        doc="ht_texts/"+ref["doc"]+".txt"
        base=Path(rc.NOTES_DIR).resolve()
        source=(base/doc).resolve()
        if (not source.is_relative_to(base)
                or not Usage(base).allows_resolved(doc,source.relative_to(base).as_posix(),"model_excerpt")
                or rc.digest(source)!=old["sources"][doc]["sha256"]):
            return None
        return dict(doc=ref["doc"],slot=s["id"],ref="R"+number,offsets=ref["offsets"],
                    sha256=old["sources"][doc]["sha256"],note=notes[topic])
    except (OSError,ValueError,KeyError,TypeError,StopIteration):
        return None


def executable(terms):
    """Translate the pilot's centered percentile ranks to the workbench's ordinal rank DSL."""
    fc.identity(terms)
    parts=[]
    for atom,w,sign in terms:
        raw=fc.VARIABLES[atom][2].format(w=w)
        if atom not in ("momentum","reversal"):
            raw=f"-({raw})"
        # With average ties rank(x)+rank(-x)-1 is the valid count for this term, day and pool.
        rank=f"rank({raw})"
        pct=f"({rank} / ({rank} + rank(-({raw})) - 1) - 0.5)"
        parts.append(("-" if sign<0 else "")+pct)
    return "("+" + ".join(parts)+f") / {len(parts)}"


def records():
    seal=rc.read(ROOT/"result_seal.json")
    names=("results.json","report.md","plan.json","seal.json")
    if seal!={n:rc.digest(ROOT/n) for n in names}:
        raise ValueError("报告指纹不一致")
    plan,results=rc.read(ROOT/"plan.json"),rc.read(ROOT/"results.json")
    if (results["plan"]!=fingerprint(plan) or results["seal"]!=seal["seal.json"]
            or results["final_holdout_used"] is not False or plan["year"]!=2023
            or plan["code"]["factor_choices"]!=rc.digest(ROOT.parents[1]/"certalpha/factor_choices.py")):
        raise ValueError("第四期报告与当前协议不一致")
    return plan,results


def lookup(plan,results,key):
    if key=="增量":
        return study_summary(plan)
    lines=[PROJECT,"数据仅用于开发复核，未进入正式确认。主题与窗口提示按新草稿规则事后标注。"]
    topics={s["id"]:s["topic"] for s in plan["slots"]}
    if not key:
        for fid,s in results["formulas"].items():
            row=next(r for r in results["attempts"] if r["formula"]==fid)
            note=intent_note(topics[row["id"]],row["terms"])
            lines.append(f"**{fid}**　{row['mechanism']} · {row['terms'][0][1]}日 · 双中性 RankIC {fmt(s['neutral'])}"
                         + (" · "+note if note else ""))
        lines.append("输入「因子证据 F01」查公式及来源，或输入「因子证据 ht08」反查收到、引用该报告的提案。")
        return "\n\n".join(lines)
    if re.fullmatch("ht[0-9]{2,3}",key.lower()):
        doc="ht_texts/"+key.lower()+".txt"
        refs=[]
        for s,r in zip(plan["slots"],results["attempts"],strict=True):
            for entry in s["audit"]:
                if entry["doc"]==doc:
                    action="已引用" if entry["id"] in (r["refs"] or []) else "仅收到"
                    refs.append(f"{s['id']} · {r['formula'] or r['stage']} · {action} · "+review_limit(plan,doc))
        return "\n\n".join(lines+[doc]+(refs or ["本次没有收到这份研报。"]))
    fid=key.upper()
    if fid not in results["formulas"]:
        return "第四期未找到该公式。输入「因子证据」查看已归档编号。"
    stats=results["formulas"][fid]
    matches=[(s,r) for s,r in zip(plan["slots"],results["attempts"],strict=True) if r["formula"]==fid]
    _,first=matches[0]
    note=intent_note(topics[first["id"]],first["terms"])
    lines.extend([f"**{fid}　{first['mechanism']}**",matches[0][0]["request"]["task"]+(" · "+note if note else ""),
        first["hypothesis"],first["expression"],fc.FALSIFIER,
        "这里的 rank 为各项在当日有效成分内的百分位排名，减去 0.5 后合成。",
        f"同一完整截面共 {stats['days']} 个到期信号日，原始 RankIC {fmt(stats['rankic'])}，"
        f"行业和流通市值双中性后 {fmt(stats['neutral'])}，原始组合扣费收益 {stats['net']:.2%}。",
        "每5日选前30只，下一交易日收盘成交，双边佣金各3基点，卖出印花税5基点，未含冲击与滑点。"])
    for slot,r in matches:
        if slot["id"]!=r["id"]:
            raise ValueError("提案错位")
        cited=[e["doc"]+"（"+review_limit(plan,e["doc"])+ "）" for e in slot["audit"] if e["id"] in r["refs"]]
        lines.append(f"{NAMES[r['arm']]} · {slot['id']} · "+("引用 "+"、".join(cited) if cited else "未引用研报"))
    lines.append("同类历史提案　"+("、".join(first["similar"]) or "本次对照范围内未命中"))
    lines.append("摘录范围提示仅适用于本次材料。引用编号不代表选股方向已获验证。")
    return "\n\n".join(lines)


def freeze(question,turn,history):
    if not question.startswith(COMMANDS):
        return None
    def notice(text):
        return {"answer":text}
    if (turn["dataSource"],turn["universe"])!=("csmar","hs300") or turn.get("branchFeedback"):
        return notice("第四期仅用于 CSMAR 沪深300 的独立探索，请先切换范围并取消父实验反馈。")
    plan,results=records()
    if question.startswith("因子证据"):
        if turn["operation"]!="explain":
            return notice("查询因子证据请使用「只解释」。")
        return notice(lookup(plan,results,question[len("因子证据"):].strip()))
    if turn["operation"]!="revise":
        return notice("约束生成需要选择「修改草稿」，当前未生成公式。")
    topics=[x[0] for x in fc.TOPICS]
    topic=question[len("约束生成"):].strip()
    if topic not in topics:
        return notice("仅支持独立新草稿，请输入「约束生成」加以下一个主题。"+"、".join(topics))
    i=topics.index(topic)
    # Use the frozen menu without sharing any reports, past returns or other turns.
    s=next(x for x in plan["slots"] if x["topic"]==i and x["arm"]=="none")
    previous={r["expression"] for r in results["attempts"] if r.get("expression")}
    for m in history:
        context=m.get("factorTurn") or {}
        if (m.get("role")=="assistant" and m.get("childRole")=="factor-iteration"
            and context.get("universe")=="hs300" and context.get("dataSource")=="csmar"):
            previous.add((m.get("costeer") or {}).get("expression",""))
    from .rag_fields import formula_key
    known={formula_key(x) for x in previous if isinstance(x,str)}-{None}
    choices={k:v for k,v in s["choices"].items() if not intent_note(i,v["terms"]) and v["expression"] not in previous
             and formula_key(v["expression"]) not in known and executable(v["terms"]) not in previous}
    if not choices:
        return notice("符合主题和窗口要求的预登记选项均已出现。本轮不重复生成。")
    menu=prompt_choices(i,choices)
    from .proposal_review import NO_FAILURE
    reviews={}
    for key,option in choices.items():
        check=challenge(i,option['terms'])
        reviews[key]=dict(
            history=f"归档及本会话未发现重复公式。此前有 {len(option['similar'])} 条同类提案，无法确认是否检验过同一假设。",
            failure=NO_FAILURE,
            change=f"检验{option['mechanism']}，使用 {option['terms'][0][1]} 日窗口。{check['test']}。{check['reject']}。")
    return dict(slot=dict(request=dict(task=s["request"]["task"],reports=[]),choices=choices),
                topic=i,menu=menu,method=method_note(plan,i),proposal_reviews=reviews,
                system="比较备选假设的交易机制、替代解释及对照检验。先判断能否区分替代解释，"
                "再选择与主题和期限一致且更容易证伪的假设。不能从回测结果倒推，也不按字母位置选择。"
                '只返回 JSON 对象，字段严格为“名称”、“窗口”、“对照对象”，名称与对照对象使用原文，'
                '窗口为该机制可选窗口中的一个整数。没有充分理由时只返回 {"放弃":true}。',
                plan=fingerprint(plan))


def answer(record,client,policy,stopped):
    from .costeer_development import validate
    if "answer" in record:
        return {"text":record["answer"]}
    policy.require("costeer_factor")
    if not client or stopped():
        return {"text":"本轮没有可用模型或已取消，未生成草稿。"}
    slot=record["slot"]
    if "menu" in record:
        if record["menu"]!=prompt_choices(record["topic"],slot["choices"]):
            raise ValueError("假设菜单与草稿不一致")
        prompt=json.dumps(dict(task=slot["request"]["task"],choices=semantic_choices(record["menu"])),ensure_ascii=False)
    else:
        prompt=fc.prompt(slot)
    raw=client.chat(record["system"],prompt)
    if stopped():
        return {"text":"已停止，未生成草稿。"}
    try:
        from .rag_trial_diagnostic import unwrap
        obj=json.loads(unwrap(raw),object_pairs_hook=unique_fields)
        if "menu" in record:
            code=select(record["menu"],obj)
        else:  # Replay earlier sealed two-character requests with their original schema.
            if not isinstance(obj,dict) or set(obj)!={"choice"}:
                raise ValueError
            code=obj["choice"]
        proposal=fc.resolve(slot,code)
        if proposal is None:
            return {"text":"模型未选择合适的假设，未生成草稿。"}
        fc.check(slot,code,json.dumps(proposal,ensure_ascii=False))
        option=slot["choices"][code[0]]
        expr=executable(option["terms"])
        validation=validate(expr,"csmar")
        if not validation["ok"]:
            raise ValueError
    except (ValueError,KeyError,TypeError):
        return {"text":"本轮选择不符合已登记的选项、方向或字段要求，未生成草稿。"}
    parts=["**研究假设 · "+option["mechanism"]+"**",option["hypothesis"].replace("日日收益","日收益率"),expr,fc.FALSIFIER]
    if "proposal_reviews" in record:
        from .proposal_review import review_text
        parts.insert(0,review_text(record["proposal_reviews"][code[0]]))
    extra={}
    if "menu" in record:
        review=challenge(record["topic"],option["terms"])
        parts.extend(["**待检验机制**　"+review["mechanism"],"**替代解释**　"+review["alternative"],
                      "**对照方案**　"+review["test"],"**增量判据**　"+review["reject"],
                      "本轮窗口由模型选择，所核对的摘录未直接验证这一方向和窗口。"])
        extra=dict(review=review,topic=record["topic"])
        note=record.get("method")
        if note:
            parts.append(f"**本地方法提示**　{note['note']}（{note['doc']} · {note['slot']} · {note['ref']}）。"
                         "该提示由程序另附，未参与模型选择。")
            extra["method"]=note
    text="\n\n".join([*parts,
        f"已对照归档提案和本会话草稿查重，前期同类提案 {len(option['similar'])} 条。仅完成方向与语法检查，未启动回测，模型未引用研报。"])
    return dict(text=text,costeer=dict(expression=expr,accepted=True,attempts=[],choice=code,
                                     plan=record["plan"],engine="registered-choice/v5" if extra else "registered-choice/v4",
                                     **extra))
