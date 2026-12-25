"""Human-readable and machine-readable projections of verified cohort journals."""
import csv
from collections import Counter
from . import DEVELOPMENT,VALIDATION,POLICY
from .engine import screened
from .hypotheses import REASONS,EVENTS

TITLES={"v2.19":"分组诊断","v2.20":"反例重构","v2.21":"一致性奖励",
        "v2.22":"跨实验记忆","v2.23":"三类事件扩展"}


def success(checks,cid):
    return all(checks[str(b)][cid]["decision"]["status"]=="keep" for b in VALIDATION)


def summarize(protocol,by_arm,frozen,checks):
    items={}
    for arm,trials in by_arm.items():
        selected=frozen["selected"][arm]
        new=[t for t in trials if t["trigger"]]
        recovered=[t for t in new if screened(t)["recovered"]]
        matched=[t["candidate_id"] for t in new if t["consensus"]=="keep"]
        blocks=[q for t in trials for q in t["rejected"]]
        flags=Counter(f for t in trials for r in t["rows"] if r["decision"]["status"]!="keep"
                      for f in r["diagnosis"]["flags"])
        hits=None if protocol["settings"]["development_only"] else [
            cid for cid in selected if success(checks,cid)]
        history=None if hits is None else [cid for cid in selected
                           if checks["later"][cid]["decision"]["status"]=="keep"]
        routes=Counter(t["route"] for t in trials)
        items[arm]=dict(slots=len(trials),development_checks=len(DEVELOPMENT)*len(trials),
              mechanisms=len({t["idea"]["mechanism"] for t in trials}),routes=dict(routes),
              initial=sum(t["rows"][0]["decision"]["status"]=="keep" for t in trials),
              consensus=sum(t["consensus"]=="keep" for t in trials),selected=selected,
              coverage_pending=sum(t["consensus"]=="insufficient" for t in trials),
              rebuilt=len(new),recovered=len(recovered),rebuilt_consistent=len(matched),
              causes=dict(flags),skipped=dict(Counter(q["match"] for q in blocks)),
              memory_blocks=sum(q["match"]!="within_arm_rank_duplicate" for q in blocks),
              event_counts=dict(Counter(t["idea"]["spec"]["channel"] for t in trials
                                        if t["idea"]["spec"]["channel"] in EVENTS)),
              event_consistent=sum(t["route"]=="event" and t["consensus"]=="keep" for t in trials),
              passed=hits,history=history,per100=None if hits is None else len(hits)*100/len(trials),
              all_checks=None if hits is None else [c for c in hits if c in history])
    return dict(schema=POLICY["schema"],arms=items,settings=protocol["settings"],memory=protocol["memory"],
                opened=bool(checks),generator="rules",model_requests=0,
                slots=sum(x["slots"] for x in items.values()),admitted=False)


def write(directory,summary,by_arm,checks):
    settings=summary["settings"]
    lines=["# 跨股票自主研究","",
      f"本次共 {summary['slots']} 次提案，每次覆盖三个开发股票组。运行使用本地规则，模型请求为零。"
      "以下均为历史开发实验，无正式入池或交易授权。","",
      "2019 至 2020 年按证券代码模 17 分组，逐日应用成员与可交易条件。第 1、2、3 组只用于开发，"
      "至少两组通过后，每个机制冻结一个代表。第 15、16 组在冻结后单独检验，须同时通过。"
      "另查第 1 组 2022 年 1 月至 2023 年 8 月 7 日的历史表现。","",
      "每组与五日家族根式比较，合成中六十日趋势占一半。收盘排序，前二十只等权，次日开盘买入，第五日收盘卖出。"
      "常规买卖各收 3 和 13 bp，买入失败留现金，退出不可确认时整期不计。"
      "至少 40 个共同周期及 80% 覆盖，净增量至少 5 bp。单式与合成 RankIC 均须为正且相对损失不超过 0.0025。","",
      "候选须通过共同风格残差检查与持仓近邻过滤。重构及事件组合还须在加费至 13 和 23 bp、"
      "次日及第二日开盘两种交易情形中，超过指定简化解释至少 5 bp，四期区块自助法的 95% 下界须为正，且期末已退出。"
      "相对根式的附加交易压力用于诊断，独立记录。","",
      "| 组别 | 预算 | 机制 | 第 1 组通过 | 两组以上通过 | 冻结 | 两个验证组均通过 | 后段通过 | 每百次双组发现 |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def num(x):
        return "未打开" if x is None else str(len(x))
    for k,r in summary["arms"].items():
        rate="—" if r["per100"] is None else f"{r['per100']:.2f}"
        lines.append(f"| {k} | {r['slots']} | {r['mechanisms']} | {r['initial']} | {r['consensus']} | "
                     f"{len(r['selected'])} | {num(r['passed'])} | {num(r['history'])} | {rate} |")
    if settings["development_only"] or not summary["opened"]:
        lines.extend(["","本次没有加载独立验证数据。"])
    lines.extend(["","## 反例、预算与记忆","",
                  "| 组别 | 原始探索 | 重构 | 恢复原失效组 | 重构后跨组通过 | 记忆拦截 | 事件提案 | 事件跨组通过 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for k,r in summary["arms"].items():
        lines.append(f"| {k} | {r['routes'].get('explore',0)} | {r['rebuilt']} | {r['recovered']} | "
                     f"{r['rebuilt_consistent']} | {r['memory_blocks']} | {sum(r['event_counts'].values())} | {r['event_consistent']} |")
    lines.extend(["","## 解释边界","",
        "结构诊断比较行业、市值、成交金额及研报覆盖的构成差异和组内秩相关。分布差异至少 5%，原始 IC 落差至少 0.0025，"
        "去掉组间差异后落差至少减半才提示结构依赖。费用侵蚀要求相同可配对日期上从达标降至不达标。"
        "跨半段反号或区间跨越 5 bp 标为统计不稳定。诊断可并存，不能单凭相关性认定因果。","",
        "重构更换经济驱动并检验新的作用渠道。恢复指重构候选在原失效股票组通过，不能替代双组验证。"
        "同一机制不同窗口不重复计入冻结名单。记忆拦截在计算开发期收益前进行，不扣提案名额，另计筛查次数。"
        "比较组可共享相同信号的计算缓存，提案和诊断记录逐组独立。","",
        "事件来自公司业绩预告、实际财报披露日和分析师年度每股收益修正。按公开日期后首个交易日使用，"
        "预测修正要求机构和预测年度一致。事件未激活时保留基础驱动，无足够事件覆盖时暂缓。","",
        "同一股票组内多次提案和重复种子不构成独立重复试验。结果用于开发诊断，不代表未来表现。","",
        "[候选明细](trials.csv) · [冻结名单](freeze.json) · [失败记忆](memory.json) · [开发记录](development.jsonl)"])
    if summary["opened"]:
        lines.append("[独立验证记录](validation.jsonl)")
    with (directory/"report.md").open("x",encoding="utf8") as f:
        f.write("\n".join(lines)+"\n")
    with (directory/"trials.csv").open("x",encoding="utf-8-sig",newline="") as f:
        out=csv.writer(f)
        out.writerow(["arm","candidate","family","name","mechanism","window","route","trigger","cause","challenged_group",
                      "recovered","memory_skips","group1","group2","group3","consensus","frozen","stock15","stock16","later"])
        for key,trials in by_arm.items():
            for t in trials:
                cid=t["candidate_id"]
                h=t["idea"]
                trigger=t["trigger"] or {}
                out.writerow([key,cid,h["family"],h["name"],h["mechanism"],h["spec"]["window"],t["route"],
                              trigger.get("source"),REASONS.get(trigger.get("cause")),trigger.get("stock_group"),
                              (screened(t) or {}).get("recovered"),sum(r["match"]!="within_arm_rank_duplicate" for r in t["rejected"]),
                              *(r["decision"]["reason"] for r in t["rows"]),t["consensus"],
                              cid in summary["arms"][key]["selected"],
                              *(checks.get(k,{}).get(cid,{}).get("decision",{}).get("reason") for k in ("15","16","later"))])
