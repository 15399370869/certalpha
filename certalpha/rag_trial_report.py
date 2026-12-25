"""Evaluate sealed local calls only. python -m certalpha.rag_trial_report"""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .rag_trial import ROOT, ARMS, TASKS, design, rc, fingerprint, save
from . import comparison_diversity as diversity
from . import comparison_style_horizon as style
from .expression_close_ledger import simulate

NAMES = dict(none="无研报", fusion="第一期", discovery="第二期")


def read_calls(root):
    plan = rc.read(root/"plan.json")
    if plan != design():
        raise ValueError("原始输入或协议变化")
    seal = rc.read(root/"calls_seal.json")
    expected = {s["id"]+suffix for s in plan["slots"] for suffix in (".json",".reserved")}
    calls = root/"calls"
    if set(seal) != expected or seal != {p.name:rc.digest(p) for p in calls.iterdir()}:
        raise ValueError("调用记录数量或指纹不符")
    rows = []
    for slot in plan["slots"]:
        path = calls/slot["id"]
        if rc.read(path.with_suffix(".reserved")) != dict(plan=fingerprint(plan),slot=fingerprint(slot)):
            raise ValueError("预算与计划未绑定")
        row = rc.read(path.with_suffix(".json"))
        if row["model"] != plan["model"] or row["id"] != slot["id"]:
            raise ValueError("返回模型或编号不符")
        rows.append(inspect(slot,row))
    return plan, rows


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def inspect(slot, row):
    out = dict(id=row["id"], arm=slot["arm"], stage=row["stage"], tokens=row["usage"]["total_tokens"],
               formula=None, direction_ok=None, refs=None, invalid_refs=None, contract=False)
    if row["stage"] != "response":
        return out
    try:
        obj = json.loads(row["response"],object_pairs_hook=unique_fields)
        if not isinstance(obj,dict):
            raise ValueError
    except (TypeError, ValueError, RecursionError):
        return dict(out,stage="json")
    refs = obj.get("refs")
    if type(refs) is list and all(type(x) is str for x in refs):
        allowed = {doc["id"] for doc in slot["request"]["reports"]}
        out["refs"] = refs
        out["invalid_refs"] = [r for r in refs if r not in allowed]
    try:
        terms = rc.valid(obj)
        if not all(type(t) is list for t in terms):
            raise ValueError
        key = diversity.formula(terms)
        if not any(n for _,_,n,_ in key):
            raise ValueError
    except (KeyError, ValueError, TypeError):
        return dict(out,stage="formula")
    expected = ["高" if d * (1 if a=="momentum" else -1)>0 else "低" for a,_,d in terms]
    out.update(stage="eligible", terms=terms, key=key, direction_ok=obj.get("predictions")==expected,
               hypothesis=obj["hypothesis"], falsifier=obj.get("falsifier"))
    out["contract"] = bool(set(obj)=={"hypothesis","terms","predictions","refs","falsifier"}
        and type(out["falsifier"]) is str and out["falsifier"].strip() and out["direction_ok"]
        and out["invalid_refs"]==[] and len(set(refs))==len(refs))
    return out


def average(values):
    available = [v for v in values if v is not None and np.isfinite(v)]
    return float(mean(available)) if available else None


def evaluate(rows):
    market = rc.Market(rc.OUT)
    cfg = rc.PROTOCOL
    close = market.close.loc["2023"]
    days = close.index
    dates = days[::cfg["rebalance_days"]]
    size, industry, files = style.exposures(dates,close.columns,rc.ROOT/"data_csmar")
    labels, _ = style.labels(market,days,dates)
    forward = labels[5][0]
    cache, details, signals, picks, weights = {}, {}, {}, {}, {}
    for row in rows:
        if row["stage"]!="eligible":
            continue
        key = row["key"]
        if key not in cache:
            fid = f"F{len(cache)+1:02}"
            score = rc.score_for(market,row["terms"]).loc[days]
            sample = score.loc[dates]
            if not (sample.nunique(axis=1)>1).all() or sample.count(axis=1).min()<cfg["top_n"]:
                cache[key] = None
            else:
                cache[key] = fid
                daily,_,journal = simulate(close,score,cfg,buy_ok=market.buy.loc[days],sell_ok=market.sell.loc[days])
                signals[fid] = sample
                picks[fid] = {s["date"]:list(s["scores"]) for s in journal["signals"]}
                weights[fid] = diversity.closing_weights(daily,journal,close.columns)
                observations = []
                for day, values in sample.iterrows():
                    valid = values.notna()
                    x, g = size.loc[day],industry.loc[day]
                    common = valid & x.notna() & g.notna()
                    y = values[common]
                    if len(y)<cfg["top_n"]:
                        raise ValueError("中性化有效截面不足")
                    neutral = style.residual(y,x[common],g[common])
                    ret = forward.loc[day].reindex(y.index).dropna()
                    def ic(v):
                        z=v.loc[ret.index]
                        if len(z)<2 or z.nunique()<2 or ret.nunique()<2:
                            return None
                        return float(z.rank().corr(ret.rank()))
                    observations.append(dict(date=str(day.date()), raw=ic(y),neutral=ic(neutral),
                                             labels=len(ret), eligible=int(valid.sum()),common=len(y)))
                paired = [o for o in observations if o["raw"] is not None and o["neutral"] is not None]
                details[fid] = dict(key=key, net=daily[-1]["net_return"], rankic=average(o["raw"] for o in paired),
                    neutral=average(o["neutral"] for o in paired),days=len(paired),daily=observations)
        row["formula"] = cache[key]
        row["stage"] = "evaluated" if cache[key] else "flat_or_insufficient"
    pairs, distances = {}, {}
    for a,b in combinations(sorted(signals),2):
        pair = diversity.pair_signals(signals[a],signals[b],picks[a],picks[b],cfg["top_n"])
        dist = float(np.abs(weights[a]-weights[b]).sum(axis=1).mean()/2)
        distances[a,b] = dist
        pairs[a+"/"+b] = dict(pair,closing_distance=dist)
    return details,pairs,distances,files


def summary(rows,distances,cutoff):
    result = {}
    for arm in ARMS:
        part = [row for row in rows if row["arm"]==arm]
        if len(part)!=len(TASKS):
            raise ValueError("禁止更换分母")
        ids = [r["formula"] for r in part if r["formula"]]
        eligible = [r for r in part if r["direction_ok"] is not None]
        tokens = sum(r["tokens"] for r in part)
        unique = len(set(ids))
        result[arm] = dict(attempts=len(part),backtested=len(ids),distinct=unique,
            stages=dict(Counter(r["stage"] for r in part)),contracts=sum(r["contract"] for r in part),
            direction=sum(r["direction_ok"] for r in eligible),checked=len(eligible),
            refs=sum(len(r["refs"] or []) for r in part),invalid=sum(len(r["invalid_refs"] or []) for r in part),
            repeated=1-unique/len(ids) if ids else None,
            separated=diversity.representatives(ids,distances,cutoff),
            tokens=tokens,tokens_per_distinct=tokens/unique if unique else None)
    return result


def ratio(n,d):
    return f"{n}/{d}" if d else "无可评项"


def fmt(x):
    return "—" if x is None else f"{x:.4f}"


def report(data):
    lines = ["# 本地模型研报检索三组开发对照","",
        "Qwen3-0.6B 在本地以贪心解码一次生成 12 个候选槽位。每组使用相同的四个问题，关闭历史反馈，零重试。无效项不补抽。数据为历史沪深 300，评价年度 2023。仅用于开发诊断。",
        "", "|组别|尝试|可回测|独特公式|重复率|不同持仓|完整合同|方向一致/可检|无效编号/引用|每个独特公式消耗 token|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,s in data["summary"].items():
        cost = s["tokens_per_distinct"]
        dup = s["repeated"]
        lines.append("|"+"|".join(map(str,[NAMES[arm],s["attempts"],s["backtested"],s["distinct"],
            f"{dup:.1%}" if dup is not None else "—",len(s["separated"]),s["contracts"],
            ratio(s["direction"],s["checked"]),ratio(s["invalid"],s["refs"]),round(cost) if cost else "—"]))+"|")
    lines += ["","完整合同另查方向、失效条件和本次编号。编号可追溯不等于原文支持结论。方向一致只检验结构化预测与公式符号。未独立评审中文机理及失败机制重复率。成本口径为整组输入输出 token 总数除以组内独特可回测公式数。","",
              "## 配对输入和结果","","|问题|两种检索输入相同|无研报|第一期|第二期|","|---|---|---|---|---|"]
    for i,q in enumerate(TASKS,1):
        group = [next(r for r in data["attempts"] if r["id"]==f"{a}-{i}") for a in ARMS]
        lines.append("|"+"|".join([q,"是" if data["identical"][i-1] else "否"]+
            [r["formula"] or r["stage"] for r in group])+"|")
    lines += ["","## 公式与已到期标签","","|编号|等权有向项（分子/分母）|原始 RankIC|双中性 RankIC|共同日期|原始成本后收益|",
              "|---|---|---:|---:|---:|---:|"]
    for fid,item in data["formulas"].items():
        text = " + ".join(f"{n}/{d} × {a}({w})" for a,w,n,d in item["key"])
        lines.append(f"|{fid}|{text}|{fmt(item['rankic'])}|{fmt(item['neutral'])}|{item['days']}|{item['net']:.2%}|")
    lines += ["","## 两两差异","","|组合|排序相关性|前30名重合度|实际持仓距离|","|---|---:|---:|---:|"]
    for pair,s in data["pairs"].items():
        lines.append(f"|{pair}|{fmt(s['mean_spearman'])}|{fmt(s['mean_overlap'])}|{fmt(s['closing_distance'])}|")
    lines += ["","## 解释边界","",
        "固定 5 类特征与 4 个窗口，沿用原实验带符号的等权排名合并规则。持仓距离为含现金的日终权重差绝对值之和的一半再按日平均，不同持仓数为距离均至少 20% 的最大子集。",
        "2023 年每 5 个交易日选 30 只，下一交易日收盘成交，佣金双边各 3 基点，卖出印花税 5 基点，无滑点和冲击。RankIC 使用下一日收盘至再过 5 个交易日收盘、具备成交条件且已到期的毛收益。原始和双中性使用一致的流通市值与历史行业完整样本。",
        "原件发布日期早于 2021-12-31，未证明当时已入本库。每题每组一次，不据此判断方法优劣或未来收益。未打开封存期。"]
    return "\n".join(lines)+"\n"


def main():
    plan, rows = read_calls(ROOT)
    details,pairs,distances,files = evaluate(rows)
    inputs = {r["id"]:r["request"] for r in plan["slots"]}
    data = dict(summary=summary(rows,distances,plan["distance"]),attempts=rows,
        identical=[inputs[f"fusion-{i}"]==inputs[f"discovery-{i}"] for i in range(1,len(TASKS)+1)],
        formulas=details,pairs=pairs,style_hashes=files,plan=fingerprint(plan),
        seal=rc.digest(ROOT/"calls_seal.json"),code={p.name:rc.digest(p) for p in map(Path,(
            __file__,style.__file__,diversity.__file__))})
    text = report(data)
    save(ROOT/"results.json",data)
    with (ROOT/"report.md").open("x",encoding="utf8") as f:
        f.write(text)
    print(text[:900])


if __name__ == "__main__":
    main()
