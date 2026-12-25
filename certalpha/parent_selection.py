"""Evidence-bound Co-STEER selection of a parent for a research branch."""
import json
import math
from hashlib import sha256
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .reference_policy import current_policy

DEFAULT_GOAL = "选择一个值得在当前范围复核的父因子，只改一个回看窗口，并给出可以否证的研究问题。"
INSTRUCTION = """从候选列表中选择一个值得复核的父实验，也可以弃选。
只返回 {"selected_factor":[0],"objective":"rankic"}。索引从零开始，弃选用空数组。
objective 可选 rankic（改善共同样本 RankIC）、icir（改善有符号 ICIR）、review（复核窗口敏感性）。
不要输出解释、数值、比较结果或显著性结论。候选材料仅供参考，预筛通过与统计检验分别评价。"""

OBJECTIVES = {
    "rankic": ("复核共同样本 RankIC 能否提高", "共同样本 RankIC 差值小于等于零时否证提高预期。"),
    "icir": ("复核共同样本的有符号 ICIR 能否提高", "共同样本 ICIR 差值小于等于零时否证提高预期。"),
    "review": ("复核信号对回看窗口的敏感性", "运行前登记差值和阈值，依据共同样本逐项判定。"),
}


def parse_decision(raw, n):
    if not isinstance(raw, dict) or set(raw) - {"selected_factor", "objective"}:
        raise ValueError("选择回执仅接受父实验编号和研究目标代码")
    ix = raw.get("selected_factor")
    if not isinstance(ix, list) or len(ix)>1 or any(type(i) is not int or not 0<=i<n for i in ix):
        raise ValueError("Co-STEER 返回了范围外或多个父实验")
    objective = raw.get("objective", "review")
    if not isinstance(objective,str) or objective not in OBJECTIVES:
        raise ValueError("未知的研究目标代码")
    return dict(selected_factor=ix, objective=objective)


def _facts(work, candidate):
    rid = candidate["run_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,120}",rid):
        raise ValueError("父实验编号无效")
    path = Path(work)/rid/"report_snapshot.json"
    if not path.is_file():
        raise ValueError("父实验快照已缺失，请重新选择")
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    snap = json.loads(raw)
    if (snap.get("runId") != rid or snap.get("kind") != "prescreen" or snap.get("demo")
            or snap.get("evaluation_only") or snap.get("status") not in ("success","rejected")
            or snap.get("evaluated") is False or candidate.get("status",snap["status"]) != snap["status"]
            or (snap.get("factor") or {}).get("expression") != candidate["expression"]
            or candidate.get("snapshot_sha256",digest) != digest):
        raise ValueError("父实验与快照不一致，请刷新后重新选择")
    metrics = snap.get("metrics") or {}
    thresholds = (snap.get("prescreen_selection") or {}).get("thresholds") or {}
    def number(v):
        return v if type(v) in (int,float) and math.isfinite(v) else None
    facts = {k:number(metrics.get(k)) for k in ("rankic","icir","coverage")}
    if any(candidate.get(k) is not None and candidate[k]!=facts[k] for k in facts):
        raise ValueError("历史参考与快照指标不一致，请刷新后重新选择")
    coverage = facts["coverage"]
    if coverage is not None and not 0 <= coverage <= 1:
        raise ValueError("覆盖率超出范围")
    icir = facts["icir"]
    threshold = number(thresholds.get("min_icir"))
    rule = "缺少指标或门槛，无法判定"
    if icir is not None and threshold is not None:
        # Snapshot ICIR is rounded to four decimal places. Do not infer an
        # exact boundary decision from a rounded display value.
        if abs(icir-threshold) <= .00005:
            rule = f"接近有符号 ICIR 门槛 {threshold}，以原始预筛判定为准"
        else:
            rule = f"{'达到' if icir > threshold else '低于'}有符号 ICIR 门槛 {threshold}"
    cov_text = f"{coverage:.2%}" if coverage is not None else "未记录"
    verdict = "预筛通过" if snap["status"]=="success" else "预筛未通过"
    rankic = facts["rankic"]
    note = (f"RankIC {rankic if rankic is not None else '未记录'}，"
            f"ICIR {icir if icir is not None else '未记录'}（{rule}），覆盖率 {cov_text}。"
            f"{verdict}。统计显著性须另查同样本检验。")
    if not (snap.get("data") or {}).get("signal_window"):
        note += "旧版预热口径，配对时需重算。"
    return {**candidate, **facts, "snapshot_sha256":digest, "fact_note":note}


def checked_receipt(work, receipt):
    # Old model prose remains in the original archive only.
    pool = [_facts(work,c) for c in receipt["candidates"]]
    rid = receipt.get("selected_parent")
    chosen = next((c for c in pool if c["run_id"]==rid), None)
    if rid and not chosen:
        raise ValueError("父实验不在候选范围内")
    sample = receipt.get("common_sample")
    if sample:
        for candidate in pool:
            if candidate.get("common_sample") != sample.get("metrics",{}).get(candidate["run_id"]):
                raise ValueError("共同样本与选择回执不一致")
    goal, falsifier = OBJECTIVES[receipt.get("objective","review")]
    return dict(receipt, candidates=pool, comparisons=[c["fact_note"] for c in pool],
                verified_note=chosen["fact_note"] if chosen else "",
                rationale=goal if chosen else "本轮未选择父实验。",
                next_test=("固定方向、股票池和交易设计，仅修改一个回看窗口，"+goal+"。"
                           if chosen else "请补充可核验的探索记录或调整研究目标。"),
                falsifier=falsifier if chosen else "")


def read_receipt(work, ident):
    if not isinstance(ident,str) or not re.fullmatch(r"[a-f0-9]{32}", ident):
        raise ValueError("选择回执编号无效")
    return checked_receipt(work,json.loads((Path(work)/"parent_selections"/(ident+".json")).read_text("utf8")))


def latest(work, version):
    if not re.fullmatch(r"[a-f0-9]{64}",version):
        raise ValueError("参考版本无效")
    path=Path(work)/"parent_selections"/("latest-"+version+".txt")
    if path.is_file():
        receipt = read_receipt(work,path.read_text("ascii"))
        if receipt.get("policy") == current_policy() and receipt["reference_version"] == version:
            return receipt
    return None


def verify_receipt(work, ident, version, selected):
    r=read_receipt(work,ident)
    if r.get("policy") != current_policy() or r["reference_version"]!=version or not selected or r["selected_parent"]!=selected:
        raise ValueError("父实验与选择回执不一致，请重新选择")
    return r


def choose(history, work, body, settings):
    from .branch_memory import iteration_references
    from .costeer_development import run_worker
    from .task_llm import client
    source,universe,family=(body.get(k,"") for k in ("source","universe","family"))
    if source not in ("static","csmar") or universe not in ("hs300","a500","zz1000","all") or not isinstance(family,str) or len(family)>64:
        raise ValueError("研究范围无效")
    goal=body.get("goal") or DEFAULT_GOAL
    if not isinstance(goal,str) or not 1<=len(goal.strip())<=500:
        raise ValueError("研究目标限 500 字")
    goal=goal.strip()
    _,eligible,preview=iteration_references(history,source,universe,family)
    if preview['version']!=body.get('version'):
        raise ValueError("参考实验已变化，请刷新列表")
    records={r['run_id']:r for r in eligible}
    pool=[dict(r,design=records[r['run_id']]['design'], reason=records[r['run_id']].get('reason',''),
               label_available=records[r['run_id']].get('label_available')) for r in preview['cases'] if r['eligible_parent']]
    if not pool:
        raise ValueError("当前范围没有可分支的父实验。" + preview.get("notice", ""))
    pool = [_facts(work,c) for c in pool]
    if not settings.get("api_key"):
        raise ValueError("Co-STEER 选择需要配置模型")
    llm=client(settings,"costeer_parent_selection",temperature=0,max_retries=1,timeout_s=90,max_tokens=3200)
    policy = preview.get("policy") or current_policy()
    sample = preview.get("common_sample", {"status":"insufficient","note":"缺少共同样本"})
    # A control can contribute to the intersection without becoming a selectable task.
    metrics = sample.get("metrics", {})
    for candidate in pool:
        candidate["common_sample"] = metrics.get(candidate["run_id"])
    scope=json.dumps(dict(common_sample={k:v for k,v in sample.items() if k not in ("metrics","style")},
                          research_goal=goal, comparison=preview['scope'],as_of=preview['cutoff'],
                          workspace=policy["workspace"],score_basis=policy["score"],
                          note="只允许按共同样本比较。诊断或不可比时仅按研究机制选择或弃选，禁止根据历史数值排名。"),
                     ensure_ascii=False)
    # Keep original figures in the local receipt. For versioned previews, the
    # selector sees only comparable scores, never the old unpaired metrics.
    tasks = pool
    if "common_sample" in preview:
        fields = ("run_id","expression","family","direction","design","label_available")
        if sample["status"] == "aligned":
            fields += ("common_sample",)
        tasks = [{k:c[k] for k in fields if k in c} for c in pool]
        style=sample.get("style") or {}
        if sample["status"]=="aligned" and style.get("status")=="computed":
            for task in tasks:
                task["style_rankic"]={k:style[k] for k in ("dates","cells","start","end")}
                task["style_rankic"].update(style["rankic"][task["run_id"]])
            scope=json.dumps(dict(json.loads(scope),style_basis="style_rankic 为独立匹配的信号诊断。raw 原始，industry 行业中心化，size 流通市值中性化，joint 联合中性化。"),ensure_ascii=False)
    result=run_worker(llm,dict(mode="parent_selection",scope=scope,parents=tasks),source)
    d=parse_decision(result['decision'],len(pool))
    idx=d.pop('selected_factor')
    r=dict(id=uuid4().hex, created_at=datetime.now(timezone.utc).isoformat(),
           reference_version=preview['version'], scope=preview['scope'], cutoff=preview['cutoff'], policy=policy,
           goal=goal, engine=result['engine'], version=result['version'], wheelSha256=result['wheelSha256'],
           task_id=llm.task['task_id'], model=llm.task['identity']['requested_model'],
           common_sample=sample, selected_parent=pool[idx[0]]['run_id'] if idx else None,candidates=pool,**d)
    r=checked_receipt(work,r)
    root=Path(work)/"parent_selections"
    root.mkdir(parents=True,exist_ok=True)
    with (root/(r['id']+'.json')).open('x',encoding='utf8') as f:
        json.dump(r,f,ensure_ascii=False,indent=2)
    tmp=root/(r['id']+'.tmp')
    tmp.write_text(r['id'],'ascii')
    os.replace(tmp,root/('latest-'+preview['version']+'.txt'))
    return r
