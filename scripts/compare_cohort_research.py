"""Check the predeclared five-arm stock experiment and write derived, read-only metrics."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from cohort_inputs import ROOT, sha
from certalpha.research_cohorts import DEVELOPMENT, VALIDATION, SEARCH, LATER, VERSIONS, FAMILIES, POLICY
from certalpha.research_cohorts.comparison import compare
from certalpha.research_cohorts.engine import verify, save, arm_name
from certalpha.research_cohorts.hypotheses import REASONS
from certalpha.research_cohorts.report import TITLES
from certalpha.search_evidence_journal import digest

STATUS = {"keep":"通过", "discard":"淘汰", "insufficient":"暂缓"}
ROUTES = {"rebuild":"反例重构", "guidance":"公司业绩预告", "filing":"财报披露后反应", "revision":"机构盈利预期修正"}


def read(path):
    return json.loads(path.read_bytes())


def payload(path):
    wrapped = read(path)
    if digest(wrapped["data"]) != wrapped["digest"]:
        raise ValueError("modified receipt " + str(path))
    return wrapped["data"]


def require(value, label):
    if not value:
        raise ValueError("inconsistent comparison " + label)


def check_plan(plan, cal, protocol, summary, study):
    require(plan["schema"] == "certalpha.cohort-plan/1", "schema")
    d, s, v = (plan[k] for k in ("development", "comparison", "validation"))
    require(d["groups"] == list(DEVELOPMENT) and d["dates"] == list(SEARCH)
            and d["keep_min_groups"] == POLICY["min_development_passes"], "training")
    require(v["groups"] == list(VALIDATION) and v["dates"] == list(SEARCH)
            and v["require_both"] is True and v["freeze_all_versions_and_seeds_before_access"] is True
            and v["secondary"] == dict(group=1, dates=list(LATER)), "held cohorts")
    require(s["groups"] == list(VERSIONS) and len(s["seeds"]) == 2 and s["families"] == list(FAMILIES), "arms")
    require(d["seed_memory"] not in s["seeds"] and cal["settings"] == dict(
        versions=d["memory_versions"], seeds=[d["seed_memory"]], families=s["families"],
        budget=s["budget"], development_only=True), "memory study")
    require(d["separate_budget"] == len(d["memory_versions"]) * len(s["families"]) * s["budget"], "memory size")
    require(protocol["settings"] == dict(versions=s["groups"], seeds=s["seeds"], budget=s["budget"],
        families=s["families"], development_only=False), "main study")
    require(protocol["binding"] == cal["binding"] and not cal["history"], "calibration scope")
    require(summary["slots"] == s["proposals"] == s["per_version"] * len(VERSIONS)
            and summary["slots"] * len(DEVELOPMENT) == s["development_scores"], "slots")
    require(not summary["admitted"] and not summary["model_requests"], "authority")
    prior = read(study/"validation_open.json")["prior_use"] if summary["opened"] else False
    return prior


def validate_receipt(path, binding, directories):
    result = payload(path)
    require(result["schema"] == "certalpha.cohort-repricing/1" and result["verified"] is True, "replay")
    require(digest(binding) == result["binding"] and len(result["runs"]) == len(directories), "replay scope")
    for rec, directory in zip(result["runs"], directories):
        require(directory.name == rec["run"], "replay directories")
        artifacts = {"development.jsonl","freeze.json","memory.json","summary.json"}
        if (directory/"validation_open.json").exists():
            artifacts.update(["validation.jsonl","validation_open.json"])
        require(rec["sha256"] == {name: sha(directory/name) for name in artifacts}, "replay checksums")
        n = len(read(directory/"freeze.json")["formulas"])
        saved = payload(directory/"summary.json")
        expected = {k:n for k in ("15","16","later")} if saved["opened"] else {}
        require(rec["checks"] == expected and rec["proposals"] == saved["slots"]
                and rec["development_rows"] == saved["slots"] * len(DEVELOPMENT), "replay completeness")
    return result


def match_legacy(path, old, inputs):
    data = payload(path)
    require(data["source"] == inputs and data["policy"] == POLICY, "legacy inputs")
    checks = read(old/"checks.json")
    frozen = read(old/"freeze.json")
    require(digest(frozen) == data["queue"] == checks["freeze"], "legacy freeze")
    require(set(frozen["queue"]) == set(data["results"]), "legacy roster")
    output = []
    for key, record in data["results"].items():
        for group in DEVELOPMENT:
            r = record["observations"][group-1]
            d = record["diagnoses"][group-1]
            gate, costs = r["gate"], r["costs"]
            require(group == d["bucket"] == r["bucket"], "legacy cohorts")
            if group != 1:
                other = checks["checks"][f"stock{group}"]["results"][key]["standard"]
                require(all(gate[name] == other[name] for name in ("reason","status")), "legacy gates")
                for metric in ("root_net_delta","child_ic","composite_child_ic"):
                    if metric in other:
                        require(math.isclose(gate[metric], other[metric], rel_tol=0, abs_tol=1e-13), "legacy rate")
            output.append(dict(formula=key, group=group, family=record["spec"]["family"],
                reason=gate["reason"], status=gate["status"], pairs=costs["pairs"],
                gross=costs.get("gross_bp"), fees=costs.get("extra_fees_bp"), net=costs.get("net_bp"),
                single_ic=gate.get("child_ic"), blend_ic=gate.get("composite_child_ic"),
                lower=costs.get("lower_bp"), upper=costs.get("upper_bp"),
                flags="、".join(REASONS[k] for k in d["flags"]), unstable=costs["unstable"],
                structure="structure" in d["flags"], style="style" in d["flags"], cost_crossing="fees" in d["flags"]))
    return output


def records(directory, kind):
    with (directory/"development.jsonl").open(encoding="utf8") as file:
        for line in file:
            row = json.loads(line)
            if row["kind"] == kind:
                yield row["payload"]


def audit_winners(summary, by_arm, checks):
    output = []
    for arm, items in by_arm.items():
        s = summary["arms"][arm]
        for t in items:
            cid = t["candidate_id"]
            if cid not in s["selected"]:
                continue
            idea = t["idea"]
            for sample, rows in checks.items():
                r = rows[cid]
                c = r["costs"]
                output.append(dict(arm=arm, id=cid, mechanism=idea["mechanism"], name=idea["name"],
                    window=idea["spec"]["window"], route=t["route"], identity=idea["identity"], sample=sample,
                    status=r["decision"]["status"], reason=r["decision"]["reason"], pairs=c["pairs"],
                    net_bp=c.get("net_bp"), lower_bp=c.get("lower_bp"), upper_bp=c.get("upper_bp"),
                    single_ic=r["gate"].get("child_ic"), blend_ic=r["gate"].get("composite_child_ic"),
                    pressure=r["stress"]["status"], both=cid in s["passed"], all_checks=cid in s["all_checks"]))
    return output


def clock_evidence(folder, binding, panels):
    receipt = payload(folder/"event_clock.json")
    require(receipt["verified"] is True and receipt["validation_access"] is False and
            receipt["inputs"] == digest(binding["inputs"]) and receipt["dates"] == list(SEARCH), "clock audit")
    require([r["coverage"] for r in receipt["groups"]] == panels, "event population")
    for name, key in receipt["sources"].items():
        if name != "scripts/audit_cohort_event_clock.py":
            require(key == binding["scorer"][name], "event source")
    data = receipt["groups"]
    for item in data:
        require(len(item["quarters"]) == 8 and all(set(q["cells"]) == set(receipt["compared_fields"])
                for q in item["quarters"]), "censored quarters")
        for k, v in item["pulses"].items():
            require(item["coverage"]["observations"][k] == v["stock_days"], "pulse count")
            if k != "filing":
                require(v["up"] + v["down"] + v["flat"] == v["stock_days"], "directional count")
    total = {k:sum(r["pulses"]["revision"][k] for r in data) for k in ("up","down","flat","stock_days")}
    overlap = {k:{key:sum(r["overlap"][k][key] for r in data) for key in ("common","union")}
               for k in data[0]["overlap"]}
    return dict(quarters=sum(len(r["quarters"]) for r in data), revision=total,
                overlap=overlap, receipt_sha=sha(folder/"event_clock.json"))


def csv_out(path, rows):
    if rows:
        with path.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def assemble(folder, old):
    plan = read(folder/"plan.json")
    development, study = (ROOT/plan["comparison"][key] for key in ("memory","directory"))
    cal, _, _, _ = verify(development)
    protocol, by_arm, summary, checks = verify(study)
    require(protocol["history"] == [read(development/"memory.json")], "prior memory")
    prior = check_plan(plan, cal, protocol, summary, study)
    rec = validate_receipt(folder/"repriced.json", protocol["binding"], [development,study])
    legacy = match_legacy(folder/"legacy_final.json", old, protocol["binding"]["inputs"])
    winners = audit_winners(summary, by_arm, checks)
    accounts = {r["arm"]:r["ledger"] for r in records(study,"SELECTION")}
    metrics = compare(summary, by_arm, checks)
    meta = dict(schema="certalpha.cohort-comparison/1", plan_sha=sha(folder/"plan.json"),
                source_sha=sha(Path(__file__)), calculator_sha=sha(ROOT/"certalpha/research_cohorts/comparison.py"),
                repricing_sha=sha(folder/"repriced.json"), legacy_sha=sha(folder/"legacy_final.json"),
                prior=prior, source=study.name, calibration=development.name,
                archive=dict(Counter(x["status"] for x in protocol["history"][0]["items"])),
                unique_formulas=len({r["idea"]["identity"] for entries in by_arm.values() for r in entries}),
                ledgers=accounts, panels=next(records(study,"COVERAGE"))["panels"], **metrics)
    meta["clock"] = clock_evidence(folder, protocol["binding"], meta["panels"])
    return plan, summary, meta, rec, legacy, winners


def fmt(value, places=2):
    return "—" if value is None else f"{value:.{places}f}"


def join(values):
    return " / ".join(map(str, values))

def render(plan, summary, result, receipt, legacy, winners):
    versions, comparisons = result["versions"], result["comparisons"]
    ref, end = versions[VERSIONS[0]], versions[VERSIONS[-1]]
    paired = comparisons[-1]
    seeds = result["seeds"]
    criterion = "达到" if paired["improved"] else "没有达到"
    first, last = VERSIONS[0].upper(), VERSIONS[-1].upper()
    lines = ["# V2.19 至 V2.23 跨股票样本对照", "",
        f"**{last} {criterion}预先约定的改善标准。** 每个种子各有 {paired['pairs'][0]['slots']} 个研究名额。"
        f"按种子 {join(seeds)} 的顺序，{first} 通过两个验证组的机制数为 {join(ref['counts'])}，"
        f"{last} 为 {join(end['counts'])}。要求两个配对种子都严格增加。",
        "",
        f"合并两个种子并去除相同的经济驱动和作用渠道后，{last} 有 {len(end['mechanisms'])} 种机制通过两个股票组。"
        f"其中 {len(set(end['mechanisms'])-set(ref['mechanisms']))} 种是 {first} 没有找到的，"
        f"{len(end['pressure'])} 种在两个股票组都通过相对家族根式的额外交易压力检验。"
        "压力检验单列，不改变事先冻结的主判定。", "",
        "## 版本与单位预算产出", "",
        "每个版本按四个因子家族、两个种子分别运行。各版本共享确定性计算缓存，各自独立分配名额。"
        "按配对种子比较发现数。冻结数量按候选记录计，末三列按版本合并种子并去重。", "",
        "| 版本 | 新增能力 | 预算 | 探索的机制数 | 冻结记录 | 双组通过 | 去重后 | 其中后段也通过 | 其中双组压力通过 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for v, stats in versions.items():
        proposed = [summary["arms"][arm_name(v,s)]["mechanisms"] for s in seeds]
        lines.append(f"| {v} | {TITLES[v]} | {stats['slots']} | {join(proposed)} | {stats['frozen']} | "
                     f"{join(stats['counts'])} | {len(stats['mechanisms'])} | {len(stats['joint'])} | {len(stats['pressure'])} |")
    lines += ["", "相邻版本逐项对照。更换提案按同家族同位置计数，新增公式按规范化表达式集合之差计数。", "",
        "| 对照 | 改变的路线数 | 更换的提案数 | 新增的公式数 | 双组通过变化 | 两种子均增加 |",
        "|---|---:|---:|---:|---:|---|"]
    for c in comparisons:
        cells = [join([p[field] for p in c["pairs"]]) for field in
                 ("changed_routes", "changed_positions", "added_formulas", "delta")]
        lines.append(f"| {c['reference']} → {c['target']} | " + " | ".join(cells) + (" | 是 |" if c["improved"] else " | 否 |"))
    lines += ["", "## V2.23 通过两组股票检验的公式", "",
        "同一公式在多个种子重复命中只展示一次。增量指与同家族五日根式配对的每轮净差值。"
        "区间采用四期区块、5,000 次重抽样，未作多重检验校正。", "",
        "| 名称 | 窗口 | 样本 | 配对期 | 净增量 bp | 95% 区间 bp | 单式 IC | 合成 IC | 额外压力 |",
        "|---|---:|---|---:|---:|---|---:|---:|---|"]
    seen = set()
    for r in winners:
        if not r["arm"].startswith("v2.23-") or not r["both"]:
            continue
        index = (r["identity"], r["sample"])
        if index in seen:
            continue
        seen.add(index)
        sample = "后段第 1 组" if r["sample"] == "later" else "第 " + r["sample"] + " 组"
        lines.append(f"| {r['name']} | {r['window']} | {sample} | {r['pairs']} | {fmt(r['net_bp'])} | "
                     f"[{fmt(r['lower_bp'])}, {fmt(r['upper_bp'])}] | {fmt(r['single_ic'],4)} | "
                     f"{fmt(r['blend_ic'],4)} | {STATUS[r['pressure']]} |")
    if seen:
        lines.extend(["", "若区间跨零，数据仍容许真实增量为负。通过研究筛选不能证明收益稳定。"])
    current = [r for r in legacy if r["group"] == 2]
    neg = [r for r in current if r["gross"] is not None and r["gross"] < 0]
    blend = [r for r in current if r["reason"]=="composite_ic_guard_failed" and r["net"] > 0 and r["blend_ic"] < 0]
    lines += ["", "## V2.19 复查既有反例", "",
        f"固定 V2.18 原有的 {len(current)} 个候选，用相同的底层数据和原判定程序复算。"
        f"第 2、3 组共 {2*len(current)} 个常规判定与原始记录一致，逐项比对状态、理由、净增量和可用 IC。"
        "这些旧候选单独用于复查。五版本对照从登记驱动重新出发。", "",
        "| 股票组 | 常规通过 | 淘汰 | 暂缓 | 结构提示 | 风格提示 | 费用越过门槛 | 统计不稳定 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group in DEVELOPMENT:
        rows = [r for r in legacy if r["group"] == group]
        tallies = [sum(r["status"] == state for r in rows) for state in STATUS]
        tallies.extend(sum(bool(r[k]) for r in rows) for k in ("structure","style","cost_crossing","unstable"))
        lines.append(f"| {group} | " + " | ".join(map(str,tallies)) + " |")
    lines += ["", f"第 2 组中 {len(neg)} 个候选扣费前就落后，{len(blend)} 个虽然有正净增量，但合成 IC 为负。"
        f"另有 {sum(r['status']=='insufficient' for r in current)} 个证据不足。"
        "第 1 组是结构比较的参照组。结构、风格、成本和不稳定提示可能并存，未触发也不能排除其作用。", "",
        "## V2.20 至 V2.23 的研究过程", "",
        "反例重构须同时换用另一驱动和另一作用渠道，并回到原先失败的股票组复检。"
        "每项研究假说接受三个开发组检验，常规筛选后仍须通过风格、持仓重合、简化对照等条件。", "",
        "| 版本和来源 | 名额 | 不同公式 | 组次 | 常规通过 | 完整通过 | 跨组通过 | 原反例恢复 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for v, stats in versions.items():
        for route, r in stats["routes"].items():
            lines.append(f"| {v} {ROUTES[route]} | {r['slots']} | {r['unique_formulas']} | {r['groups']} | "
                         f"{r['ordinary']} | {r['passed']} | {r['consensus']} | {r['restored'] if route=='rebuild' else '—'} |")
    def credit(v):
        return join([result["ledgers"][arm_name(v,s)]["explore"]["credit"] for s in seeds])
    mem = versions["v2.22"]
    counts = result["archive"]
    lines += ["",
        f"- V2.20 的重构在原失效组恢复 {versions['v2.20']['routes']['rebuild']['restored']} 次。"
        "版本整体差异也受直接探索顺序影响，不能自动归给重构。",
        f"- V2.21 将直接探索积分从 {credit('v2.20')} 改为 {credit('v2.21')}。"
        "开发组通过两个给 1 分，三个给 2 分，同一机制只奖励最佳窗口。保留各路线的固定机会。"
        "验证和后段结果都不参与分配。",
        f"- V2.22 加载独立校准实验的 {counts.get('refuted',0)} 条多组反证与 {counts.get('counterevidence',0)} 条正向记录。"
        f"筛查时阻止 {mem['memory_blocks']} 次已证伪提案，涉及 {mem['distinct_blocked']} 个不同公式，"
        f"其中同排名异公式 {mem['block_types'].get('same_development_ranks',0)} 次。"
        "拦截只节约回测名额，筛查与排序也消耗算力。",
        f"- V2.23 延续记忆规则，拦截 {end['memory_blocks']} 次。事件信号乘到原有驱动，没有可用事件时保留原驱动。"
        "故结果检验的是这组预设的交互方式。", ""]
    events = [v for k,v in end["routes"].items() if k != "rebuild"]
    issues = sum((Counter(v["deferred"]) for v in events), Counter())
    lines += ["### 三种事件来源", "",
        f"共 {sum(e['slots'] for e in events)} 条提案，{sum(e['supported'] for e in events)} 次组内检验达到事件覆盖下限。"
        f"{sum(e['ordinary'] for e in events)} 次达到常规门槛，{sum(e['reasons'].get('component',0) for e in events)} 次未胜过简化对照。"
        f"另有 {sum(issues.values())} 次因证据不足暂缓，其中仅期末持仓未能退出 {issues['unresolved_exit']} 次，"
        f"仅区间下界不够高 {issues['uncertain']} 次，两种情况并存 {issues['both']} 次，其他 {issues['other']} 次。"
        "每次组内检验只统计一次。暂缓本身不构成反证。", "",
        "| 开发组 | 合格股票日 | 行业可用 | 市值可用 | 预告 | 实际披露 | 可比预期（含持平） |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for panel in result["panels"]:
        obs = panel["observations"]
        lines.append(f"| {panel['bucket']} | {panel['eligible']} | " +
                     " | ".join(str(obs[k]) for k in ("sector","market_cap","guidance","filing","revision")) + " |")
    clock = result["clock"]
    rev = clock["revision"]
    lines += ["", "事件列按信号首日的合格股票日计，未把后续沿用日计成新事件。"
        "采用业绩预告公开日、实际披露日和报告日期与公告日期中较晚者的下一交易日。"
        "盈利预测按公司、机构和相同年度匹配，要求两次相隔 1 至 180 天。"
        f"按股票日汇总后，预期上调 {rev['up']} 次、下调 {rev['down']} 次、方向为零 {rev['flat']} 次。"
        "方向为零可能来自持平或不同机构相互抵消，不计入有效覆盖。", "",
        f"对三个开发组逐季截断，共 {clock['quarters']} 个组与季末组合。只保留截至当日之前已公开的数据，"
        "重新计算预告、实际披露、预期修正、行业及研报覆盖，逐格比对均相同。"
        "此项检查针对现有文件的时间处理，无法验证数据商历史版本是否事后修订。", "",
        "| 两个来源 | 同一股票日均有记录 | 至少一个来源有记录 | 交并比 |", "|---|---:|---:|---:|"]
    for key, rate in clock["overlap"].items():
        left, right = key.split("+")
        lines.append(f"| {ROUTES[left]}与{ROUTES[right]} | {rate['common']} | {rate['union']} | "
                     f"{100*rate['common']/max(1,rate['union']):.2f}% |")
    lines += ["", "交并比使用可观测事件日期，含方向为零的配对记录。不同日期出现的事件也可能传递相同信息，低重合不能证明信息独立。", "",
        "## 实验边界与可复核材料", "",
        f"1. CSMAR 历史开发面板，逐日应用成员与交易条件。2019 至 2020 年用证券代码模 17 的第 1、2、3 组开发。"
        "每个机制至少通过两组才有资格冻结。全部版本同时冻结后才使用同期第 15、16 组，另查 2022 年初至 2023 年 8 月 7 日的第 1 组。"
        "股票组互斥，宏观行情共享。后段仍属历史开发数据，不构成前向验证。",
        "2. 收盘排序，六十日趋势与候选各占一半，前 20 只等权。次日开盘买入，第五日收盘卖出。"
        "买卖成本各为 3、13 bp。买不到保留现金，退出状态缺失整轮不计。要求配对至少 40 轮、覆盖至少 80%、"
        "净增量至少 5 bp、单式及合成 RankIC 均为正且相对损失不超过 0.0025。",
        "3. 额外压力测试保留无法退出的持仓，按买卖各加 10 bp、次日与第二日开盘分别检验。"
        "重构和事件机制须逐一超过简化对照至少 5 bp，区间下界大于零且期末无未退出持仓。对家族根式的同类压力只用于诊断。",
        f"4. 校准单列 {plan['development']['separate_budget']} 个名额。正式实验 {summary['slots']} 个名额，"
        f"跨版本和种子合计 {result['unique_formulas']} 个不同规范化公式。重复评估不增加独立样本量。"
        "规则生成器未调用外部模型，没有正式入池或交易。",
        f"5. 从 {receipt['input_files']} 个输入文件复算，两次运行共 {sum(r['development_rows'] for r in receipt['runs'])} 条开发结果，"
        f"{sum(receipt['runs'][-1]['checks'].values())} 条冻结后结果全部一致。复算使用相同评分器，验证记录与计算可复现性。", "",
        "[预先登记](plan.json) · [版本配对数据](comparison.json) · [原队列复查](legacy.csv) · "
        "[冻结后的逐项复核](checks.csv) · [原始输入复算回执](repriced.json) · [事件时点核查](event_clock.json) · "
        "[离线交互工作台](workbench.html) · [工作台截图](workbench.png)", "",
        f"[正式提案](../{result['source']}/trials.csv) · [冻结名录](../{result['source']}/freeze.json) · "
        f"[校准记忆](../{result['calibration']}/memory.json) · [复现说明](../../docs/autoresearch_v219_v223.md)"]
    if result["prior"]:
        lines += ["", "该工作区此前已经打开过同一股票验证组。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path, help="plan and replay receipts")
    parser.add_argument("--legacy", type=Path, default=ROOT/"certalpha_runs/v218_sources_20261212")
    parser.add_argument("--verify", action="store_true", help="regenerate projections in memory and verify stored outputs")
    args = parser.parse_args()
    folder = args.folder
    data = assemble(folder, args.legacy)
    report = render(*data)
    metrics = data[2]
    expected = dict(data=metrics, digest=digest(metrics))
    if args.verify:
        require(read(folder/"comparison.json") == expected, "metrics")
        require((folder/"report.md").read_text(encoding="utf8") == report, "report")
        for name, rows in (("legacy.csv",data[4]), ("checks.csv",data[5])):
            with (folder/name).open(encoding="utf-8-sig", newline="") as f:
                values = list(csv.DictReader(f))
            require(values == [{k: str(v) if v is not None else "" for k,v in row.items()} for row in rows], name)
    else:
        names = ("comparison.json","legacy.csv","checks.csv","report.md")
        if any((folder/n).exists() for n in names):
            raise FileExistsError("projections exist, use --verify")
        save(folder/"comparison.json", expected)
        csv_out(folder/"legacy.csv",data[4])
        csv_out(folder/"checks.csv",data[5])
        with (folder/"report.md").open("x",encoding="utf8") as f:
            f.write(report)
    print(json.dumps(dict(verified=args.verify, legacy=len(data[4]), checks=len(data[5]),
                          paired=metrics["comparisons"][-1]),ensure_ascii=False))


if __name__ == "__main__":
    main()
