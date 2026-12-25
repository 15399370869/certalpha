"""Local development-only CertAlpha V2 runner and evidence verification."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.autoresearch_benchmark import run, verify
from certalpha.factor_diagnostics import Period, BUY, SELL, H, K, HORIZONS
from certalpha.factor_repair import FAMILIES
from run_bounded_factor_research import inputs, sha, load, P, PROTOCOL


def period(dates, bucket=0):
    start, end = dates
    warmup = str((pd.Timestamp(start) - pd.Timedelta(days=120)).date())
    return Period(load(warmup, end, bucket=bucket), start, end)


def active_model(out, expected=None, governor=None, *, selected=None):
    from certalpha.provider_credentials import load_provider_key
    from certalpha.task_llm import client, freeze, model_id
    from certalpha.search_evidence_journal import digest
    providers = json.loads((ROOT / "certalpha_runs/workspace/providers.json").read_text("utf8"))
    active = [(k, v) for k, v in providers.items() if v.get("active")]
    if len(active) != 1:
        raise ValueError("expected one configured active model")
    name, p = active[0]
    requested = model_id(selected) or p["model"]
    if expected and digest([name, requested, p["base_url"]]) != expected:
        raise ValueError("active model changed")
    key = load_provider_key(name, p["base_url"])
    if not key:
        raise ValueError("missing model credential")
    settings = dict(provider=name, model=requested, endpoint=p["base_url"], api_key=key)

    class Campaign:
        task = freeze(settings)

        def for_candidate(self, candidate):
            return client(dict(settings, _receipt=candidate), "autoresearch_v2", task=self.task,
                          audit_dir=out / "llm_audit", max_retries=1, temperature=0,
                          max_tokens=2048, timeout_s=90, request_governor=governor)
    return Campaign()


def report(out, result):
    p = result["protocol"]
    selection = ("仅按单因子排名选股" if p.get("contract_version") == "v2.13"
                 else "趋势与候选各占一半")
    lines = ["# 自主因子研究记录", "",
             "本次使用" + ("离线规则提案。" if p["generator"] == "rules" else "工作台模型提案。"),
             f"每个任务预算 {p['budget']} 次。{' 至 '.join(p['search'])} 探索，{' 至 '.join(result['audit'])} 历史复核。",
             f"协议 {p.get('contract_version', 'v2')}，股票池 {p['source']['universe']}。",
             f"CSMAR 按证券代码模 17 取样，逐日应用成员条件。{selection}，"
             "前 20 只等权，次日开盘到第五日收盘，买卖费用分别为 3 和 13 个基点。",
             "买不到的份额留现金，退出不可确认时整期不参与配对，可能存在选择偏差。",
             "复核区间过去已用于研究。结果只用于开发诊断，没有独立前向验证或入池授权。", "",
             "| 组别 | 尝试 | 失败 | 搜索期保留 | 历史复核通过任务 |",
             "|---|---:|---:|---:|---:|"]
    if p.get("contract_version") == "v2.13":
        lines.insert(5,"保留、父式更新及复核只使用单因子 Top20 和单式 RankIC。组合与 Top50 在冻结后另评。")
    for arm, r in result["arms"].items():
        lines.append(f"| {arm} | {r['attempts']} | {r['failed']} | {r['kept']} | "
                     f"{r['historical_passes']} / {r['tasks']} |")
    if p.get("stop_policy"):
        from certalpha.iteration_stop import LABELS
        lines.extend(["", "## 分支预算与停止依据", "",
                      "| 分支 | 已用 | 未用 | 停止依据 | 选定版本 |",
                      "|---|---:|---:|---|---|"])
        for row in result["rows"]:
            lines.append(f"| {row['task']} | {row['spent']} | {p['budget']-row['spent']} | "
                         f"{LABELS[row['stop']]} | {row['candidate_id']} |")
    if p.get("contract_version") in ("v2.9","v2.10","v2.11","v2.12","v2.14","v2.15","v2.16","v2.17","v2.18"):
        y=verify(out)["productivity"]
        if "diversity" in y:
            stats=y["diversity"]
            lines[3]=lines[3].replace("每个任务预算","每个任务平均预算")
            lines.extend(["","## 开发期持仓相似性","",
                f"按各共同调仓日目标 Top20 的平均重合度，{stats['close']} 个有至少 90% 重合的近邻，"
                f"{stats['separated']} 个未发现这类近邻，{stats['unknown']} 个比较证据不足。",
                f"每 100 次预算有 {100*stats['separated']/y['assigned']:.2f} 个候选未发现高度相似近邻。"
                f"本批未发现近邻且通过开发筛选的有 {stats['retained_separated']} 个。",
                "只使用已结束的开发期评价，不计入未来复核数据。","",
                "|分支|实际尝试|未发现高度相似近邻|","|---|---:|---:|"])
            for task,n in stats["allocations"].items():
                lines.append(f"|{task}|{n}|{stats['separated_by_task'].get(task,0)}|")
            if "novelty" in stats:
                from certalpha.research_v215 import FALSIFIER as rules
                guard = stats["novelty"]
                counts = guard["reasons"]
                events=[json.loads(line) for line in (out/"events.jsonl").read_bytes().splitlines()]
                if "revisions" in guard:
                    from certalpha.research_v216 import RULE
                    rules += RULE
                    lines.extend(["","## 反例与时序改写","",
                        "|候选|触发反例|替代假说|结果|","|---|---|---|---|"])
                    from certalpha.economic_hypotheses import hypothesis_for
                    for cid,link in guard["revisions"].items():
                        lines.append(f"|{cid}|{link['source']}|{hypothesis_for(link['recipe']).name}|{link['status']}|")
                    lines.extend(["","## 共同暴露与剩余信息","",
                        "|候选|最高绝对相关暴露|平均解释度|残差 RankIC|有效期数|判定|",
                        "|---|---|---|---|---|---|"])
                    for event in events:
                        row=event["payload"]
                        e=row.get("decision",{}).get("novelty",{}).get("exposure")
                        if e:
                            r2=f"{e['r2']:.1%}" if "r2" in e else "—"
                            mean=f"{e['mean']:.5f}" if "mean" in e else "—"
                            lines.append(f"|{row['candidate_id']}|{e.get('dominant','—')}|{r2}|{mean}|{e['paired']}|{e['reason']}|")
                cpu=lambda k:sum(e.get("observation",{}).get(k,0) for e in events)/1000
                pending=sum(counts.get(k,0) for k in ("exposure_coverage","novelty_inconclusive","residual_uncertain"))
                residual=sum(counts.get(k,0) for k in ("style_replica","nonpositive_residual"))
                lines.extend(["","## 伪创新检查","",rules,"",
                    f"初筛通过 {guard['screened']} 个，重复暴露淘汰 {counts.get('duplicate_exposure',0)} 个，"
                    f"成分增量未达标淘汰 {counts.get('component_not_beaten',0)} 个，"
                    f"暴露和残差检查淘汰 {residual} 个，暂缓 {pending} 个。"
                    f"开发期子式评价占用 CPU {cpu('evaluation_cpu_ms'):.2f} 秒，附加筛选 {cpu('screen_cpu_ms'):.2f} 秒。"
                    f"开发期附加 {guard['component_tests']} 项成分比较。以下均为五日基点。","",
                    "|阶段|候选|对照|买入日|净增量|95% 区间|期末未退出|判定|",
                    "|---|---|---|---|---|---|---|---|"])
                for event in events:
                    if event["kind"] not in ("RESULT","AUDIT"):
                        continue
                    row=event["payload"]
                    phase="复核" if event["kind"]=="AUDIT" else "开发"
                    check=row.get("audit",row.get("decision",{})).get("novelty",{})
                    for c in check.get("checks",[]):
                        gain=f"{c['mean_bp']:+.2f}" if "mean_bp" in c else "—"
                        bounds=f"[{c['low_bp']:+.2f}, {c['high_bp']:+.2f}]" if "low_bp" in c else "—"
                        lines.append(f"|{phase}|{row['candidate_id']}|{c['ref']}|{c['entry']}|{gain}|"
                                     f"{bounds}|{c.get('locked','—')}|{c['reason']}|")
            if "mechanism_counts" in stats:
                from certalpha.economic_hypotheses import hypothesis_for
                if "interactions" in stats:
                    lines.extend(["",f"自主组合 {stats['interactions']} 种交互假说，含后续参数修改共 {stats['interaction_trials']} 次。"])
                picks=stats["mechanism_candidates"]
                lines.extend(["", "## 经济假说覆盖", "",
                    f"新增机制尝试 {len(stats['mechanism_names'].keys() & stats['mechanism_counts'].keys())} 种。"
                    f"通过开发筛选且未发现高度相似近邻的候选覆盖 {len(set(picks.values()))} 种机制（含基础机制）。",
                    "多次修改窗口仍按同一机制统计。下表只反映开发筛选。", "",
                    "|机制|尝试|待验证轮次|假说|", "|---|---:|---|---|"])
                for k,n in stats["mechanism_counts"].items():
                    hyp=None if k.startswith("base_") else hypothesis_for(k)
                    ids="、".join(cid for cid,key in picks.items() if key==k)
                    lines.append(f"|{hyp.name if hyp else k}|{n}|{ids or '—'}|{hyp.prediction if hyp else '原有基础机制'}|")
            if "qualified" in stats:
                lines.extend(["", "## 通过开发筛选且未发现高度相似近邻的候选", "",
                    f"每百次预算产出 {100*len(stats['qualified'])/y['assigned']:.2f} 个。"
                    f"进行 {stats['repairs']} 次修正，其中 {stats['repair_kept']} 个通过开发筛选，"
                    f"{len(stats['repair_qualified'])} 个同时未发现高度相似近邻。",
                    "修正需同时对根式、直接父式和当前保留版本达标。以下候选仅供进一步验证。", "",
                    *[f"- {cid}" for cid in stats["qualified"]]])
        lines.extend(["","## 可复核候选产出","",
                      f"每 100 次预算得到 {y['per_100']:.2f} 个不同候选。"
                      f"共分配 {y['assigned']} 次，完成评价 {y['evaluated']} 次，证据不足 {y['insufficient']} 次，"
                      f"重复公式 {y['duplicate_formula']} 次，重复目标持仓路径 {y['duplicate_targets']} 次。"
                      f"最终计入 {y['unique']} 个，包括未达到保留门槛但有完整反证的候选。",
                      "按开发期每个调仓日的目标股票集合精确去重。重复种子不算独立发现，近似持仓仍可能相关。"])
        for source,label in [("model","模型选择"),("rule","计划内规则"),("reserve","失败后备用规则")]:
            lines.append(f"- {label}贡献 {y['sources'][source]['unique']} 个。")
    elif result["contrasts"] or p.get("contract_version") != "v2.13":
        lines.extend(["", "## 配对比较", ""])
    pairs = result["contrasts"]
    paired = p.get("contract_version") == "v2.8"
    if paired and p["generator"] == "model":
        from certalpha.research_comparison_view import reportable
        from certalpha.autoresearch_review import reconcile
        pairs = reportable(result, reconcile(out, result))
    for pair, r in pairs.items():
        msg = "模型回执覆盖不足 90%，证据不足" if r.get("low_coverage") else "证据不足"
        if "mean_bp" in r:
            lo, hi = r["bonferroni_99pct_bp"]
            msg = f"平均净增量 {r['mean_bp']:+.2f} bp，校正区间 [{lo:+.2f}, {hi:+.2f}] bp"
        lines.append(f"- {pair} 有 {r['cycles']} 个共同周期，{msg}。")
    if p.get("contract_version") == "v2.13":
        from certalpha.research_v213 import FALSIFIER
    else:
        from certalpha.research_contract import FALSIFIER
        if p.get("contract_version") in ("v2.17","v2.18"):
            from certalpha.research_v218 import RULE
            FALSIFIER += RULE
            lines.extend(["","### 信息源与预算去向","",
                "使用当日高低价、成交金额及信号日前 90 个自然日内的去重研报数。研报取披露日与报告日中较晚者，首次覆盖前保留缺失。每条扩展假说须超过预设简化解释。",
                "按已完成的开发期尝试调整后续交互预算，首轮及其后每五次保留一次交互机会。" if p["design"]["adaptive"] else "每五次固定安排一次扩展信息提案。","",
                "| 提案路径 | 尝试 | 持仓可区分 | 保留且可区分的机制 |","|---|---:|---:|---:|"])
            for route, row in y["diversity"]["routing"].items():
                label = {"source":"扩展信息","classic":"原有假说","edit":"参数修改","interaction":"交互"}[route]
                lines.append(f"| {label} | {row['attempts']} | {row['separated']} | {row['mechanisms']} |")
        if p.get("contract_version") in ("v2.15","v2.16","v2.17","v2.18"):
            from certalpha.research_v215 import FALSIFIER as novelty_rule
            FALSIFIER += novelty_rule
            if p.get("contract_version")=="v2.16":
                from certalpha.research_v216 import RULE
                FALSIFIER += RULE
    lines += ["", "## 逐轮记录", "", FALSIFIER, "",
              ("只用开发期的单因子诊断提出修改。仅保留的版本会替换下一轮父式。" if p.get("contract_version") == "v2.13" else
               "每步优先排除已试公式，窗口探索由本地规则执行。" if p.get("contract_version") in ("v2.9","v2.10","v2.11","v2.12","v2.14","v2.15","v2.16","v2.17","v2.18") else
               ("E 和 F 组共享候选菜单，诊断标注已有证据的修改。" if paired
               else "E 和 F 组按本轮提供的诊断限定编辑。") + "F 为置换对照，观察不属于本任务。"), "",
              "| 任务和轮次 | 父轮次 | 实际修改 | 观察及来源 | 机制假说 | 相对父版净增量 bp | 决策与原因 |",
              "|---|---|---|---|---|---:|---|"]
    proposals = {}
    with (out / "events.jsonl").open(encoding="utf8") as f:
        for line in f:
            event = json.loads(line)
            row = event["payload"]
            if event["kind"] == "PROPOSAL":
                proposals[row["candidate_id"]] = row
            if event["kind"] != "RESULT" or row["candidate_id"].endswith("/0"):
                continue
            prop = proposals[row["candidate_id"]]
            decision = row.get("decision", {})
            bp = f"{decision['parent_net_delta']*1e4:+.2f}" if "parent_net_delta" in decision else "—"
            why = prop.get("hypothesis", "生成失败").replace("|", " / ").replace("\n", " ")
            if "origin" in prop:
                label={"rule":"规则","reserve":"备用","model":"模型选择"}[prop["origin"]]
                why=f"{label} {prop.get('model_error') or ''} · {why}"
            claim = prop.get("contract")
            change = observation = "—"
            if claim:
                delta = claim["change"]
                change = f"{delta['field']} {delta['before']} → {delta['after']}"
                values = ", ".join(f"{k}={v['mean'] if isinstance(v,dict) else v:.5f}"
                                   for k,v in claim["evidence"].items())
                observation = f"{claim['source'] or ''} {claim['anomaly']} {values}"
            lines.append(f"| {row['candidate_id']} | {prop['parent_candidates'][0]} | "
                         f"{change} | {observation} | {why} | {bp} | "
                         f"{decision.get('status', row['status'])} · {decision.get('reason',row.get('error'))} |")
    with (out / "report.md").open("x", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("search", "benchmark", "verify"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--budget", type=int, choices=range(1, 31))
    parser.add_argument("--families", nargs="+", choices=FAMILIES)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--model", action="store_true", help="Use the active workspace provider for C-F")
    parser.add_argument("--model-id", help="Use this exact model with --model for a new study")
    parser.add_argument("--paired-v28", action="store_true", help="Paired five-round diagnosis and format controls on bucket 1")
    parser.add_argument("--efficient-v29", action="store_true", help="Fixed-budget global deduplication and reserve")
    parser.add_argument("--task-only", action="store_true", help="Offline V2.9 ablation without cross-seed filtering")
    parser.add_argument("--diverse-v210", action="store_true", help="Diversify from completed Top20 paths")
    parser.add_argument("--quality-v211", action="store_true", help="Repair partial misses with incumbent guard")
    parser.add_argument("--single-v213", action="store_true", help="Standalone Top20 selection; post-freeze blend diagnostics")
    parser.add_argument("--mechanisms-v212", action="store_true", help="Offline economic hypothesis search")
    parser.add_argument("--sources-v217", action="store_true", help="Offline research with lagged report and trading data")
    parser.add_argument("--adaptive-v218", action="store_true", help="Reallocate interaction trials using only prior development results")
    parser.add_argument("--reconstruct-v216", action="store_true", help="Residual exposure and counterexample-driven timing tests")
    parser.add_argument("--falsify-v215", action="store_true", help="Test novelty against component controls before retention")
    parser.add_argument("--compose-v214", action="store_true", help="Synthesize mechanism and market context from development evidence")
    parser.add_argument("--uniform", action="store_true", help="Offline V2.10 with fixed allocation")
    parser.add_argument("--expected-provider")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.mode == "verify":
        print(json.dumps(verify(out)))
        return
    bench = args.mode == "benchmark"
    if sum((args.sources_v217,args.adaptive_v218,args.reconstruct_v216,args.compose_v214,args.falsify_v215,args.mechanisms_v212,args.single_v213))>1:
        parser.error("choose one search policy")
    extended = args.sources_v217 or args.adaptive_v218
    use_registry=extended or args.reconstruct_v216 or args.mechanisms_v212 or args.compose_v214 or args.falsify_v215
    if args.single_v213 and (bench or args.paired_v28 or args.efficient_v29 or args.task_only or
                             args.diverse_v210 or args.quality_v211 or args.mechanisms_v212 or args.uniform or
                             args.workers!=1 or (args.model and not args.expected_provider) or
                             len(args.families or [0])*len(args.seeds or [0])*(args.budget or 5)>160):
        parser.error("V2.13 requires serial search, no other mode, up to 160 attempts and pinned model")
    if args.model_id and not args.model:
        parser.error("--model-id requires --model")
    if args.uniform and (not args.diverse_v210 or args.model):
        parser.error("uniform is an offline V2.10 ablation")
    if args.quality_v211 and (args.diverse_v210 or args.uniform):
        parser.error("V2.11 cannot be combined with V2.10")
    if use_registry and (args.model or args.quality_v211 or args.diverse_v210):
        parser.error("V2.12 uses a standalone offline policy")
    if args.diverse_v210 or args.quality_v211 or use_registry:
        if (bench or args.efficient_v29 or args.task_only or args.workers!=1 or
                args.budget not in (10,15,20,25) or (args.model and not args.expected_provider)):
            parser.error("V2.10/2.11 requires serial search, budget 10/15/20/25, pinned provider if using a model")
    if args.efficient_v29 and (bench or args.workers!=1 or (args.model and not args.expected_provider)):
        parser.error("V2.9 requires serial search and a pinned provider for model calls")
    if args.task_only and (not args.efficient_v29 or args.model):
        parser.error("task-only requires offline V2.9")
    if args.paired_v28 and (not bench or args.workers > 2 or (args.model and not args.expected_provider)):
        parser.error("V2.8 requires benchmark, <=2 workers and a pinned provider for model calls")
    paths = [Path(__file__), ROOT / "scripts/run_branch_ablation.py",
             ROOT / "scripts/run_bounded_factor_research.py"]
    paths += [ROOT / "certalpha" / (k + ".py") for k in (
        "factor_diagnostics", "factor_repair", "hypothesis_engine", "autonomous_research",
        "research_contract", "autoresearch_review",
        "autoresearch_benchmark", "bounded_factor_research", "orchestrator", "holdout",
        "panel_loader", "prescreen", "task_llm", "llm_adapter", "search_evidence_journal")]
    paths.append(ROOT / "certalpha/research_v28.py")
    paths.extend(ROOT/"certalpha"/(name+".py") for name in ("research_reserve","research_v29","iteration_stop"))
    paths.append(ROOT/"certalpha/research_v210.py")
    paths.append(ROOT/"certalpha/research_v211.py")
    if not bench:
        paths.extend(ROOT/"certalpha"/(n+".py") for n in (
            "research_preparation","paper_formulas","signal_neighbors","factor_diversity",
            "research_iteration","history_signals"))
    paths.extend(ROOT/"certalpha"/(name+".py") for name in ("economic_hypotheses","research_v212"))
    if args.single_v213:
        paths.extend(ROOT/"certalpha"/(n+".py") for n in ("research_v213","autoresearch_layers"))
    paths.extend(ROOT/"certalpha"/(n+".py") for n in ("research_v214","research_v215","research_v216","mechanism_stress"))
    paths += [ROOT/"scripts/research_sources.py", ROOT/"certalpha/research_v218.py",
              ROOT/"certalpha/factor_contract.py", ROOT/"certalpha/exposure_review.py"]
    bucket = int(args.single_v213 or args.paired_v28 or args.efficient_v29 or args.diverse_v210 or args.quality_v211 or use_registry)
    audit = ["2022-01-01", "2023-08-07"] if bucket else PROTOCOL["audit"]
    binding = dict(panel=P.name, files=inputs(), universe="CSMAR daily members, code modulo 17 equals one" if bucket else PROTOCOL["universe"],
                   code={p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
                   audit=audit, warmup_days=120, horizons=HORIZONS,
                   buy=BUY, sell=SELL, top=K, holding=H, timing="next_open",
                   blend="50% trend60 + 50% candidate", pandas=pd.__version__, python=sys.version,
                   invalid_entry="cash", invalid_exit="exclude entire cycle",
                   control="F cyclically shifts same-seed parent reports across families before each step",
                   model_limits=dict(temperature=0, max_tokens=2048, max_requests_per_attempt=1)
                   if args.model else None)
    if args.single_v213:
        binding.update(search_signal="single_top20", blend_stage="post_freeze_only")
    if not bench:
        from certalpha.research_preparation import historical
        from certalpha.research_iteration import VERSION as HISTORY_VERSION
        binding["history_policy"]=HISTORY_VERSION
        binding["preparation"]=historical(args.families or ["reversal"],PROTOCOL["search"][0])
    out.mkdir(parents=True, exist_ok=False)
    from certalpha.research_v28 import Governor
    governor = Governor(out, 160) if bucket and args.model else None
    loader = period
    if extended:
        from functools import partial
        import research_sources
        binding["report_clock"] = research_sources.CLOCK
        binding["extra_files"] = research_sources.fingerprints()
        loader = partial(research_sources.period,expected=binding["extra_files"])
    result = run(out, loader(PROTOCOL["search"], bucket), lambda: loader(audit, bucket),
                 binding=binding, budget=args.budget or (30 if bench else 5),
                 families=args.families or (list(FAMILIES) if bench else ["reversal"]),
                 seeds=args.seeds or ([17, 29] if bench else [17]), benchmark=bench,
                 model=active_model(out, args.expected_provider, governor, selected=args.model_id) if args.model else None,
                 workers=args.workers, paired=args.paired_v28,efficient=args.efficient_v29,task_only=args.task_only,
                 diverse=args.diverse_v210,uniform=args.uniform,quality=args.quality_v211,mechanisms=args.mechanisms_v212,standalone=args.single_v213,compose=args.compose_v214,falsify=args.falsify_v215,
                 reconstruct=args.reconstruct_v216,sources=args.sources_v217,adaptive_sources=args.adaptive_v218)
    report(out, result)
    if args.single_v213 and out.parent != (ROOT/"certalpha_runs").resolve():
        from certalpha.autoresearch_layers import build, digest
        data = build(out, result, lambda dates: period(dates,bucket))
        with (out/"layers.json").open("x",encoding="utf8") as f:
            json.dump(dict(data=data,digest=digest(data)),f,ensure_ascii=False,allow_nan=False)
    # A post-run review can never affect selection, the journal, or the original verdict.
    if out.resolve().parent == (ROOT / "certalpha_runs").resolve() and out.name.startswith("autoresearch_v2_"):
        try:
            if not bench:
                from certalpha.research_iteration import update_study
                update_study(out)
        except Exception as exc:
            print("Study archive refresh pending:", type(exc).__name__, file=sys.stderr)
        try:
            from score_autoresearch_layers import run_review
            run_review(out)
        except Exception as exc:
            print("Independent layer review unavailable:", type(exc).__name__, file=sys.stderr)
    print(json.dumps({k: result[k] for k in ("arms", "contrasts", "tail")}, indent=2))
    if any(r["failed"] == r["spent"] for r in result["rows"]):
        raise SystemExit("One or more tasks produced no usable evaluation. Check events.jsonl.")


if __name__ == "__main__":
    main()
