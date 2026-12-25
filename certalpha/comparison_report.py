"""Render descriptive results after the frozen development comparisons finish."""
from .research_comparison_v1 import OUT, read, effects, write

def signal_and_failure_sections(d, names):
    failures = d["generation_failures"]
    stages = {
        "before_response_archive": ("请求已登记，未取得可归档正文","未进入","未进入"),
        "response_json": ("已归档正文，JSON 解析失败","失败","未进入"),
        "proposal_validation": ("JSON 已解析，候选结构或公式未通过","通过","失败")}
    lines = ["### 未形成候选的尝试停在哪一步","",
        "| 尝试编号 | 实验组 | 最远可确认阶段 | 候选 JSON 解析 | 结构与公式校验 | 回测 |",
        "|---|---|---|---|---|---|"]
    for row in failures:
        stage, parsed, validated = stages[row["stage"]]
        arm = row["id"].rsplit("-",1)[0]
        lines.append(f"| {row['id']} | {names[arm]} | {stage} | {parsed} | {validated} | 未进入 |")
    unknown = sum(r["stage"]=="before_response_archive" for r in failures)
    if unknown:
        lines += ["",f"其中 {unknown} 次停在生成调用返回可归档正文之前。归档有请求和异常类别，没有响应正文、"
                  "逐请求 HTTP 状态或可关联的详细错误。不能从这些记录区分连接、上游错误、超时、截断或空回复，"
                  "也不能归为模型写错公式。请求被程序登记不证明供应商已收到它。"]
    c = d["counts"]["all"]
    lines += ["",f"端到端可回测产出率为 {c['tested']}/{c['attempted']}。"
              "已归档的候选通过了程序校验。2022 年扣费后收益未过门槛是开发期回测结果，与生成阶段的失败分开统计。","",
              "### 五个公式的排序与前 30 名选股","",
              "公式成分均为当日截面排名后的带符号等权项。","",
              "| 公式 | 成分 | 候选编号 |","|---|---|---|"]
    atoms = {"momentum":"动量","reversal":"反转","low_vol":"低波动","volume_contraction":"成交量收缩","range_contraction":"振幅收缩"}
    for fid, terms in d["formulas"].items():
        expr = "，".join(f"{n}/{den} × {w} 日{atoms[a]}" for a,w,n,den in terms)
        ids = "、".join(x["id"] for x in d["attempts"] if x["formula_id"]==fid)
        lines.append(f"| {fid} | {expr} | {ids} |")
    lines += ["","每个调仓信号日，在两公式均有有效得分的历史沪深 300 成分股上计算 Spearman 排名相关，"
              "并列取平均秩，再按日等权平均。选股则沿用各自完整有效股票池的引擎前 30 名名单，"
              "分数并列按冻结面板列顺序。重合率为共同入选只数除以 30，只在双方名单均满 30 只时计入。"
              "下表同时列出成交后含现金的日均持仓差异，便于区分目标名单与实际持仓。","",
              "| 公式对 | 有效相关日／信号日 | 平均排名相关 | 平均共同只数 | 最少–最多 | 平均重合率 | 实际持仓差异 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    fmt=lambda v,spec: format(v,spec) if v is not None else "不可计算"
    for pair in d["pairwise"]:
        v=pair["signal_comparison"]
        lines.append(f"| {pair['a']} / {pair['b']} | {v['defined_rho_days']}/{v['signal_days']} | {fmt(v['mean_spearman'],'.3f')} | "
                     f"{v['mean_common']:.2f} | {v['min_common']}–{v['max_common']} | {fmt(v['mean_overlap'],'.2%')} | {pair['mean_active_share']:.2%} |")
    if d["pairwise"] and all(v["signal_comparison"]["full_top_days"]==v["signal_comparison"]["signal_days"] for v in d["pairwise"]):
        lines+=["","所有公式在所有信号日均选满 30 只。逐日的共同有效股票数、相关系数、两侧名单长度和交集只数见复核明细。"]
    return lines


def render(out=OUT):
    t=out/"factorial"; r=read(t/"results.json"); log=read(t/"attempts.json")
    q=out/"joint"; joint=read(q/"results.json")["results"];sel=read(q/"selection.json")
    arms=list(log); names={"base":"基础 LLM","rag":"只加研报 RAG","feedback":"只加失败反馈","both":"RAG 与失败反馈"}
    pct=lambda v:f"{100*v:.2f}%" if v is not None else "不可估计"
    text=["# CertAlpha 开发期对照实验", "",
          "固定财大接口的 deepseek-v4.1-flash，各组四次尝试。报告仅用于开发比较，未消耗最终封存区间。", "",
          "## 研报与失败反馈的四组对照","",
          "| 组别 | 尝试 | 有效生成及完整回测 | 2022 成本后为正 | 实际收到失败反馈的轮次 | 2023 四次尝试平均净收益 |",
          "|---|---:|---:|---:|---:|---:|"]
    for k in arms:
        text.append(f"| {names[k]} | {len(log[k])} | {r['actual_full'][k]} | {sum(x['status']=='dev_pass' for x in log[k])} | {sum(bool(x['request']['failures']) for x in log[k])} | {pct(r['means'][k])} |")
    text+=["", "预登记主指标要求每组四个完整候选均有 2023 年记录。生成失败保留在分母内，不补抽，不填零收益。"]
    if r["effects"] is None:text+=["本轮不能根据该主指标报告 RAG、反馈或两者交互的收益增量。"]
    else:text+=[str(r["effects"])]
    from .comparison_diversity import calculate
    diversity = calculate(out)
    text += ["","### 候选公式与实际持仓的重复程度","",
             "| 组别 | 尝试数 | 可回测数 | 独特表达式数 | 公式重复率 | 持仓明显不同的候选数 |",
             "|---|---:|---:|---:|---:|---:|"]
    for k,row in diversity["counts"].items():
        label = names.get(k,"全实验（跨组去重）")
        repeat = "无可回测候选" if row["duplicate_rate"] is None else pct(row["duplicate_rate"])
        text.append(f"| {label} | {row['attempted']} | {row['tested']} | {row['unique']} | {repeat} | {len(row['representatives']['0.2'])} |")
    text += ["","公式按同一因子和窗口合并带符号的等权系数，项的书写顺序不影响计数。"
             "重复率为（可回测数 − 独特表达式数）÷ 可回测数。生成失败仍计入尝试数。全实验行跨组去重。",
             "",f"持仓取 {diversity['start']} 至 {diversity['end']} 共 {diversity['days']} 个交易日的收盘实际持仓和现金。"
             "对每一对候选，先计算各资产权重差绝对值之和的一半，再取全期日均值。"
             "表中最后一列为两两差异均达到 20% 的最大候选集合大小。该阈值用于本次事后描述，不参与原实验的候选筛选或收益检验。","",
             "| 限定范围 | 差异至少 10% | 差异至少 20% | 差异至少 30% |","|---|---:|---:|---:|"]
    for k,row in diversity["counts"].items():
        text.append("| "+names.get(k,"全实验（跨组去重）")+" | "+" | ".join(str(len(row["representatives"][t])) for t in ("0.1","0.2","0.3"))+" |")
    text += ["","原始提案、重复提案和失败反馈全部保留。重放使用冻结面板、协议、成本和执行代码，"
             "同一表达式在本次重放中复用一次结果，并逐候选对照原归档的净收益、回撤、佣金、印花税和日期。"
             "这些计数仅适用于本轮固定搜索空间及该比较区间，不支持按收益为四组排序。",
             "", "[复核每次尝试、公式分组和两两持仓距离](factorial/diversity.json)",""]
    text += signal_and_failure_sections(diversity,names)
    if (t/"style_horizon_2023"/"report.md").is_file():
        text += ["", "[五个公式的市值与行业中性化、分段持有期 RankIC 对照表](factorial/style_horizon_2023/report.md)", ""]
    write(t/"diversity.json",diversity)
    text+=["","**生成可靠性与可复查的部分结果。** 下列数字仅描述实际生成成功的候选，缺失候选没有收益观测，不能按这些均值对四组作因果排序。",""]
    for k in arms:
        valid=[v["net_return"] for v in r["evaluations"][k] if v]
        cnt=sum(x.get("failure_stage")=="generation" for x in log[k])
        text.append(f"- {names[k]}：生成失败 {cnt} 次；已有 {len(valid)} 个候选的 2023 年净收益，均值 {pct(sum(valid)/len(valid) if valid else None)}。")
    secondary=effects({k:sum(x["status"]=="dev_pass" for x in log[k])/len(log[k]) for k in arms})
    text+=["",f"补充描述仅比较 2022 年开发门槛通过率，分母为全部尝试。RAG 的平均差为 {secondary['rag']*100:+.1f} 个百分点，失败反馈为 {secondary['feedback']*100:+.1f} 个百分点，交互差为 {secondary['interaction']*100:+.1f} 个百分点。单个四轮实验不足以支持普遍结论，各轮反馈也并非独立观测。","",
           "固定股票池为历史沪深 300 成分，使用 CSMAR 总回报复权价。每 5 个交易日按得分选前 30 只，T 日收盘出信号，T+1 收盘成交。双边佣金 0.03%，卖出印花税 0.05%，未计滑点和冲击。2022 年只为本组提供失败反馈，全部提案冻结后统一计算 2023 年。知识库只检索 2021 年末已发表的原文；这不能证明现代模型的训练知识在历史时点可得。","",
           "[冻结协议和研报来源](factorial/protocol.json) · [逐次请求、返回和失败记录](factorial/attempts.json) · [每个候选的 2023 结果](factorial/results.json)","",
           "## 因子与模型分步比较","",
           "固定 2021 年拟合、2022 年选择、2023 年比较。三组各用四个开发配置、一次冻结选择，只依照 2022 年成本后净收益挑选；保留并列时的预设次序。所有证券共用相同有效特征掩码。","",
           "| 组别 | 2022 年选中的因子集 | 模型 | 2022 净收益 | 2023 净收益 | 2023 最大回撤 |","|---|---|---|---:|---:|---:|"]
    for arm,name in [("factor_only","只改因子"),("model_only","只改模型"),("joint","联合变化")]:
        x=joint[arm];v=x["comparison"];w=sel["trials"][arm][sel["selected"][arm]]
        text.append(f"| {name} | F{x['feature_set']} | {x['model']} | {pct(w['development']['net_return'])} | {pct(v['net_return'])} | {pct(v['max_drawdown'])} |")
    plan=read(q/"protocol.json")
    for n,fs in enumerate(plan["feature_sets"]):text.append(f"\nF{n} 为 "+ " 与 ".join(f"{a}({w})" for a,w in fs)+"。")
    vals=[x["development"]["net_return"] for x in sel["trials"]["joint"]]
    b,m,f,x=vals
    text+=["",f"在 2022 年登记的同一组四个交叉配置中，以 F0 等权为起点，只换到 F1 的净收益差为 {(f-b)*100:+.2f} 个百分点，只换到 ridge100 为 {(m-b)*100:+.2f} 个百分点，两者交互差为 {(x-f-m+b)*100:+.2f} 个百分点。这是特定配置的历史开发观察。","","[网格及训练协议](joint/protocol.json) · [全部 2022 配置和选择](joint/selection.json) · [冻结后 2023 结果](joint/results.json)","",
           "两个实验使用同一开发比较年份。后续如根据这些结果修改规则，2023 年不能再当作独立封存期。"]
    (out/"report.md").write_text("\n".join(text)+"\n",encoding="utf8")
if __name__=="__main__":render()
