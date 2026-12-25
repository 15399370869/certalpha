"""Read-only verification of V2 benchmark evidence. Write a separate review, no model requests."""
from collections import Counter
from pathlib import Path
from argparse import ArgumentParser
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.autoresearch_benchmark import contrasts, verify
from certalpha.autoresearch_review import reconcile


def review(d):
    verification = verify(d)
    summary = json.loads((d / "summary.json").read_bytes())
    p, rows = summary["protocol"], summary["rows"]
    if summary["contrasts"] != contrasts(rows):
        raise ValueError("paired result mismatch")
    result = reconcile(d, summary)
    source = p["source"]
    if not p.get("model_task") or len(p["arms"]) != 6:
        raise ValueError("expected a model benchmark")
    changes = []
    for name, expected in source["code"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            changes.append(name)
    counts = Counter()
    for arm in result["arms"].values():
        counts.update({k: arm[k] for k in ("sent","matched","reported","tokens","evaluated","failed")})
    def fmt(value):
        return "—" if value is None else f"{value:+.2f}"
    lines = [
        "# 自主研究六组对照核验", "",
        f"本次使用 {p['model_task']['identity']['requested_model']}，"
        f"{len(p['tasks'])} 个任务，每任务 {p['budget']} 次尝试。"
        f"合计 {verification['attempts']} 次尝试，{counts['evaluated']} 次得到可计算结果，"
        f"覆盖 {result['unique_children']} 个不同子式。相同表达式共享计算缓存。",
        "",
        f"模型实际请求 {counts['sent']} 次，收到 {counts['matched']} 条身份匹配的成功回执。"
        f"有 {counts['reported']} 条回执报告用量，合计 {counts['tokens']:,} tokens。"
        "未回报用量的请求不按零计费。模型输出通过格式与菜单校验后才进行回测。",
        "",
        "|组别|预算|已请求|匹配|有效评价|失败|去重子式|开发保留|复核通过任务|已知 tokens|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = dict(A="随机修改", B="邻近窗口", C="直接提案", D="实验记忆", E="真实诊断", F="打乱诊断")
    paired = p.get("contract_version") == "v2.8"
    if paired:
        labels.update(C="四字段与记忆", D="编号与记忆", E="真实诊断与探索", F="打乱诊断与探索")
    for a, arm in result["arms"].items():
        r = summary["arms"][a]
        lines.append(f"|{a} {labels[a]}|{arm['attempts']}|{arm['sent']}|{arm['matched']}|"
                     f"{arm['evaluated']}|{arm['failed']}|{arm['distinct']}|{arm['kept']}|"
                     f"{r['historical_passes']}/{r['tasks']}|{arm['tokens']:,}|")
    lines += ["", "预算按候选尝试统一。C 至 F 每个候选最多调用一次模型，A、B 不调用。"
              "请求超时、回复不合规、执行失败均占用原预算。各组可用回测数、实际 token 数可能不同。", "",
              "## 诊断与对照", "",
              f"已从父式证据与上一轮结果重建 {result['diagnosis_checks']} 份诊断并核对摘要。"
              f"首轮 E、F 共有 {result['first_pairs']} 对同时给出有效提案，其中 {result['changed']} 对选择不同。"
              + ("每轮 E 与 F 共享有序修改菜单。" if paired else "两组的诊断筛选可能改变可选菜单。")
              + "模型输出有随机性，修改不同本身不能证明诊断产生收益。", ""]
    from certalpha.research_comparison_view import reportable
    for pair, r in reportable(summary, result).items():
        msg = ("模型回执覆盖不足 90%，不解读优势区间" if r.get("low_coverage")
               else "共同周期或任务证据不足，未计算优势区间")
        if r["status"] == "historical_only":
            lo, hi = r["bonferroni_99pct_bp"]
            msg = f"五日平均净增量 {fmt(r['mean_bp'])} bp，校正区间 [{fmt(lo)}, {fmt(hi)}] bp"
        lines.append(f"- {pair} 有 {r['cycles']} 个共同周期，{msg}。")
    lines += ["", "## 复核通过的任务", ""]
    passed = [r for r in rows if r["audit"]["status"] == "keep"]
    if not passed:
        lines.append("本次没有子式通过历史复核。")
    for r in passed:
        a = r["audit"]
        lines.append(f"- {r['task']} 的冻结子式为 `{json.dumps(r['formula'],ensure_ascii=False)}`，"
                     f"相对本家族基线的五日平均净增量为 {fmt(a['root_net_delta']*10000)} bp，"
                     f"配对 {a['n_pairs']}/{a['n_scheduled']} 期。")
    lines += ["", "## 数据与解释范围", "",
              f"数据源为 `{source['panel']}`。股票池为 {source['universe']}，"
              f"{' 至 '.join(p['search'])} 探索，{' 至 '.join(summary['audit'])} 复核。"
              "60 日趋势和候选各占 50%，前 20 只等权，次日开盘至第五日收盘，买入 3 bp、卖出 13 bp。"
              "买入受限留现金，无法退出时整期排除，配对可能受缺失偏差影响。",
              "", "各组比较使用共同周期，要求至少 40 期、覆盖率至少 80%。"
              "同一因子在不同种子下重复出现不算独立发现。复核区间属于历史开发数据，"
              "历史复核只提供探索性观察，未进行正式终审或入池。",
              "", f"事件链尾为 `{verification['tail']}`。已复算组间统计和模型回执，未重复调用模型。"
              "原始数据与代码指纹保存在 summary.json。"]
    if changes:
        lines.extend(["", "核验时工作区有以下文件与实验启动指纹不同，复现应以启动指纹为准。", "",
                      *[f"- `{name}`" for name in changes]])
    if result["issues"]:
        lines += ["", "## 未产生有效评价的尝试", "",
                  *[f"- `{cid}`　{reason}" for cid, reason in sorted(result["issues"].items())]]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    content = review(args.directory)
    if args.write:
        with (args.directory / "review.md").open("x", encoding="utf8") as stream:
            stream.write(content)
    else:
        print(content)
