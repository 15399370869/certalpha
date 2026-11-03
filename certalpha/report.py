"""报告生成器 — 只组装、不编造 (评审建议#5).

铁律: 本模块产出的每个数字都来自 ledger/pool 的 JSON 台账原文;
LLM(若有)只允许做措辞串接, 不产生任何数字。图表由 matplotlib
从台账数据绘制。无 LLM 时输出纯 markdown —— 同样可交付。
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd


def load_ledger(ledger_path: str) -> list[dict]:
    rows = []
    with open(ledger_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def render_markdown(ledger_path: str, out_md: str) -> dict:
    """从台账组装答辩报告骨架。返回统计摘要。"""
    rows = load_ledger(ledger_path)
    passed = [r for r in rows if r.get("verdict") == "passed"]
    rejected = [r for r in rows if r.get("verdict") == "rejected"]
    pending = [r for r in rows if r.get("verdict") == "needs_revision"]

    # 淘汰原因统计(rejection_log 当数据)
    reject_codes: dict[str, int] = {}
    rl = Path(ledger_path).parent / "rejection_log.jsonl"
    if rl.exists():
        with open(rl, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    code = json.loads(line).get("reason_code", "unknown")
                    reject_codes[code] = reject_codes.get(code, 0) + 1

    lines = [
        f"# CertAlpha 因子挖掘运行报告",
        f"",
        f"> 生成日期: {date.today().isoformat()} ｜ 数据来源: {ledger_path}(逐因子JSON证书)",
        f"",
        f"## 一、运行总览",
        f"",
        f"- 尝试假设总数: **{len(rows)}**",
        f"- 通过全部闸门入池: **{len(passed)}** ({len(passed)/max(len(rows),1):.1%})",
        f"- 被淘汰: **{len(rejected)}**",
        f"- 证据不足，待补充: **{len(pending)}**",
        f"",
        f"## 二、淘汰原因分布(失败与成功同等入档)",
        f"",
        f"| 淘汰环节 | 数量 |",
        f"|---|---|",
    ]
    for code, n in sorted(reject_codes.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {code} | {n} |")

    lines += ["", "## 三、幸存因子证书摘录", ""]
    for r in passed:
        cert = r.get("cert_json")
        if not cert:
            continue
        spec = json.loads(cert)
        st = r["stages"]
        tail = st.get("tail_portfolio", {})
        tail_line = (f"- 历史描述性诊断(TOP{tail.get('top_n','?')},非成交账本，不支持可交易收益结论): 年化={tail.get('ann_ret')} "
                     f"Sharpe={tail.get('sharpe')} MDD={tail.get('max_dd')}") if tail else ""
        lines += [
            f"### {spec['factor_id']} — {spec['hypothesis']}",
            f"",
            f"- 经济学逻辑: {spec['economic_rationale']}",
            f"- 表达式: `{spec['expression']}`",
            f"- 前视检测: 通过(checked_points={st.get('lookahead',{}).get('checked_points')})",
            f"- 廉价预筛: RankIC={st.get('prescreen',{}).get('mean_rankic')} ICIR={st.get('prescreen',{}).get('icir')}",
            f"- 全检: walk-forward ICIR={spec['oos']['walk_forward_icir']}, DSR概率={spec['oos']['dsr']}, "
            f"PBO={spec['oos']['pbo']}{'（参数族n=' + str(spec['oos']['param_family_size']) + '）' if spec['oos']['pbo'] is not None else '（无参数族→范畴上不适用）'}",
            f"- 引用来源: {', '.join(spec['source']['kb_docs']) or '(未标注)'}",
            f"",
        ]
        if tail_line:
            lines.insert(-1, tail_line)

    lines += ["", "## 四、证据不足的候选", ""]
    for r in pending:
        lines.append(f"- {r.get('factor_id', '(未标注)')}: {r.get('reject_reason') or '证据待补全'}")
    Path(out_md).write_text("\n".join(lines), encoding="utf-8")
    return {
        "total": len(rows),
        "passed": len(passed),
        "rejected": len(rejected),
        "needs_revision": len(pending),
        "reject_codes": reject_codes,
    }


def render_pool_charts(pool_path: str, out_png_prefix: str) -> list[str]:
    """从池台账画图(P2-3 激活): 入池因子 RankIC 均值条形图 + IC 时序图。

    无数据/无 matplotlib 时静默跳过(返回空列表), 不阻塞报告生成。
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    pool = FactorPoolLite.load(pool_path)
    if not pool:
        return []
    ids, means, series = [], [], []
    for e in pool:
        ic = e.get("ic_series", {})
        if len(ic) >= 20:
            ids.append(json.loads(e["spec_json"])["factor_id"])
            vals = list(ic.values())
            means.append(sum(vals) / len(vals))
            series.append((ids[-1], ic))
    if not ids:
        return []
    outs = []
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(ids, means, color="#185FA5")
    ax.set_xlabel("mean daily RankIC (from ledger)")
    ax.set_title("CertAlpha pool factors — ledger-sourced only")
    fig.tight_layout()
    out1 = f"{out_png_prefix}_pool_ic.png"
    fig.savefig(out1, dpi=140)
    plt.close(fig)
    outs.append(out1)

    # IC 时序(滚动 60 日均值, 池内因子对比)
    fig, ax = plt.subplots(figsize=(9, 4))
    for fid, ic in series:
        s = pd.Series(ic, dtype=float)
        s.index = pd.to_datetime(s.index, errors="coerce")
        s = s.sort_index()
        ax.plot(s.rolling(60).mean().dropna(), label=fid, linewidth=1.2)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_ylabel("RankIC (60d rolling mean)")
    ax.set_title("Pool factor IC series — ledger-sourced only")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out2 = f"{out_png_prefix}_ic_series.png"
    fig.savefig(out2, dpi=140)
    plt.close(fig)
    outs.append(out2)
    return outs


class FactorPoolLite(list):
    """报告端只读加载器(避免引入运行时依赖)。"""

    @classmethod
    def load(cls, path: str) -> "FactorPoolLite":
        items = []
        p = Path(path)
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        items.append(json.loads(line))
        return cls(items)
