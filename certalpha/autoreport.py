"""自动图文报告 — 从实时流/台账组装 markdown + PNG, 只组装不编造.

数据源优先级:
    1. workdir/live_results.jsonl  (实时流, 跑一半也能出快照报告)
    2. workdir/ledger.jsonl + rejection_log.jsonl  (历史 run 回退口径)

铁律(与 report.py 一致): 报告里每个数字都来自台账原文; 图由 matplotlib
从台账数据绘制。无 matplotlib 时只出文字报告, 不报错。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .report import FactorPoolLite, render_pool_charts


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def load_rows(workdir: str) -> tuple[list[dict], str]:
    """统一行格式: [{factor_id, status, stages, cert_json?, proposed?, seq?}]。"""
    wd = Path(workdir)
    live = wd / "live_results.jsonl"
    if live.exists():
        rows = []
        for e in _read_jsonl(live):
            if e.get("event") == "factor_result":
                r = dict(e.get("record") or {})
                r["seq"] = e.get("seq")
                rows.append(r)
        return rows, "live_results.jsonl(实时流)"
    ledger = wd / "ledger.jsonl"
    if ledger.exists():
        return _read_jsonl(ledger), "ledger.jsonl(台账回退)"
    return [], "(无数据)"


def _reject_codes(workdir: str) -> dict[str, int]:
    codes: dict[str, int] = {}
    for r in _read_jsonl(Path(workdir) / "rejection_log.jsonl"):
        c = r.get("reason_code", "unknown")
        codes[c] = codes.get(c, 0) + 1
    return codes


def _status_of(r: dict) -> str:
    return str(r.get("status") or r.get("verdict") or "unknown")


def _factor_id(r: dict, i: int) -> str:
    fid = r.get("factor_id") or (r.get("proposed") or {}).get("factor_id")
    return str(fid or f"#{i + 1}")


def _family_of(r: dict) -> str:
    p = r.get("proposed") or {}
    fam = p.get("params", {}).get("family")
    if fam:
        return str(fam)
    cert = r.get("cert_json")
    if cert:
        try:
            return str(json.loads(cert).get("params", {}).get("family", "?"))
        except Exception:  # noqa: BLE001
            pass
    return "?"


def _oos_of(r: dict) -> dict:
    cert = r.get("cert_json")
    if cert:
        try:
            return json.loads(cert).get("oos", {}) or {}
        except Exception:  # noqa: BLE001
            return {}
    return {}


def _num(x) -> str:
    return "—" if x is None else f"{x:.4f}" if isinstance(x, (int, float)) else str(x)


def render_text(workdir: str, rows: list[dict], source: str) -> str:
    """组装 markdown 报告(纯台账数字)。"""
    wd = Path(workdir)
    counts: dict[str, int] = {}
    for r in rows:
        s = _status_of(r)
        counts[s] = counts.get(s, 0) + 1
    n = len(rows)
    passed = [r for r in rows if _status_of(r) == "passed"]

    status_snap = {}
    snap_path = wd / "live_status.json"
    if snap_path.exists():
        try:
            status_snap = json.loads(snap_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass

    lines = [
        "# CertAlpha 因子挖掘 图文报告",
        "",
        f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ｜ "
        f"数据来源: {source} ｜ 运行目录: `{wd}`",
        "",
        "## 一、运行总览",
        "",
        f"- 运行状态: **{status_snap.get('status', '未知')}**"
        f"（已运行 {status_snap.get('elapsed_s', '—')}s）",
        f"- 尝试假设总数: **{n}**",
        f"- 通过全部闸门入池: **{counts.get('passed', 0)}**"
        f"（{counts.get('passed', 0) / max(n, 1):.1%}）",
        f"- 被淘汰: **{counts.get('rejected', 0)}** ｜ 证据不足(needs_revision): "
        f"**{counts.get('needs_revision', 0)}** ｜ 生成失败(propose_fail): "
        f"**{counts.get('propose_failed', 0)}**",
    ]

    # 数据就绪信息(实时流才有; "获取 API 后"第一现场)
    for e in _read_jsonl(wd / "live_results.jsonl"):
        if e.get("event") == "data_ready":
            p = e.get("payload") or {}
            lines += [
                "",
                "## 二、数据就绪(API/面板)",
                "",
                f"- 数据源: {p.get('source', '—')}",
                f"- 面板规模: {p.get('n_stocks', '—')} 股 × {p.get('n_days', '—')} 日",
                f"- 字段: {', '.join(p.get('fields', []) ) or '—'}",
                f"- 质检: {p.get('qc', '—')}",
                f"- 就绪时刻: {e.get('ts', '—')}",
            ]
            break

    codes = _reject_codes(str(wd))
    lines += [
        "",
        "## 三、淘汰原因分布（失败与成功同等入档）",
        "",
        "| 淘汰环节 | 数量 |",
        "|---|---|",
    ]
    if codes:
        for c, k in sorted(codes.items(), key=lambda kv: -kv[1]):
            lines.append(f"| {c} | {k} |")
    else:
        lines.append("| （无淘汰记录） | 0 |")

    lines += [
        "",
        "## 四、逐轮时间线",
        "",
        "| 轮次 | 因子 | 判定 | 家族 | 预筛RankIC | wf-ICIR | DSR | PBO | 耗时s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows):
        st = r.get("stages", {}) or {}
        pre = st.get("prescreen", {}) or {}
        oos = _oos_of(r)
        lines.append(
            f"| {r.get('seq', i + 1)} | {_factor_id(r, i)} | {_status_of(r)} "
            f"| {_family_of(r)} | {_num(pre.get('mean_rankic'))} "
            f"| {_num(oos.get('walk_forward_icir'))} | {_num(oos.get('dsr'))} "
            f"| {_num(oos.get('pbo'))} | {r.get('stages', {}).get('elapsed_s', '—')} |")

    lines += ["", "## 五、幸存因子证书摘录", ""]
    if not passed:
        lines.append("（本轮无因子通过全部闸门 —— 淘汰记录见第三节时间线）")
    for r in passed:
        cert = r.get("cert_json")
        if not cert:
            continue
        try:
            spec = json.loads(cert)
        except Exception:  # noqa: BLE001
            continue
        st = r.get("stages", {}) or {}
        tail = st.get("tail_portfolio", {}) or {}
        pre = st.get("prescreen", {}) or {}
        oos = spec.get("oos", {}) or {}
        lines += [
            f"### {spec.get('factor_id')} — {spec.get('hypothesis', '')}",
            "",
            f"- 经济学逻辑: {spec.get('economic_rationale', '')}",
            f"- 表达式: `{spec.get('expression', '')}`",
            f"- 预筛: RankIC={pre.get('mean_rankic')} ICIR={pre.get('icir')}",
            f"- 全检: walk-forward ICIR={oos.get('walk_forward_icir')}, "
            f"DSR={oos.get('dsr')}, PBO={oos.get('pbo')}",
        ]
        if tail:
            lines.append(
                f"- 历史描述性诊断(TOP{tail.get('top_n', '?')}, 非成交账本，不支持可交易收益结论): "
                f"年化={tail.get('ann_ret')} Sharpe={tail.get('sharpe')} "
                f"MDD={tail.get('max_dd')}")
        kb = spec.get("source", {}).get("kb_docs", [])
        lines += [f"- 引用来源: {', '.join(kb) or '(未标注)'}", ""]

    return "\n".join(lines)


# ----------------------------------------------------------------------
def render_charts(workdir: str, rows: list[dict], out_dir: Path) -> list[str]:
    """判定分布图 + 逐轮时间线图 + 池因子 IC 图(复用 report.render_pool_charts)。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # 中文标注字体(缺字时回退, 不阻塞)
        matplotlib.rcParams["font.sans-serif"] = [
            "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
            "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
    except ImportError:
        return []
    outs: list[str] = []

    # 1) 判定分布
    counts: dict[str, int] = {}
    for r in rows:
        s = _status_of(r)
        counts[s] = counts.get(s, 0) + 1
    if counts:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        labels = sorted(counts, key=lambda k: -counts[k])
        ax.bar(labels, [counts[k] for k in labels], color="#185FA5")
        ax.set_ylabel("因子数 (from ledger)")
        ax.set_title("verdict distribution — ledger-sourced only")
        for i, k in enumerate(labels):
            ax.text(i, counts[k], str(counts[k]), ha="center", va="bottom")
        fig.tight_layout()
        p = str(out_dir / "chart_verdicts.png")
        fig.savefig(p, dpi=140)
        plt.close(fig)
        outs.append(p)

    # 2) 逐轮时间线: 累计尝试/入池 + 每轮耗时
    seqs = list(range(1, len(rows) + 1))
    cum_total, cum_pass, elapsed = [], [], []
    t = p = 0
    for r in rows:
        t += 1
        p += 1 if _status_of(r) == "passed" else 0
        cum_total.append(t)
        cum_pass.append(p)
        elapsed.append((r.get("stages", {}) or {}).get("elapsed_s") or 0)
    if rows:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
        ax1.plot(seqs, cum_total, marker=".", label="cumulative attempts")
        ax1.plot(seqs, cum_pass, marker=".", color="#2E8B57", label="cumulative passed")
        ax1.set_ylabel("count (from ledger)")
        ax1.legend(fontsize=9)
        ax1.set_title("run timeline — ledger-sourced only")
        ax2.bar(seqs, elapsed, color="#B0B7C3")
        ax2.set_ylabel("elapsed s / round")
        ax2.set_xlabel("round seq")
        fig.tight_layout()
        pth = str(out_dir / "chart_timeline.png")
        fig.savefig(pth, dpi=140)
        plt.close(fig)
        outs.append(pth)

    # 3) 池因子图( RankIC 条形 + IC 时序, 复用 report.py )
    pool_path = Path(workdir) / "pool.jsonl"
    if FactorPoolLite.load(str(pool_path)):
        outs += render_pool_charts(str(pool_path), str(out_dir / "chart_pool"))
    return outs


def build_report(workdir: str, out_dir: str | None = None) -> dict:
    """生成图文报告(可对运行中/已完成的 workdir 随时增量调用)。返回产物路径与统计。"""
    wd = Path(workdir)
    out = Path(out_dir) if out_dir else wd / "report"
    out.mkdir(parents=True, exist_ok=True)
    rows, source = load_rows(str(wd))
    md = render_text(str(wd), rows, source)
    md_path = out / "report.md"
    md_path.write_text(md, encoding="utf-8")
    charts = render_charts(str(wd), rows, out)
    n_passed = sum(1 for r in rows if _status_of(r) == "passed")
    return {
        "workdir": str(wd), "source": source, "n_rows": len(rows),
        "n_passed": n_passed, "report_md": str(md_path), "charts": charts,
    }
