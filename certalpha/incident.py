"""
故障知识库 (Incident KB) — 自动记录运行故障 + 月度归类统计
==========================================================
每次运行失败/异常时自动写 incident_*.md(带标签), 定期(每月)统计按标签归类,
沉淀"什么故障最频繁/哪个方向反复失败"的可检索知识。

标签体系:
    #数据问题   #API问题   #语法错误   #超时   #环境   #因子被拒
incident 文件位置: DATA_DIR/incidents/<YYYY-MM>/incident_<ts>_<runid>.md
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path


def classify_incident(status: str, reason: str, stderr: str) -> str:
    """根据状态/原因/stderr 推断标签。"""
    blob = f"{status} {reason} {stderr}"
    if "timeout" in blob.lower() or "超时" in blob or "TimeoutExpired" in blob:
        return "#超时"
    if "compile" in blob.lower() or "语法" in blob or "SyntaxError" in blob \
            or "编译失败" in blob or "解析" in blob or "白名单" in blob \
            or "未声明变量" in blob or "Name(" in blob:
        return "#语法错误"
    if "401" in blob or "403" in blob or "429" in blob or "鉴权" in blob \
            or "限流" in blob or "timeout" in blob.lower() and "http" in blob.lower() \
            or "api_key" in blob.lower() or "Connection" in blob \
            or "network" in blob.lower() or "urlopen" in blob.lower() \
            or "SSL" in blob or "certificate" in blob.lower():
        return "#API问题"
    if "ModuleNotFoundError" in blob or "ImportError" in blob \
            or "PermissionError" in blob or "OSError" in blob \
            or "环境" in blob or "venv" in blob.lower() \
            or "No such file" in blob or "FileNotFoundError" in blob:
        return "#环境"
    if status in ("rejected", "needs_revision") or "RankIC" in blob \
            or "ICIR" in blob or "前视" in blob or "lookahead" in blob.lower():
        return "#因子被拒"
    if "nan" in blob.lower() or "inf" in blob.lower() or "数据" in blob \
            or "coverage" in blob.lower() or "覆盖" in blob \
            or "volume" in blob.lower() and "0" in blob:
        return "#数据问题"
    return "#其他"


def incidents_root() -> Path:
    from certalpha._paths import DATA_DIR
    return Path(DATA_DIR) / "incidents"


def log_incident(run_id: str, kind: str, status: str,
                 reason: str = "", stderr: str = "",
                 factor_expr: str = "", family: str = "") -> str | None:
    """记录一次故障到 incident_*.md, 返回文件名。仅 failed/异常 才记录。"""
    if status not in ("failed",):
        # rejected/needs_revision 不是系统故障, 记到因子被拒类(可选)
        pass
    tag = classify_incident(status, reason, stderr)
    month = time.strftime("%Y-%m")
    mdir = incidents_root() / month
    mdir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    fname = f"incident_{ts}_{run_id[:12]}.md"
    text = "\n".join([
        f"# incident: {run_id[:12]} ({tag})",
        "",
        f"- **标签**: {tag}",
        f"- **runId**: {run_id}",
        f"- **时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **类型**: {kind}",
        f"- **状态**: {status}",
        f"- **家族**: {family or '—'}",
        f"- **表达式**: `{factor_expr or '—'}`",
        "",
        "## 原因",
        "",
        reason or "—",
        "",
        "## stderr 尾部",
        "",
        "```",
        (stderr or "—")[-800:],
        "```",
        "",
        "---",
        "*自动记录于 CertAlpha 故障知识库*",
        "",
    ])
    try:
        (mdir / fname).write_text(text, encoding="utf-8")
        return f"{month}/{fname}"
    except OSError:
        return None


def monthly_stats(month: str | None = None) -> dict:
    """按标签归类统计 incident 文件。month 形如 '2026-09', 缺省=全部月份。"""
    root = incidents_root()
    if not root.is_dir():
        return {"months": {}, "total": 0}
    months: dict[str, dict] = {}
    total = 0
    for mdir in sorted(root.iterdir()):
        if not mdir.is_dir():
            continue
        ym = mdir.name
        if month and ym != month:
            continue
        cnt = Counter()
        by_reason: dict[str, list[str]] = defaultdict(list)
        for f in sorted(mdir.glob("incident_*.md")):
            text = f.read_text(encoding="utf-8", errors="replace")
            mtag = re.search(r"^- \*\*标签\*\*: (#\S+)", text, re.M)
            tag = mtag.group(1) if mtag else "#其他"
            cnt[tag] += 1
            mreason = re.search(r"^- \*\*runId\*\*: (\S+)", text, re.M)
            rid = mreason.group(1) if mreason else f.stem
            by_reason[tag].append(rid)
            total += 1
        if cnt:
            months[ym] = {
                "by_tag": dict(cnt.most_common()),
                "recent_run_ids": {k: v[-5:] for k, v in by_reason.items()},
            }
    return {"months": months, "total": total}


def render_monthly_report(month: str | None = None) -> str:
    """渲染月度故障报告文本。"""
    st = monthly_stats(month)
    if st["total"] == 0:
        return "(无 incident 记录)"
    lines = [f"# 故障知识库统计{' (' + month + ')' if month else ''}",
             f"\n总记录: {st['total']} 条", ""]
    for ym, mdata in sorted(st["months"].items()):
        lines.append(f"## {ym}")
        for tag, n in mdata["by_tag"].items():
            lines.append(f"- {tag}: {n} 条")
    return "\n".join(lines)
