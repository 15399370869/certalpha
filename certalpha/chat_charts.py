"""Select bounded chart inputs from this turn. Model suggestions never supply empirical values."""

import csv
import json
import math
import re
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

FORMATS = {
    "table": r"仅(?:用)?表格|只(?:用|要)表格|用表格(?:展示|列出)|精确查数|回归表|参数查询",
    "flow": r"流程图",
    "histogram": r"直方图|分布图",
    "heatmap": r"热力图|相关矩阵",
    "scatter": r"散点图?",
    "bar": r"柱状图|柱形图|条形图",
    "line": r"折线图|曲线图|走势图",
}
ORDERED = re.compile(
    r"日期|时间|年份|年度|月份|期数|期限|迭代|轮次|epoch|round|date|time", re.I
)
EXPLICIT = re.compile(
    r"画(?:一[张幅个])?.{0,36}图|绘制|可视化|用.{0,6}图展示|给.{0,4}图表|系数图|回撤图|K线图",
    re.I,
)
SKIP = re.compile(
    r"(?:不要|不用|无需|别|不必|不需要)(?:再|生成|绘制|画|使用|添加|任何|配|插入)*.{0,3}图|(?:纯|只用|只要|仅用|仅)(?:文字|文本)"
)
TEXT_ONLY = re.compile(
    r"翻译|润色|证明|推导|模拟试卷|出卷|手算|一句话|名词解释|公式是什么|是什么意思"
)
NUM = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?%?$")
COMPARE = re.compile(
    r"走势|表现|比较|对比|回测|趋势|分析|解读|检验|敏感|比较|估值|衰减|分布|关系|变化|样本外|RankIC|置信|风险",
    re.I,
)
TEACH = {
    "garch": "GARCH 条件方差的均值回归",
    "newton": "Newton 法的收敛路径",
    "irf": "AR(1) 单位冲击响应",
    "ecm": "误差修正与均衡调整",
    "runge": "插值节点与龙格现象",
    "sampling": "样本均值的抽样分布",
    "valuation": "EPS 与市盈率情景测算",
    "cost": "交易成本敏感性",
}


def table_groups(text):
    # Only accept complete delimited blocks, including Markdown tables.
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        sep = next((c for c in ("|", "\t", ",", "，") if c in line), None)
        if not sep:
            i += 1
            continue
        block = []
        while i < len(lines) and sep in lines[i]:
            word = lines[i].strip()
            if sep == "|":
                word = word.strip("|")
            cells = [c.strip() for c in next(csv.reader([word], delimiter=sep), [])]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                block.append(cells)
            i += 1
        if not 3 <= len(block) <= 2001:
            continue
        head, *rows = block
        if (
            not 2 <= len(head) <= 16
            or len(set(head)) != len(head)
            or any(not h or len(h) > 60 for h in head)
        ):
            continue
        if any(len(r) != len(head) or any(len(v) > 120 for v in r) for r in rows):
            continue
        yield head, rows


def dataset(q, head, rows, source, hint):
    head = list(head)
    cols = list(map(list, zip(*rows)))
    numeric = []
    for i, col in enumerate(cols):
        if not all(NUM.fullmatch(v) for v in col) or (
            i == 0 and re.search(r"代码|股票|证券|标识|code|ticker", head[i], re.I)
        ):
            continue
        if len({v.endswith("%") for v in col}) > 1:
            return
        vals = [float(v.rstrip("%")) for v in col]
        if not all(math.isfinite(v) for v in vals):
            return
        if col[0].endswith("%") and "%" not in head[i]:
            head[i] += " (%)"
        cols[i] = vals
        numeric.append(i)
    if not numeric or 1 not in numeric:
        return
    ordered_axis = bool(ORDERED.search(head[0]))
    kind = "bar"
    if hint == "table" or (not hint and "精确" in q):
        kind = "table"
    elif (
        re.search(r"下限|lower|ci_low", " ".join(head[2:]), re.I)
        and len(head) == 4
        and numeric[-3:] == [1, 2, 3]
        and re.search(r"上限|upper|ci_high", head[3], re.I)
        and re.search(r"下限|lower|ci_low", head[2], re.I)
    ):
        if all(low <= v <= high for v, low, high in zip(*cols[1:])):
            kind = (
                "event"
                if re.search(r"事件期|事件研究|event time", q + " " + head[0], re.I)
                else "interval"
            )
        else:
            kind = "table"
            source += " · 区间上下限与点估计不一致"
    elif re.search(r"置信区间|误差线|置信带", q):
        kind = "table"
        source += " · 缺少完整的区间上下限"
    elif hint == "heatmap" or (not hint and re.search(r"敏感性矩阵|参数敏感性", q)):
        kind = "heatmap" if len(head) > 2 else "table"
    elif hint == "scatter" or (not hint and re.search(r"相关关系|变量关系", q)):
        kind = "scatter" if 0 in numeric else "table"
    elif hint == "histogram":
        kind = "histogram" if len(head) == 2 else "table"
    elif hint != "bar" and (ordered_axis or (hint == "line" and 0 in numeric)):
        kind = "line"
    # Mixed text/metric columns carry controls (e.g. different pools or periods):
    # retain these columns in a table instead of implying comparability.
    if any(i not in numeric for i in range(1, len(head))):
        kind = "table"
    if len(set(cols[0])) != len(rows) and kind not in ("scatter", "histogram"):
        kind = "table"
    if (
        kind in ("line", "bar", "heatmap")
        and len(head) > 2
        and len({("%" in h) for h in head[1:]}) > 1
    ):
        kind = "table"
    if (
        kind in ("line", "bar", "heatmap")
        and sum(
            bool(re.search(metric, " ".join(head[1:]), re.I))
            for metric in ("RankIC", "ICIR", "Sharpe", "换手", "收益率", "净值")
        )
        > 1
    ):
        kind = "table"
    if (
        re.search("净值|回撤", q)
        and re.search("年度|年份|年度收益", " ".join(head))
        and not any("净值" in h or "回撤" in h for h in head)
    ):
        kind = "table"
        source += " · 年度汇总无法还原逐日净值与回撤"
    if re.search(
        r"(?:口径|区间|成本|股票池|样本期)(?:并不相同|不一致|不同)|不同(?:的)?(?:口径|股票池|样本期)",
        q,
    ):
        kind = "table"
        source += " · 实验口径有差异，须逐项核对"
    if kind == "line" or (kind == "bar" and ordered_axis):
        if 0 in numeric:
            cols = list(zip(*sorted(zip(*cols))))
        elif all(re.fullmatch(r"第?\d+轮", v) for v in cols[0]):
            cols = list(
                zip(*sorted(zip(*cols), key=lambda row: int(row[0].strip("第轮"))))
            )
        elif any(re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", v) for v in cols[0]):
            try:
                ordered = sorted(zip(*cols), key=lambda row: date.fromisoformat(row[0]))
                cols = list(zip(*ordered))
            except ValueError:
                kind = "table"
                source += " · 请核对日期格式和有效性"
    if (
        kind == "line"
        and len(head) == 3
        and re.search("相对|对比|比较", q)
        and re.search("股价|收盘价|净值", head[1])
        and re.search("基准|指数|沪深300|中证500", head[2])
        and not re.search("收益率|涨跌|超额|%", head[1] + head[2])
        and all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(v)) for v in cols[0])
        and all(v > 0 for col in cols[1:] for v in col)
    ):
        ordered = list(zip(*cols))
        base_stock, base_bench = ordered[0][1:]
        return dict(
            kind="line",
            title="个股或策略与基准的同期相对表现",
            columns=[head[0], head[1] + "（起点=1）", head[2] + "（起点=1）"],
            rows=[
                [day, stock / base_stock, bench / base_bench]
                for day, stock, bench in ordered
            ],
            source=source + " · 按共同首日归一化，复权和分红口径沿用原表",
        )
    return dict(
        kind=kind,
        title=" · ".join(head[:3]),
        columns=head,
        rows=list(map(list, zip(*cols))),
        source=source,
    )


def select(root, history, answer, attachments=(), hint=None):
    if not history or history[-1].get("role") != "user":
        return []
    user = history[-1]
    q = str(user.get("text", ""))[:32000]
    requested = next((k for k, pattern in FORMATS.items() if re.search(pattern, q)), "")
    explicit = bool(requested or EXPLICIT.search(q))
    if SKIP.search(q) or (TEXT_ONLY.search(q) and not explicit):
        return []
    # Respect an explicitly stated ongoing preference, without inheriting the last chart.
    preferences = [
        m["text"]
        for m in history[-30:]
        if m.get("role") == "user" and re.search(r"以后|今后|默认", m["text"])
    ]
    if preferences and SKIP.search(preferences[-1]) and not explicit:
        return []
    if not isinstance(hint, dict):
        hint = {}
    form = requested or hint.get("kind")
    if not isinstance(form, str) or (form not in FORMATS and form != "none"):
        form = ""
    if form == "none" and not explicit:
        return []
    if form == "none":
        form = ""
    if form == "flow" and (
        requested == "flow"
        or (not explicit and re.search(r"流程|机制|步骤|算法|路径", q))
    ):
        steps = hint.get("steps")
        if (
            hint.get("kind") == "flow"
            and isinstance(steps, list)
            and 2 <= len(steps) <= 9
        ):
            remaining = answer.get("text", "")
            for step in steps:
                if not isinstance(step, str) or not step.strip() or len(step) > 60:
                    break
                _, found, remaining = remaining.partition(step)
                if not found:
                    break
            else:
                return [
                    dict(
                        kind="flow",
                        title="回答中的流程",
                        steps=steps,
                        source="本轮回答中的步骤示意",
                    )
                ]
        if requested == "flow":
            return [
                dict(
                    kind="missing",
                    title="流程图材料不足",
                    source="需要正文中按顺序列出的 2–9 个简短步骤。",
                )
            ]
    shared = bool(explicit or COMPARE.search(q) or form)
    charts = []
    if shared:
        for text, source in [
            (q, "本轮用户提供的数据"),
            *(
                (
                    str(a.get("text", "")),
                    "本轮附件 · "
                    + str(a.get("name", ""))[:100]
                    + ("（仅附件节选）" if a.get("truncated") else ""),
                )
                for a in attachments
            ),
        ]:
            if re.search("示意|假设数据|模拟数据|仅用于展示", text + " " + q):
                source += "（示例数据）"
            for head, rows in table_groups(text):
                chart = dataset(q, head, rows, source, form)
                if chart:
                    charts.append(chart)
                if len(charts) >= 6:
                    return charts
        if (
            not charts
            and re.search("rankic", q, re.I)
            and not re.search(r"ICIR|Sharpe|换手|收益率|回撤|净值", q, re.I)
        ):
            pairs = re.findall(
                r"(?<![\w.-])([A-Za-z][A-Za-z0-9_-]{0,24})[ \t]*(?:[:：=]|\s)[ \t\r\n]*([+-]?(?:0?\.\d+|1\.0+))(?![\d%])",
                q,
            )
            pairs = [
                (k, v)
                for k, v in pairs
                if k.lower() not in {"rankic", "icir", "sharpe"}
            ]
            if 2 <= len(pairs) <= 40 and len({k for k, _ in pairs}) == len(pairs):
                source = "本轮用户提供的 RankIC（未核验实验口径）"
                if re.search("示例|示意|假设|模拟|仅用于展示", q):
                    source += " · 示例数据"
                chart = dataset(q, ["模型", "RankIC"], pairs, source, form)
                if chart:
                    charts.append(chart)
    from . import stock_benchmarks
    if not charts and (stock_benchmarks.requested(q) or re.search(
        r"走势|股价|均线|行情|风险|表现|分析|回撤|收盘价|日线|收益率|涨跌幅|波动率|成交量|成交额|(?i:MA\d+)", q
    )):
        from .observation_refs import read

        refs = list(user.get("observationRefs", []))
        if user.get("childRole") == "stock-inquiry":
            refs.extend(r for r in answer.get("observationRefs", []) if r not in refs)
        for ref in refs[:6]:
            try:
                row = read(root, ref["taskId"])
            except (KeyError, OSError, ValueError):
                continue
            if row["ref"] != ref:
                continue
            report = row["snapshot"].get("report", {})
            points = report.get("chart", [])
            windows = report.get("windows", [{"count":len(points), "label":""}])
            for window in windows:
                n = window["count"]
                comparison=window.get("comparison")
                if comparison and stock_benchmarks.requested(q):
                    charts.append(comparison["chart"])
                    if len(charts)>=6:
                        return charts[:6]
                    if not re.search("成交[量额]|收盘价|股价", q):
                        continue
                if not 2 <= n <= len(points):
                    continue
                series = points[-n:]
                source = f"日频归档 {report['code']} · {report['run']} · 截至 {series[-1]['date']}"
                if "raw_close" in series[-1]:
                    source += " · 区间末事件前复权"
                if not comparison and re.search("相对|基准|超额", q):
                    source += " · 仅有个股价格，缺同期基准"
                title = report["name"] + (" · "+window["label"] if window["label"] else "")
                if re.search("走势|股价|收盘|回撤|风险|波动率|均线|收益|涨跌|(?i:MA)",q) or not re.search("成交[量额]",q):
                    charts.append(dict(kind="price", title=title+" · 收盘价",
                        columns=["日期","收盘价"], rows=[[v["date"],v["close"]] for v in series],
                        source=source))
                for field,caption in (("volume","成交量（股）"),("amount","成交额（元）")):
                    if caption[:3] in q and all(v.get(field) is not None for v in series):
                        charts.append(dict(kind="bar",title=title+" · "+caption,
                            columns=["日期",caption], rows=[[v["date"],v[field]] for v in series],
                            source=source.split(" · 区间末事件前复权")[0]))
                if len(charts)>=6:
                    return charts[:6]
    if shared and not charts:
        evidence = answer.get("factorEvidence") or []
        rows = [
            [
                x["row"]["run_id"],
                x.get("universe"),
                x["row"].get("metric_start"),
                x["row"].get("metric_end"),
                x["row"].get("rankic"),
                x["row"].get("icir"),
            ]
            for x in evidence
        ]
        if rows:
            charts.append(
                dict(
                    kind="table",
                    title="引用实验的评价口径",
                    columns=["实验", "股票池", "起日", "止日", "RankIC", "ICIR"],
                    rows=rows,
                    source="本条回答引用的冻结实验记录",
                )
            )
    if not charts and shared and user.get("childRole") != "factor-iteration":
        ids = re.findall(r"\bws_\d{8}_\d{6}_[a-f0-9]{6}\b", q)
        if len(set(ids)) == 1:
            try:
                charts.extend(run_charts(root, ids[0], q))
            except (OSError, ValueError, KeyError, TypeError):
                pass  # Unreadable or unverifiable evidence cannot support a chart.
    if charts:
        if form == "table":
            for chart in charts:
                chart["kind"] = "table"
        return [c for c in charts if c]
    teaching = re.search(
        r"演示|举例|教学|模拟|直观|敏感性|均值回归|持续性|收敛|冲击响应|均衡调整|抽样分布|龙格|参数.*影响",
        q,
    )
    if (
        teaching
        and requested in ("", "line", "histogram")
        and not re.search(r"真实|实际|实测|复现论文|历史走势|实盘|归档|回测|附件", q)
    ):
        for kind, pattern in [
            ("garch", "GARCH"),
            ("newton", "Newton|牛顿法"),
            ("irf", "IRF|脉冲响应"),
            ("ecm", "ECM|误差修正"),
            ("runge", "Runge|龙格"),
            ("sampling", "抽样分布"),
            ("valuation", "市盈率|PE估值|EPS"),
            ("cost", "交易成本|成本敏感性"),
        ]:
            if re.search(pattern, q, re.I):
                return [
                    dict(
                        kind=kind,
                        title=TEACH[kind],
                        source="教学情景 · 使用图中标明的假设",
                    )
                ]
    if explicit:
        source = "请提供带列名、单位和评价区间的数据表，或引用具体的实验编号。"
        if re.search(r"净值|回撤", q):
            source = "请提供日期与逐日净值，或引用含完整成交账本的实验编号。"
        elif re.search(r"股价|行情|均线|个股|基准|收盘价", q):
            source = "请提供日期与收盘价，或引用日频问股归档。相对表现还需同期基准。"
        elif re.search(r"因子|RankIC|ICIR", q, re.I):
            source = (
                "请提供因子或轮次、指标值及样本期、股票池、成本口径，或引用实验编号。"
            )
        return [dict(kind="missing", title="绘图材料不足", source=source)]
    return []


def run_charts(root, rid, q):
    path = Path(root) / rid / "report_snapshot.json"
    if not path.is_file() or path.stat().st_size > 64_000_000:
        return []
    snap = json.loads(path.read_text(encoding="utf8"))
    mem = snap.get("research_memory") or {}
    if (
        snap.get("runId") != rid
        or snap.get("kind") != "prescreen"
        or snap.get("demo")
        or snap.get("evaluated") is not True
        or mem.get("phase") != "exploration"
        or mem.get("holdout_touched") is not False
        or mem.get("feedback_allowed") is not True
    ):
        return []
    out = []
    journal = (snap.get("portfolio_execution") or {}).get("trade_journal") or {}
    if journal.get("complete") is True:
        from .trade_journal import validate_journal

        validate_journal(journal)
        daily = journal["daily"]
        if 1 < len(daily) <= 12000 and daily[0]["begin_equity_cents"] > 0:
            base = peak = daily[0]["begin_equity_cents"]
            rows = []
            for d in daily:
                val = d["equity_cents"]
                peak = max(peak, val)
                rows.append([d["date"], val / base, 100 * (val / peak - 1)])
            out.append(
                dict(
                    kind="nav",
                    title="策略净值与回撤",
                    columns=["日期", "净值", "回撤 (%)"],
                    rows=rows,
                    source=rid + " · 已核对成交账本 · " + journal["sha256"][:12],
                )
            )
    means = (snap.get("metrics") or {}).get("group_means")
    if (
        isinstance(means, list)
        and 2 <= len(means) <= 20
        and all(type(v) in (int, float) and math.isfinite(v) for v in means)
    ):
        out.append(
            dict(
                kind="bar",
                title="因子分组平均收益",
                columns=["分组", "平均收益"],
                rows=[[f"G{i + 1}", v] for i, v in enumerate(means)],
                source=rid + " · 预筛报告（按因子值从低到高）",
            )
        )
    ic = (snap.get("series") or {}).get("ic20")
    if (
        isinstance(ic, list)
        and 2 <= len(ic) <= 12000
        and all(
            isinstance(p, dict)
            and isinstance(p.get("d"), str)
            and type(p.get("v")) in (int, float)
            and math.isfinite(p["v"])
            for p in ic
        )
    ):
        out.append(
            dict(
                kind="line",
                title="滚动 RankIC · 报告采样点",
                columns=["日期", "最近至多 20 个有效日的平均 RankIC"],
                rows=[[p["d"], p["v"]] for p in ic],
                source=rid + " · 探索期描述性诊断，使用报告保存的日期和采样值",
            )
        )
    requested = {
        kind
        for kind, pattern in (
            ("nav", "净值|回撤"),
            ("bar", "分组|分层"),
            ("line", "RankIC|滚动IC"),
        )
        if re.search(pattern, q, re.I)
    }
    return [chart for chart in out if not requested or chart["kind"] in requested]


def read_saved(db_path, sid, mid):
    if not re.fullmatch(r"chat_[a-zA-Z0-9_-]{1,90}", sid) or not re.fullmatch(
        r"m_[a-f0-9]{12}", mid
    ):
        return []
    with closing(
        sqlite3.connect(
            Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, timeout=3
        )
    ) as db:
        row = db.execute("SELECT body FROM sessions WHERE id=?", (sid,)).fetchone()
    if not row:
        return []
    return next(
        (
            m.get("charts", [])
            for m in json.loads(row[0]).get("messages", [])
            if m.get("id") == mid and m.get("role") == "assistant"
        ),
        [],
    )
