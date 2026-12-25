"""Plan read-only stock questions and evaluate requested windows on archived closes."""
import math
import statistics
import re
from datetime import date, datetime, timedelta

from . import chat_quote, stock_benchmarks

DATE = re.compile(r"(?<!\d)(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})[日号]?")
HISTORY = re.compile(r"昨天|昨日|前天|前日|上周|上星期|上个月|上月|去年|前一交易日|上个交易日|历史|截至当时|回到当时|\d{4}[-/.年]|\d{1,2}月\d{1,2}日")
WINDOW = re.compile(r"(?<![\d.])(\d{1,4}|[一二两三四五六七八九十百]+)\s*(?:个?交易日|日|天)(?![号线])")
CALENDAR = re.compile(r"今年以来|年初至今|本年以来|(?:过去|最近|近)\s*([一二两三四五六七八九十百\d]+)\s*个?月")
MA = re.compile(r"(?<![a-z])MA\s*(\d{1,4})(?!\d)",re.I)
SECTIONS = (
    (r"成交|量能|走势|行情|表现|区间|涨跌|收盘|涨了|跌了", "行情与区间表现"),
    (r"风险|回撤", "风险与数据边界"),
    (r"基本面|业绩|利润|营收|财报", "基本面"),
    (r"估值|市盈率|市净率|(?<![A-Z])P[EB](?![A-Z])", "估值"),
    (r"公告|事件", "公告与事件"),
    (r"均线|技术|MACD|RSI|布林|BOLL|MA\d+", "技术面"),
    (r"资金|融资|融券|两融", "资金面"),
)


def topics(question):
    return [title for pattern,title in SECTIONS if re.search(pattern,question,re.I)]


def route(question,history):
    """A previous quote can resolve an ellipsis, but cannot override a new topic."""
    past = bool(HISTORY.search(question))
    timed = stock_benchmarks.requested(question) or bool(WINDOW.search(DATE.sub("",question)) or CALENDAR.search(question) or MA.search(question) or "波动率" in question)
    live = bool(re.search(r"现价|最新价|当前股价|实时报价|实时|(?:今天|今日|当前).{0,6}(?:行情|价格|走势|涨跌)|盘中|分时|买盘|卖盘|量比|换手率|主力净流入|资金流向|快照|market_snapshot",question,re.I))
    quote = chat_quote.matches(question,history)
    daily = (past or timed or bool(set(topics(question))-{"行情与区间表现","资金面"})
             or bool(re.search(r"资金面|融资|融券|两融|收盘|最近|近期|走势|技术面|基本面",question)))
    if not daily:
        return quote, not quote
    return bool(quote and live and not past and not chat_quote.NO_SNAPSHOT.search(question)), True


def followup(question):
    # Reject unrecognised names and requests to change symbols, even with a known suffix.
    stripped = stock_benchmarks.REQUEST.sub("", DATE.sub("",question))
    stripped = CALENDAR.sub("", WINDOW.sub("",_expand_units(stripped)))
    return bool(re.fullmatch(
        r"(?:那|再|看看|看|给我|帮我|分析|请|继续|说说|截至|相对|相比|跟|比|同期|同一|它|这只股票|这只股|这只|该股|的|呢|一下|什么|多少|是|"
        r"收益率|波动率|年化|对比|比较|成交额|涨跌幅|风险|走势|成交量|基本面|均线|估值|最大|回撤|怎么样|如何|有什么|怎样|了|和|与|、|/|最近|过去|近|"
        r"上周|昨日|昨天|前天|收盘价?|最新价|现价|今天|今日|实时|行情|股价|当前|现在|价格|"
        r"财报|业绩|营收|利润|盈利|融资|两融|资金面|公告|市盈率|市净率|技术面|MACD|RSI\d*|MA\d+|布林带|PE|PB|[，。？?\s])+",
        stripped,re.I))


def previous_symbol(history):
    for message in reversed(history):
        if message.get("role")!="assistant" or message.get("childRole")!="stock-inquiry":
            continue
        refs=message.get("observationRefs") or []
        codes=refs[0].get("stocks",[]) if refs else message.get("stockCodes",[])
        if not codes:
            text=chat_quote.previous_quote([message])
            codes=list(dict.fromkeys(s for s in chat_quote.CODE.findall(text) if "." in s))
        if len(codes)==1:
            return codes[0]
        # An ambiguous selection or an unresolved request must not reuse another stock.
        return None


def _expand_units(text):
    # A shared unit in “20、60、120日” belongs to each number.
    return re.sub(r"(?<![\d.])(\d{1,4})(?=(?:\s*(?:、|和|与|/)\s*\d{1,4})+\s*(?:交易日|日|天))",r"\1日",text)


def _request(question,today):
    from .intent_probe import _number
    dates=DATE.findall(question)
    text=_expand_units(DATE.sub("",question))
    windows=list(dict.fromkeys([_number(n) for n in WINDOW.findall(text)] +
                               [int(n) for n in MA.findall(text)]))
    spans=CALENDAR.findall(text)
    relative=re.findall(r"昨日|昨天|前天|前日|上周|上星期",text)
    if (len(windows)>6 or len(dates)+len(relative)>1 or len(spans)>1 or
            (spans and windows) or re.search(r"上个月|上月|去年|截至当时|回到当时|前一交易日|上个交易日",text)):
        raise ValueError("无法唯一确定区间，请核对截止日和窗口（最多六个）。")
    end=None
    if dates:
        try:
            end=date(*map(int,dates[0]))
        except ValueError:
            raise ValueError("指定日期无效，请核对年月日。") from None
    elif relative:
        if relative[0] in ("上周","上星期"):
            if windows or spans:
                raise ValueError("无法同时指定上周和滚动窗口。")
            monday=today-timedelta(days=today.weekday()+7)
            return monday+timedelta(days=6),monday,[],True
        end=today-timedelta(days=2 if relative[0] in ("前天","前日") else 1)
    elif HISTORY.search(question):
        raise ValueError("无法确定日期，请使用 YYYY-MM-DD。")
    return end,None,windows,False


def _series(report,end):
    bars=report.get("chart",[])
    if report.get("price_source"):
        from .stock_daily_review import archive_prices, ROOT
        target=min(report["date"],str(end)) if end else report["date"]
        run=ROOT/"certalpha_runs/market_tools/runs"/report["run"]
        if (run/"market_history.parquet").is_file():
            try:
                bars=archive_prices(run,report["code"],target)
            except (OSError,KeyError,TypeError,ValueError) as exc:
                raise ValueError("无法核实未复权日线或截至指定日的复权事件。") from exc
            if bars[-1]["date"]!=target and target==report["date"]:
                raise ValueError("原始日线与归档末日不一致。")
        elif end or "复权待核对" in report["price_source"]:
            raise ValueError("缺少可核实的未复权日线，无法还原历史价格。")
    if end:
        bars=[p for p in bars if p["date"]<=str(end)]
    if not bars:
        raise ValueError(f"{end or ''} 没有对应归档交易记录，无法用其他日期替代。")
    return bars


def _periods(report, question, today):
    from .intent_probe import _number
    end,start,windows,week=_request(question,today)
    bars=_series(report,end)
    if end and not week and bars[-1]["date"]!=str(end):
        raise ValueError(f"{end} 没有对应归档交易记录，无法用其他日期替代。")
    span=CALENDAR.search(question)
    if week:
        if bars[0]["date"]>str(start) or bars[-1]["date"]<str(end-timedelta(days=2)):
            raise ValueError(f"上周 {start} 至 {end} 的归档覆盖不足。")
        label=f"上周 {start} 至 {end}"
    if span:
        import pandas as pd
        last=date.fromisoformat(bars[-1]["date"])
        label=span[0]
        if span[1]:
            months=_number(span[1])
            if not 1<=months<=120:
                raise ValueError("月份范围无效。")
            start=(pd.Timestamp(last)-pd.DateOffset(months=months)).date()+timedelta(days=1)
        else:
            if not end and last.year!=today.year:
                raise ValueError("今年以来的日线覆盖不足。")
            start=last.replace(month=1,day=1)
    if start:
        points=[p for p in bars if p["date"]>=str(start)]
        if not points or (span and len(points)==len(bars)):
            raise ValueError(f"{label} 的归档覆盖不足，无法完整计算。")
        windows=[len(points)]
    if not windows:
        windows=[1] if end else [20]
    for n in windows:
        if not 1<=n<=len(bars):
            yield None,f"指定 {n} 日窗口无效或样本不足，归档仅有 {len(bars)} 个可用观测。",None
            continue
        title=label if start else (str(end) if n==1 and end else f"近 {n} 个交易观测日")
        yield bars[-n:],title,bars[-n-1] if len(bars)>n else None


def _prices(question,points,label,prior):
    prices=[float(p["close"]) for p in points]
    if not all(math.isfinite(v) and v>0 for v in prices):
        raise ValueError("所选区间有无效收盘价，无法核算。")
    start,end=points[0]["date"],points[-1]["date"]
    n=len(points)
    lines=[f"{label}（{start} 至 {end}，{n} 个收盘观测）"]
    if "raw_close" in points[-1]:
        lines.append(f"期末实际收盘（未复权）{points[-1]['raw_close']:,.2f} 元。")
        if n>1 or re.search("收益|涨跌|波动率",question):
            lines.append(f"区间指标按截至 {end} 的事件前复权价格计算。")
    else:
        lines.append(f"区间末归档收盘 {prices[-1]:,.2f} 元。")
    base=float(prior["close"]) if prior is not None else None
    if base is not None and (not math.isfinite(base) or base<=0):
        raise ValueError("基准收盘价无效。")
    if n>1 or re.search("收益|涨跌|涨了|跌了|波动率",question):
        if base is not None:
            lines.append(f"{n} 日涨跌幅 {prices[-1]/base-1:+.2%}（基准收盘日 {prior['date']}）。")
        else:
            lines.append(f"缺少前一收盘价，{n} 段收益样本不足。")
    if re.search("回撤|风险",question):
        if n<2:
            lines.append("单日收盘不足以计算区间最大回撤。")
        else:
            peak=prices[0]
            dd=0.
            for p in prices:
                peak=max(peak,p)
                dd=min(dd,p/peak-1)
            lines.append(f"区间内最大回撤 {dd:.2%}（按每日收盘和区间内此前最高收盘计算）。")
    if "波动率" in question:
        if base is None or n<2:
            lines.append(f"{n} 日波动率样本不足，需要前一收盘及至少两段收益。")
        else:
            changes=[b/a-1 for a,b in zip([base]+prices,prices)]
            sd=statistics.stdev(changes)
            from .execution_metrics import TRADING_DAYS
            lines.append(f"日波动率 {sd:.4%}，年化波动率 {sd*math.sqrt(TRADING_DAYS):.4%}"
                         f"（{n} 段简单收益的样本标准差，按 {TRADING_DAYS} 个交易日年化）。")
    if "均线" in question or MA.search(question):
        lines.append(f"MA{n}（收盘均线）{statistics.mean(prices):,.2f} 元。")
    for field,title,unit in (("volume","成交量","股"),("amount","成交额","元")):
        if title not in question and not (field=="volume" and re.search("量能|成交(?!量|额)",question)):
            continue
        values=[p.get(field) for p in points]
        if all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in values):
            lines.append(f"{title}合计 {sum(values):,.2f} {unit}，日均 {statistics.mean(values):,.2f} {unit}。")
        else:
            lines.append(f"{title}数据不完整，无法计算。")
    return "\n".join(lines)


def analyze(report,question,*,today=None):
    """Return the prose and the exact chart/evidence scope for one archived turn."""
    today=today or datetime.now(chat_quote.SHANGHAI).date()
    requested=topics(question)
    past=bool(HISTORY.search(question))
    timed=past or stock_benchmarks.requested(question) or WINDOW.search(question) or MA.search(question) or CALENDAR.search(question) or "波动率" in question
    lines=[]
    if timed:
        prefix=f"{report.get('name','')}（{report['code']}）"
        # Keep the publication instant (as_of) separate from the requested market date.
        scoped={k:report[k] for k in ("name","code","run","as_of","date") if k in report}
        scoped.setdefault("as_of",report.get("date"))
        scoped.update(chart=[],windows=[],sections=[],summary="")
        try:
            for points,label,prior in _periods(report,question,today):
                if points is None:
                    lines.append(prefix+label)
                    continue
                lines.append(prefix+_prices(question,points,label,prior))
                if len(points)>len(scoped["chart"]):
                    scoped["chart"]=points
                    scoped["date"]=points[-1]["date"]
                requested_window=dict(label=label,count=len(points),prior=prior if prior else None)
                if stock_benchmarks.requested(question):
                    from .stock_daily_review import ROOT
                    note, comparison=stock_benchmarks.compare(report,question,points,prior,ROOT)
                    lines.append(note)
                    if comparison:
                        requested_window["comparison"]=comparison
                scoped["windows"].append(requested_window)
        except (ValueError,TypeError,KeyError,ArithmeticError) as exc:
            scoped.update(chart=[],windows=[])
            return prefix+str(exc),scoped
        if not scoped["chart"]:
            return "\n\n".join(lines),scoped
        requested=[t for t in requested if t not in ("风险与数据边界","行情与区间表现")]
        if "技术面" in requested and not re.search(r"技术|MACD|RSI|布林|BOLL",question,re.I):
            requested.remove("技术面")
        if past and requested:
            lines.append("无法核实该历史时点的"+"、".join(requested)+"。")
            requested=[]
    else:
        lines.append(report["summary"])
        scoped=report
    for title in requested:
        for section in report.get("sections",[]):
            if title==section["title"]:
                lines.append(f"**{title}**（{section['source']}）\n"+"\n".join(f"- {k}：{v}" for k,v in section["rows"]))
                if timed:
                    scoped["sections"].append(section)
    text="\n\n".join(lines)
    if timed:
        scoped["summary"]=text
    return text,scoped


def answer(report,question,*,today=None):
    return analyze(report,question,today=today)[0]
