"""Render live quote replies exclusively from the validated snapshot for this turn."""
from datetime import datetime
from decimal import Decimal, InvalidOperation
import re

from .web_market_data import SHANGHAI

HEADER = "同花顺 A 股行情快照"
NO_DATA = "本轮未取得通过校验的同花顺行情快照，无法报告当前价格或相关指标。"
NEED_CODE = "请提供要查询的 A 股六位代码或完整证券代码，以便核对本轮行情。"
CODE = re.compile(r"(?<![0-9A-Z])([0-9]{6}(?:\.(?:SH|SZ|BJ))?)(?![0-9A-Z.])", re.I)
QUOTE = re.compile(r"行情|现价|最新价|股价|报价|涨跌幅|涨了多少|跌了多少|高开|低开|平开|买盘|卖盘|分时|[vV]\s*[型形]|资金流向|主力净流入|量比|换手率|(?:实时|当前|现在|今天|今日|盘中|最新).{0,10}(?:价|涨|跌|成交|走势|表现|强弱|支撑|股票)|(?:股票|这只股|该股).{0,8}(?:走势|怎么样|分析)")
RESEARCH = re.compile(r"回测|因子(?:公式|挖掘|表达式)|(?:生成|研究|构造|挖掘).{0,5}因子|论文|数据集|前视|全市场|交叉验证|接口实现|对账|回放|切换话题|换个话题")
OTHER_TIME = re.compile(r"昨日|昨天|前天|上周|上月|去年|历史|\d{1,2}[:：]\d{2}|\d{1,2}月\d{1,2}[日号]|\d{4}[/年.]\d")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
SNAPSHOT = re.compile(r"(?:调用|使用|通过|用|查询|获取)\s*`?market_snapshot\b|(?:今日|今天|实时|当前|最新)(?:行情)?快照", re.I)
NO_SNAPSHOT = re.compile(r"(?:不(?:要|用|必|需|想)?|别|禁止|无需)\s*(?:再)?(?:调用|使用|查询|获取|用)?\s*`?(?:market_snapshot|(?:今日|今天|实时|当前|最新)?(?:行情)?快照)", re.I)
OMIT_HISTORY = re.compile(r"(?:不要|无需|不必|别|不)(?:填写?|传入?|指定|使用|带上?)历史日期")


def previous_quote(history):
    previous = next((m for m in reversed(history) if m.get("role") == "assistant"), {})
    text = previous.get("content") or previous.get("text") or ""
    return text if (text.startswith((HEADER, NO_DATA, NEED_CODE))
                    or "get_a_share_prices_snapshot" in text) else ""


def matches(question, history):
    previous = previous_quote(history)
    if NO_SNAPSHOT.search(question):
        return False
    if CODE.search(question) and SNAPSHOT.search(question):
        return not re.search(r"接口实现|实现代码|单元测试|示例代码|如何调用|怎么调用", question)
    if RESEARCH.search(question) and not re.search(r"实时行情|最新价|当前股价", question):
        return False
    if QUOTE.search(question):
        return True
    # Elliptical follow-ups ("大胆猜一下") carry the same evidence boundary.
    # Explicit research requests above still enter the ordinary research flow.
    if previous:
        return True
    if re.search(r"分析|走势|价格|强弱|看涨|看跌|反转|支撑|阻力|预测|能买吗|多少钱|多少了|怎么样", question):
        return bool(CODE.search(question) or any(s["name"] and s["name"] in question for s in stock_catalog()))
    return False


def stock_catalog():
    from .stock_daily_review import ROOT, archive, load
    base = ROOT / "certalpha_runs/market_tools"
    try:
        return archive(base / "runs" / load(base / "active.json")["run_id"])
    except (OSError, ValueError, KeyError):
        return []


def requested_codes(question, history):
    codes = list(dict.fromkeys(CODE.findall(question.upper())))
    # The published local security master supplies identifiers only. Every price
    # still comes from a fresh, date- and identity-checked provider response.
    if not codes or any("." not in code for code in codes):
        stocks = stock_catalog()
        if codes:
            lookup = {s["code"].split(".")[0]: s["code"] for s in stocks}
            codes = [lookup.get(c, c) for c in codes]
        else:
            codes = list(dict.fromkeys(s["code"] for s in stocks if s["name"] and s["name"] in question))
    if not codes and re.match(r"^(?:请|那么|那|所以|看看|分析|再查|刷新|继续|\s)*(?:它|该股|这只|这支|刚才|上面|$)", question) and not re.search(r"换成|改看|换一只|另一只", question):
        codes = list(dict.fromkeys(c for c in CODE.findall(previous_quote(history)) if "." in c))
    return codes if 1 <= len(codes) <= 10 and all("." in c for c in codes) else []


def render(result, *, compact=False):
    if result["status"] != "PASS" or not result["items"]:
        raise ValueError("快照未通过校验")
    ready = datetime.fromisoformat(result["provider_ready_at"]).astimezone(SHANGHAI)
    label = "整批就绪" if compact else "供应商整批就绪时间"
    lines = [HEADER, f"{label} {ready:%Y-%m-%d %H:%M:%S}（北京时间）"]
    if result.get("received_at"):
        received = datetime.fromisoformat(result["received_at"]).astimezone(SHANGHAI)
        fmt = "%H:%M:%S" if compact and received.date() == ready.date() else "%Y-%m-%d %H:%M:%S"
        lines.append(f"获取时间 {received.strftime(fmt)}（北京时间）")
    lines.append("行情所属交易日未核实。" + ("" if compact else "获取和就绪时间均不能证明成交日期。"))
    for row in result["items"]:
        def numeric(field):
            return Decimal(str(row[field]))

        last, prev, opening, low, high = map(numeric, ("last_price", "prev_price", "open_price", "low_price", "high_price"))
        if compact:
            lines.append(f"**{row['thscode']}** 最新价 {last:,.2f} 元，涨跌幅 {numeric('price_change_ratio_pct'):+.2f}%。")
            continue
        direction = "高开" if opening > prev else "低开" if opening < prev else "平开"
        lines.extend([f"**{row['thscode']}**", f"最新价 **{last:,.2f} 元**，昨收 {prev:,.2f} 元，"
                      f"涨跌额 {numeric('price_change'):+,.2f} 元，涨跌幅 {numeric('price_change_ratio_pct'):+.2f}%。",
                      f"开盘 {opening:,.2f} 元（较昨收{direction}），日内最低 {low:,.2f} 元，最高 {high:,.2f} 元。"])
        if high > low:
            lines.append(f"最新价在当日已观察区间从低到高的 {(last-low)/(high-low)*100:.1f}% 处。")
        for field, label, unit in (("volume", "成交量", "股"), ("turnover", "成交额", "元")):
            try:
                value = numeric(field)
            except (KeyError, InvalidOperation):
                continue
            if value.is_finite() and value >= 0 and (field != "volume" or value == value.to_integral_value()):
                lines.append(f"{label} {value:,f} {unit}。")
    if not compact:
        lines.append("本轮可核对的数据仅限以上字段。分时路径、买卖盘强弱及后续走势缺少对应证据。")
    return "\n\n".join(lines)


def request(question, history, fetch):
    dates = list(dict.fromkeys(DATE.findall(question)))
    if OTHER_TIME.search(OMIT_HISTORY.sub("", question)) or len(dates) > 1:
        return "此入口仅提供当前行情快照。指定时刻、历史路径和未来价格没有相应的快照证据。"
    codes = requested_codes(question, history)
    if not codes:
        return NEED_CODE + (" 当前只有快照证据，无法推断走势或交易动机。" if previous_quote(history) else "")
    reply = fetch(codes, dates[0] if dates else None)
    if re.search(r"星期|周几|北京时间|今天几号", question):
        now = datetime.now(SHANGHAI)
        clock = f"北京时间 {now:%Y-%m-%d} 星期{'一二三四五六日'[now.weekday()]}"
        reply = reply.replace(HEADER, HEADER + "\n\n" + clock, 1) if reply.startswith(HEADER) else reply + "\n\n" + clock
    if re.search(r"rank\s*ic", question, re.I) and re.search(r"解释|含义|是什么|什么意思", question):
        reply += "\n\n**RankIC** 衡量同一截面因子值与未来收益率的秩相关。"
    return reply
