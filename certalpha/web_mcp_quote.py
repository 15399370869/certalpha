"""On-demand A-share quotes from the vendor's hosted MCP tools."""
from datetime import datetime, timezone
import re

from .hithink_increment import envelope
from .web_market_data import SHANGHAI, validate_snapshot

CODE = re.compile(r"[0-9]{6}\.(?:SH|SZ|BJ)")
PRICE_TOOL = "get_a_share_prices_snapshot"


class QuoteUnavailable(ValueError):
    pass


def mcp_call(domain, tool, arguments):
    from scripts.collect_hithink_d2_increment import MCP
    try:
        client = MCP(domain)
        try:
            return envelope(client.call(tool, arguments))
        finally:
            client.session.close()
    except Exception as exc:
        # Vendor errors can contain request details. Keep credentials server-side.
        raise QuoteUnavailable("同花顺 MCP 查询失败，请核对服务端连接和行情权限后重试。") from exc


def quote(query):
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 40:
        raise ValueError("请输入股票简称、六位代码或带交易所后缀的代码。")
    query = query.strip().upper()
    catalog = mcp_call("meta", "get_meta_tickers_search", {"q":query, "asset_type":"a-share", "limit":12})
    matches = {}
    for item in catalog["data"].get("item") or []:
        code = item.get("thscode", "")
        if item.get("asset_type") == "a-share" and CODE.fullmatch(code):
            matches[code] = {"thscode":code, "name":item.get("name") or code}
    exact = [v for k, v in matches.items() if query in (k, k[:6], v["name"].upper())]
    options = exact or list(matches.values())
    if not options:
        raise ValueError("没有找到匹配的 A 股，请核对简称或代码。")
    if len(options) > 1:
        return {"choices":options}
    stock = options[0]
    raw = mcp_call("a-share", PRICE_TOOL, {"thscodes":stock["thscode"]})
    received = datetime.now(timezone.utc)
    try:
        result = validate_snapshot(raw, [stock["thscode"]], received.astimezone(SHANGHAI).date().isoformat(),
                                   now=received, allow_older=True)
    except (ValueError, KeyError, TypeError, OverflowError, OSError, AttributeError) as exc:
        raise QuoteUnavailable("同花顺快照缺少可核验的报价、时间或证券身份。") from exc
    return {**stock, "quote":result["items"][0], "ready_at":result["provider_ready_at"],
            "received_at":received.isoformat(), "age_seconds":result["provider_age_seconds"],
            "source":"同花顺 MCP", "tool":PRICE_TOOL, "request_id":result["request_id"]}
