"""Keep optional style diagnostics out of the execution and report import paths."""
import hashlib
import json


def unavailable(reason):
    return {"status": "unavailable", "reason": reason[:320]}


def for_run(scores, panel, actions, design, original, data_source, *, history_panel=None):
    if data_source != "csmar" or "universe_member" not in panel:
        return unavailable("缺少同源的逐日股票池、行业和流通市值")
    # The worker has already required the original execution evidence. Only
    # isolate optional attribution here, including import and JSON failures.
    try:
        from .style_attribution import compute

        result = compute(scores, panel, actions, design, original, history_panel=history_panel)
        return _checked(result, {"portfolio_execution": original}) or unavailable("未取得归因结果")
    except (ValueError, KeyError, OSError, ArithmeticError) as exc:
        return unavailable(str(exc) or type(exc).__name__)
    except Exception as exc:
        return unavailable(f"行业与市值归因计算失败（{type(exc).__name__}）")


def load_archived(path, snapshot_bytes):
    try:
        saved = json.loads(path.with_name("style_attribution.json").read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError):
        return unavailable("历史归因文件无法校验，请重新补算")
    if not isinstance(saved, dict):
        return unavailable("历史归因文件结构异常，请重新补算")
    if saved.get("snapshot_sha256") != hashlib.sha256(snapshot_bytes).hexdigest():
        return unavailable("原报告已变更，旧归因未匹配当前快照")
    result = saved.get("result")
    if not isinstance(result, dict) or result.get("status") not in ("computed", "partial", "unavailable"):
        return unavailable("历史归因结果格式异常，请重新补算")
    return result


def for_snapshot(path, raw, snapshot):
    """Check inline and sidecar evidence without importing the calculation engine."""
    inline = _checked(snapshot.get("style_attribution"), snapshot)
    if inline and inline["status"] == "computed":
        return inline
    extra = _checked(load_archived(path, raw), snapshot)
    if extra and extra["status"] == "computed":
        return extra
    if inline and inline["status"] == "partial":
        return inline
    return extra or inline


def _checked(result, snapshot):
    if result is None:
        return None
    try:
        if result["status"] == "unavailable" and isinstance(result.get("reason"), str):
            return unavailable(result["reason"])
        port = snapshot["portfolio_execution"]
        if (result["base_journal"] != port["trade_journal"]["sha256"]
                or result["protocol"] != port["protocol_hash"]):
            return unavailable("归因与原始成交账本或协议不匹配，请重新补算")
        journal = port["trade_journal"]
        dates, legs = result["dates"], result["legs"]
        if (result["status"] not in ("computed", "partial")
                or dates != [journal["initial_date"], *journal["dates"]]
                or not isinstance(legs, dict)
                or set(legs) != {"raw", "industry", "size", "joint"}):
            raise ValueError
        for key in ("eligible", "matched", "missing_industry", "missing_size"):
            if type(result["coverage"][key]) is not int:
                raise ValueError
        if result["status"] == "computed":
            for key in ("industry", "size", "remaining"):
                if type(result["effects"][key]) not in (float, int):
                    raise ValueError
        elif "effects" in result:
            raise ValueError
        for leg in legs.values():
            if not isinstance(leg, dict):
                raise ValueError
            if "net" not in leg and result["status"] == "partial" and isinstance(leg.get("reason"), str):
                continue
            if (not isinstance(leg["nav"], list) or len(leg["nav"]) != len(dates)
                    or type(leg["ic_dates"]) is not int):
                raise ValueError
            values = [leg["net"], leg["gross"], leg["drawdown"], leg["turnover"], *leg["nav"]]
            if leg.get("rankic") is not None:
                values.append(leg["rankic"])
            if any(type(v) not in (float, int) for v in values):
                raise ValueError
        json.dumps(result, allow_nan=False)
        return result
    except (KeyError, TypeError, ValueError, RecursionError):
        return unavailable("历史归因证据不完整或格式异常，请重新补算")
