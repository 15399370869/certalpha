"""Eligibility for NEW factor research. Never reinterpret archived results."""
from __future__ import annotations

import math
import re

from .evaluation_protocol import content_hash, default_protocol_ref, get_protocol

WS_PROTOCOL_VERSION = "v2.7"


def current_policy():
    from .factor_window import SIGNAL_VERSION, SCORE_VERSION
    from .portfolio_execution import IMPACT_INPUT_VERSION, execution_cost_hash

    execution = default_protocol_ref("portfolio")
    protocol = get_protocol(execution)
    return dict(workspace=WS_PROTOCOL_VERSION, signal=SIGNAL_VERSION, score=SCORE_VERSION,
                impact=IMPACT_INPUT_VERSION, execution=execution, execution_hash=content_hash(protocol),
                cost=execution_cost_hash(protocol), attribution="csmar-four-legs-v1")


def denial(row, snap, context, policy):
    """Called after the exploration and label checks. Do not trust history summaries alone."""
    fp = snap.get("fingerprints") or {}
    version = fp.get("protocol_version")
    if version != policy["workspace"] or context["protocol_version"] != version:
        label = version if re.fullmatch(r"v[0-9.]{1,12}", str(version)) else "版本未知"
        return f"实验版本不匹配（{label}）"
    memory = snap.get("research_memory") or {}
    comparison = memory.get("comparison") or {}
    factor = snap.get("factor") or {}
    data = snap.get("data") or {}
    if (snap.get("kind") != "prescreen" or snap.get("status") != row.get("status")
            or any(x.get("demo") or x.get("evaluation_only") or x.get("evaluated") is not True
                   for x in (row, snap))
            or row.get("research_memory", memory) != memory or row.get("factor") != factor
            or fp.get("real_byte_verified") is not True
            or any(not re.fullmatch("[0-9a-f]{64}", str(fp.get(k))) for k in ("code","data","protocol"))
            or (context["code_version"], context["data_version"]) != (fp["code"], fp["data"])
            or comparison.get("source") not in ("csmar","static")
            or comparison.get("source") != factor.get("data_source")
            or comparison.get("pool") != "standalone_prescreen"
            or (comparison["source"] == "csmar" and factor.get("universe") not in (None,"",data.get("universe")))
            or comparison.get("universe") != data.get("universe")
            or comparison.get("protocol") != content_hash(get_protocol(default_protocol_ref("prescreen")))
            or not comparison.get("policy")
            or comparison.get("policy") != (snap.get("prescreen_selection") or {}).get("policy_hash")
            or memory.get("metric_keys") != ["rankic", "icir"]):
        return "实验快照或协议不一致"
    window = data.get("signal_window") or {}
    metrics = snap.get("metrics") or {}
    if (window.get("version") != policy["signal"]
            or window.get("input_start") != data.get("start")
            or window.get("evaluation_start") != metrics.get("eval_window_start")
            or (data.get("signal_quality") or {}).get("ic_consistent") is not True):
        return "预热、逐日成分或 IC 校验不符"
    params = factor.get("params") or {}
    sign = params.get("direction")
    if (type(sign) is not int or sign not in (-1, 1)
            or factor.get("direction", sign) != sign
            or metrics.get("direction_declared") is not True
            or metrics.get("score_basis") != policy["score"]
            or type(metrics.get("selection_sign")) is not int or metrics["selection_sign"] != sign):
        return "选股方向未声明或不一致"
    for key in ("rankic", "icir"):
        value = metrics.get(key)
        if (type(value) not in (int, float) or not math.isfinite(value)
                or type(metrics.get("raw_" + key)) not in (int, float)
                or metrics.get("raw_" + key) != sign * value
                or (row.get("metrics") or {}).get(key, value) != value):
            return "选股方向与指标不一致"
    # _scope sets this only after validate_journal has reconciled the full book.
    port = snap.get("portfolio_execution") or {}
    journal = port.get("trade_journal") or {}
    identity = journal.get("identity") or {}
    cost = context.get("cost_assumption") or {}
    if (not cost.get("journal_sha256") or cost["journal_sha256"] != journal.get("sha256")
            or cost.get("cost_hash") != policy["cost"]
            or identity.get("impact_input_version") != policy["impact"]
            or any(x.get("protocol_ref") != policy["execution"]
                   or x.get("protocol_hash") != policy["execution_hash"] for x in (port, identity))
            or journal.get("initial_date") != window.get("evaluation_start")
            or not journal.get("dates") or journal["dates"][-1] != data.get("end")):
        return "交易成本、波动率或执行账本不匹配"
    design = params.get("trading_design")
    if design is not None:
        from .trading_design import validate_design
        if identity.get("trading_design_hash") != content_hash(validate_design(design)):
            return "交易设计与执行账本不一致"
    return ""


def complete_attribution(path, raw, snap):
    from .style_evidence import for_snapshot

    evidence = for_snapshot(path, raw, snap) or {}
    return (evidence.get("status") == "computed" and evidence.get("version") == 1
            and evidence["coverage"]["matched"] > 0
            and all(re.fullmatch("[0-9a-f]{64}", str(leg.get("journal_hash")))
                    for leg in evidence["legs"].values()))
