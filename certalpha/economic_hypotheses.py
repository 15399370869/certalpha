"""Registered, signed time-series hypotheses. Signals are observed at the close."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Hypothesis:
    family: str
    name: str
    expression: str
    prediction: str


# Each leg uses the current session or an explicitly lagged observation.
DAY = "(close/open-1)"
GAP = "(open/delay(close,1)-1)"
RET = "(close/delay(close,1)-1)"
REL = "(volume/(ts_mean(volume,20)+1))"
NEG = f"(({RET}-abs({RET}))/2)"
POS = f"(({RET}+abs({RET}))/2)"
W = "{w}"
HYPOTHESES = {
    "gap_fade": Hypothesis("reversal","隔夜缺口回补",
        f"-ts_mean({GAP},{W})", "若隔夜卖压来自短期流动性需求，平均低开的股票随后应相对回升。"),
    "session_fade": Hypothesis("reversal","日内卖压反转",
        f"-ts_mean({DAY},{W})", "若盘中集中卖出造成暂时折价，日内跌幅更大的股票随后应回升。"),
    "absorbed_gap": Hypothesis("reversal","低开后的承接",
        f"ts_mean({DAY}-{GAP},{W})", "若盘中承接能消化隔夜卖压，日内表现相对隔夜更强的股票应延续修复。"),
    "turnover_shock": Hypothesis("reversal","放量冲击修复",
        f"-ts_mean({RET}*{REL},{W})", "若放量下跌包含强制卖出，成交量加权跌幅较大的股票应有更强的价格修复。"),
    "quiet_pullback": Hypothesis("reversal","缩量回调",
        f"-ts_mean({RET}/(1+{REL}),{W})", "若缩量回落的信息含量较低，低成交量日累积跌幅较大的股票应更易反弹。"),
    "inventory": Hypothesis("reversal","偏离成交量加权成本",
        "ts_sum(close*volume,{w})/((ts_sum(volume,{w})+1)*close)",
        "若近期成交成本构成价格锚，收盘价相对成交量加权收盘价较低的股票应回归。"),

    "skip_recent": Hypothesis("trend","跳过最近五日的趋势",
        "delay(close,5)/delay(close,{lag})", "若短期反转掩盖更慢的趋势，跳过最近五日后仍较强的股票应继续走强。"),
    "overnight_drift": Hypothesis("trend","隔夜信息延续",
        f"ts_mean({GAP},{W})", "若收盘后信息逐步消化，连续高开的股票应继续相对走强。"),
    "session_drift": Hypothesis("trend","日内需求延续",
        f"ts_mean({DAY},{W})", "若持续买入需求跨日执行，日内收益较强的股票应延续优势。"),
    "path_efficiency": Hypothesis("trend","路径效率",
        f"ts_sum({RET},{W})/(ts_sum(abs({RET}),{W})+0.000001)",
        "若持续定向交易比震荡上涨更有信息，单位价格波动对应的净涨幅越大，趋势越可持续。"),
    "breakout": Hypothesis("trend","接近前期高点",
        "close/ts_max(delay(close,1),{w})", "若投资者对历史高点存在锚定，接近或突破此前收盘高点的股票应延续上涨。"),
    "acceleration": Hypothesis("trend","收益加速",
        f"ts_mean({RET},{W})-delay(ts_mean({RET},{W}),{W})",
        "若新增信息逐步进入价格，相邻两段平均收益改善较大的股票应继续走强。"),

    "volume_dryup": Hypothesis("volume","交易关注降温",
        "-ts_mean(volume,{w})/(ts_mean(volume,40)+1)", "若拥挤交易消退后卖压缓解，近期成交量相对长期水平回落的股票应回升。"),
    "seller_exhaustion": Hypothesis("volume","下跌日成交衰减",
        f"-ts_mean((1-sign({RET}))*{REL},{W})",
        "若下跌时的成交需求逐渐衰竭，过去下跌日相对成交量负担较低的股票应占优。"),
    "buy_pressure": Hypothesis("volume","上涨与下跌成交差",
        f"ts_sum(sign({RET})*volume,{W})/(ts_sum(volume,{W})+1)",
        "若持续净需求推动价格，上涨日成交量相对下跌日更多的股票应继续走强。"),
    "volume_stability": Hypothesis("volume","成交量稳定性",
        "-ts_std(volume,{w})/(ts_mean(volume,{w})+1)",
        "若成交量突变反映投机拥挤，成交量变异系数较低的股票随后应有更稳健的表现。"),
    "illiquidity": Hypothesis("volume","价格冲击补偿",
        f"ts_mean(abs({RET})/(volume*close+1),{W})",
        "若流动性风险要求补偿，单位近似成交金额对应价格变化更大的股票应获得更高后续收益。"),
    "volume_feedback": Hypothesis("volume","价量共振回吐",
        f"-corr({RET},{REL},{W})", "若上涨伴随放量容易引起过度关注，收益与相对成交量相关性较弱的股票应占优。"),

    "downside_risk": Hypothesis("low_vol","下行半方差",
        f"-ts_mean({NEG}**2,{W})", "若尾部下跌风险持续，负收益平方均值较低的股票应相对抗跌。"),
    "lottery": Hypothesis("low_vol","极端上涨溢价回吐",
        f"-ts_max({RET},{W})", "若投资者过度追逐极端上涨，近期最大单日涨幅较小的股票应占优。"),
    "overnight_risk": Hypothesis("low_vol","隔夜跳空风险",
        f"-ts_std({GAP},{W})", "若隔夜不确定性引发风险折价，开盘缺口波动较小的股票应相对稳健。"),
    "intraday_risk": Hypothesis("low_vol","日内收益波动",
        f"-ts_std({DAY},{W})", "若盘中定价分歧会延续，日内收益波动较低的股票应相对稳健。"),
    "risk_compression": Hypothesis("low_vol","短期波动收缩",
        f"-ts_std({RET},{W})/(ts_std({RET},60)+0.000001)",
        "若短期风险回落意味着分歧消散，波动相对长期水平收缩的股票应占优。"),
    "upside_concentration": Hypothesis("low_vol","上涨集中度",
        f"-ts_sum({POS}**2,{W})/(ts_sum({POS},{W})**2+0.000001)",
        "若单次价格跳升难以持续，正收益分布在更多交易日的股票应占优。"),
}

# Registered context legs have the same definitions as Period.groups.
CONTEXTS = {
    "relative_volume": ("相对成交量","volume/ts_mean(volume,20)"),
    "volatility": ("价格波动","ts_std(close/delay(close,1),20)"),
    "liquidity": ("成交金额","ts_mean(volume*close,20)"),
}


def context_expression(context, side, timing="level"):
    expr = CONTEXTS[context][1]
    if timing == "shock":
        expr = f"({expr}-delay({expr},5))"
    elif timing == "prior":
        expr = f"delay({expr},5)"
    elif timing != "level":
        raise ValueError("invalid state timing")
    return f"-({expr})" if side == "low" else expr


def hypothesis_for(key):
    if isinstance(key,str) and key.startswith("source_"):
        from .research_v218 import NEW
        if key not in NEW:
            raise ValueError("unregistered source mechanism")
        return NEW[key]
    if key in HYPOTHESES:
        return HYPOTHESES[key]
    parts=key.split(":")
    timing="level"
    if len(parts)==5 and parts[-1] in ("prior","shock"):
        timing=parts.pop()
    if (len(parts)!=4 or parts[0]!="interaction" or parts[1] not in HYPOTHESES
            or parts[2] not in CONTEXTS or parts[3] not in ("low","high")):
        raise ValueError("unregistered mechanism recipe")
    _,driver,context,side=parts
    h=HYPOTHESES[driver]
    label=CONTEXTS[context][0]
    if ((h.family=="volume" and context=="relative_volume")
            or (h.family=="low_vol" and context=="volatility")
            or (driver=="illiquidity" and context=="liquidity")):
        raise ValueError("overlapping mechanism and context")
    where=label+("较低" if side=="low" else "较高")
    signed=context_expression(context,side,timing)
    if timing=="shock":
        where=label+("较五日前下降" if side=="low" else "较五日前上升")
    elif timing=="prior":
        where="五日前"+where
    if timing!="level":
        premise=("若状态变化触发重新定价" if timing=="shock" else "若前期状态影响随后交易需求")
        return Hypothesis(h.family, f"{h.name} × {where}",
            f"rank({h.expression})*rank({signed})",
            f"{premise}，{where}时，{h.name}应更强。需胜过当日状态交互、各成分和简单相加。")
    return Hypothesis(h.family, f"{h.name} × {where}",
                      f"rank({h.expression})*rank({signed})",
                      f"{h.prediction}假设这一效应在{where}时更强，按信号与该状态的截面排名乘积选股。")
