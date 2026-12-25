"""Read-only explanations of explicit development evidence. Never change the selection decision."""
import math
import re


def diagnosis(row):
    status=row.get("status")
    error=row.get("error_class")
    reason=str(row.get("reason") or "")[:500]
    def result(kind,action):
        return dict(kind=kind,action=action)
    if status=="duplicate":
        return result("重复提交","先对照历史表达式、股票池与协议，再判断是否有新的研究问题。")
    if error=="BACKTEST_DATA_GAP" or "数据缺口" in reason:
        return result("数据缺口","核对缺口日期、字段、预热期和每日可交易股票数。")
    if "日期无法对齐" in reason:
        return result("日期错位","比对因子日期索引、交易日历与行情面板。")
    if error=="FIELD_NOT_MOUNTED" or "字段未挂载" in reason:
        return result("字段缺失","对照当时数据源的字段清单及披露时间。")
    if "编译失败" in reason or error=="COMPILE_ERROR":
        return result("表达式错误","核对变量、白名单算子与窗口参数，再做离线编译。")
    if status in ("failed","interrupted"):
        return result("运行异常","检查任务退出原因与日志。没有可用于评价信号的结果。")
    if row.get("evaluated") is False or status!="rejected":
        return result("未评价","核对准入条件和任务回执，不能由此推断信号表现。")
    if "有效截面日不足" in reason or re.search(r"覆盖率\s*=\s*[\d.]+%\s*<",reason):
        return result("样本覆盖不足","先按日核对缺失比例、股票池、停牌与预热窗口，再解读指标。")
    if reason.startswith("预筛拒绝"):
        ic=bool(re.search(r"\|RankIC\|\s*=\s*[\d.]+\s*<",reason))
        ir=bool(re.search(r"ICIR\s*=\s*-?[\d.]+\s*<",reason))
        if ic and ir:
            return result("RankIC 与 ICIR 未达标","检查分期相关性、预设方向及极端月份对均值的影响。")
        if ic:
            return result("RankIC 未达标","核对预测期限、收益标签与逐期相关性。")
        if ir:
            return result("ICIR 未达标","核对预设方向、均值与波动，负值本身不能证明反向有效。")
    return result("证据不足","查看原始任务及当期门槛，缺少可归类的拒绝证据。")


def development_notes(decision,diagnostics):
    """Observations alongside a non-retained proposal, not a causal explanation of rejection."""
    if not isinstance(decision,dict) or decision.get("status") in ("keep","baseline") or not isinstance(diagnostics,dict):
        return []
    def number(x):
        return type(x) in (int,float) and abs(x)<1e9 and math.isfinite(x)
    t=diagnostics.get("trading")
    h=diagnostics.get("horizons")
    notes=[]
    if isinstance(t,dict) and type(t.get("valid_cycles")) is int and t["valid_cycles"]>0:
        gross,net,fee=[t.get(k) for k in ("gross","net","mean_fee")]
        if (all(map(number,(gross,net,fee))) and gross>0>net and fee>0
                and math.isclose(gross-net,fee,rel_tol=1e-6,abs_tol=1e-10)):
            notes.append(f"成本使周期均值由盈转亏。毛收益 {gross:.3%}，费用 {fee:.3%}，净收益 {net:.3%}，共 {t['valid_cycles']} 个周期。")
        if number(t.get("one_way_turnover")) and t["one_way_turnover"]>=.8:
            notes.append(f"单边换手 {t['one_way_turnover']:.1%}，达到 80% 核查线。结合实际费用复核交易频率。")
    if isinstance(h,dict):
        a,b=h.get("1"),h.get("5")
        if all(isinstance(x,dict) and type(x.get("days")) is int and x["days"]>=20
               and number(x.get("mean")) for x in (a,b)):
            if a["mean"]*b["mean"]<0 or abs(a["mean"])>abs(b["mean"]):
                notes.append(f"1 日 IC 均值 {a['mean']:.4f}（{a['days']} 日），5 日 {b['mean']:.4f}（{b['days']} 日）。请在共同日期复核方向与强度。")
    return notes
