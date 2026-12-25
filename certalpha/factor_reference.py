"""Deterministic, label-free reference rankings for simple price-factor tasks."""
from math import exp, isfinite
from statistics import stdev
from types import SimpleNamespace

import pandas as pd


def evaluate_reference(expression, family, window, fields, direction, *, warmup):
    """Compare the production DSL output with independently calculated scores.

    Scores are compared by ordering because a research task can use either a
    raw characteristic or its cross-sectional rank. The oracle uses no DSL ops.
    """
    from .orchestrator import compile_expression

    columns = ["A", "B", "C"]
    result = {"version": 1, "family": family, "window": window,
              "comparison": "cross_sectional_order", "cases": [], "passed": False}
    if not 1 <= window <= 1024 or (family == "lowvol" and window < 2):
        return {**result, "reason": "参考测试窗口超出支持范围"}
    for reverse in (False, True):
        levels = [2, 1, 0] if reverse else [0, 1, 2]
        paths = {}
        reference = {}
        for symbol, level in zip(columns, levels):
            # Alternating log returns give the same cumulative return over each
            # full window, including odd windows (the final increment is zero).
            prices = [100.]
            for day in range(2 * window):
                phase = day % window
                oscillation = 0 if window % 2 and phase == window - 1 else (-1) ** phase
                volatility_level = 2 - level if day < window else level
                step = ((0.002 + 0.006 * volatility_level) * oscillation if family == "lowvol"
                        else (level - 1) * 0.02 / window)
                prices.append(prices[-1] * exp(step))
            if reverse:
                prices = [100 * p / prices[-1] for p in prices]
            paths[symbol] = prices
            returns = [prices[i] / prices[i-1] - 1 for i in range(window+1, 2*window+1)]
            period_return = prices[-1] / prices[-1-window] - 1
            reference[symbol] = (-stdev(returns) if family == "lowvol" else
                                 -period_return if family == "reversal" else period_return)

        close = pd.DataFrame(paths)
        panel = {"close": close}
        for field in fields:
            if field in ("open", "high", "low"):
                panel[field] = close * {"open": 1., "high": 1.01, "low": .99}[field]
            elif field != "close":
                panel[field] = pd.DataFrame(1000., index=close.index, columns=columns)
        panel = pd.concat(panel, axis=1)
        scores = compile_expression(SimpleNamespace(expression=expression), panel)(panel) * direction
        if not scores.index.equals(close.index) or not scores.columns.equals(close.columns):
            return {**result, "reason": "输出日期或股票索引与参考面板不一致"}
        values = {k: float(scores[k].iloc[-1]) for k in columns}
        finite = all(isfinite(v) for v in values.values())
        order = sorted(columns, key=reference.get, reverse=True)
        ordered = finite and all(values[a] > values[b] for a, b in zip(order, order[1:]))
        early = int(scores.iloc[:warmup].notna().sum().sum())
        # The first full low-volatility window must produce all three scores.
        missing_first = int(scores.iloc[window].isna().sum()) if family == "lowvol" else 0
        case = {"scenario": "same_end" if reverse else "same_start",
                "reference_scores": reference, "expected_order": order,
                "effective_scores": {k: v if isfinite(v) else None for k,v in values.items()},
                "warmup_rows": warmup, "early_nonmissing": early,
                "first_window_missing": missing_first if family == "lowvol" else None,
                "ordering_ok": ordered}
        result["cases"].append(case)
        if early or missing_first or not ordered:
            result["reason"] = (f"{family} {window}日参考检验失败，预期高分顺序 {' > '.join(order)}，"
                                f"实际有效分数 {case['effective_scores']}，窗口不足时出现 {early} 个分数。"
                                + (f"首个完整收益窗口缺少 {missing_first} 个分数。" if missing_first else ""))
            return result
    return {**result, "passed": True, "reason": f"{family} {window}日两组合成路径排序与参考实现一致，预热期检查通过。"}

def relative_activity(out, calls, expression, fields, direction, text, factor, params, edited):
    """A high current/baseline ratio must win even with a smaller absolute trade size."""
    import ast
    import re
    from .intent_probe import _number, _NUMBER, _WORD
    from .orchestrator import compile_expression

    field = "volume" if out["intent"] == "relative_volume" else "amount"
    expected = {_number(n) for n in re.findall(
        _NUMBER + r"\s*" + _WORD + r"\s*(?:相对成交[量额]|均量|均额|放量|缩量|成交[量额]|量比)", text)}
    expected.update(_number(n) for n in re.findall(
        r"(?:窗口|回看|最近|过去|近|lookback)\s*(?:为|设为|=)?\s*" + _NUMBER, text, re.I))
    explicit = factor.get("expected_window")
    if explicit is None:
        explicit = params.get("expected_window", params.get("window"))
    if explicit is not None:
        if type(explicit) is not int or not 2 <= explicit <= 1024:
            raise ValueError("相对成交窗口应为 2 至 1024 日")
        expected.add(explicit)
    if edited:
        expected.clear()
    windows = {c.args[1].value for c in calls if c.func.id == "ts_mean" and
               isinstance(c.args[0], ast.Name) and c.args[0].id == field and
               isinstance(c.args[1], ast.Constant) and type(c.args[1].value) is int}
    out.update(expected_windows=sorted(expected), activity_windows=sorted(windows))
    if (set(fields) != {field} or len(calls)!=1 or len(windows)!=1 or
            not 2 <= max(windows) <= 1024 or (expected and expected != windows)):
        out.update(window="fail", reason=f"相对成交要求用 {field} 与自身滚动均值比较，"
                   f"要求窗口 {sorted(expected) or '单一窗口'}，实际 {sorted(windows)}。")
        return out
    n = next(iter(windows))
    out["window"] = "pass" if expected else "observed"
    if direction == -1 and re.search(r"高分优先|高分在前|高分买入",text):
        raise ValueError("选股方向与高分优先冲突")
    low = bool(re.search(r"缩量|相对成交[量额]越(?:小|低)", text))
    if low and re.search(r"放量|相对成交[量额]越(?:大|高)",text):
        raise ValueError("放量与缩量目标冲突，请指定优先方向。")
    cases=[]
    for scale in ((1,1,1),(100,10,1)):
        data = {s:[base]* (n-1) + [base*ratio]
                for s,base,ratio in zip("ABC",scale,(0.5,1.,2.))}
        activity = pd.DataFrame(data)
        panel = pd.concat({field:activity, "close":activity*0+100.},axis=1)
        scores = compile_expression(SimpleNamespace(expression=expression),panel)(panel)*direction
        values = {s:float(scores[s].iloc[-1]) for s in data}
        order = list("ABC" if low else "CBA")
        valid = (all(isfinite(v) for v in values.values()) and
                 all(values[a]>values[b] for a,b in zip(order,order[1:])) and
                 not scores.iloc[:-1].notna().any().any())
        cases.append(dict(expected_order=order, effective_scores={k:v if isfinite(v) else None
                          for k,v in values.items()}, ordering_ok=valid))
    ok = all(c["ordering_ok"] for c in cases)
    reason = ("缩量" if low else "放量") + "优先的同基数和不同基数对照" + ("通过。" if ok else "未通过，请核对比值方向和预热期。")
    out.update(allowed=ok, direction="pass" if ok else "fail", reason=reason,
               reference=dict(passed=ok, family=out["intent"], window=n, cases=cases, reason=reason))
    return out


def definition(text):
    """Only bind an explicitly requested statistic. A family alone is exploratory."""
    import re
    if re.search(r"累计收益率|区间收益率|cumulative return",text,re.I):
        return "cumulative_return"
    if re.search(r"收益率.{0,8}标准差|标准差.{0,8}收益率|standard deviation of (daily )?returns",text,re.I):
        return "return_std"
    return None


def check_definition(result, expression, metric, fields, direction):
    """Test ranks, first valid value, scale and prefix invariance using independent paths."""
    import numpy as np
    from .orchestrator import compile_expression

    w = result["window"]
    contract = dict(metric=metric, price_field="close", window=w, lag=0,
                    direction=direction, first_valid_offset=w, price_scale_invariant=True)
    result.update(contract=contract, version=2)
    def fail(case, reason):
        result.update(passed=False, failure_case=case, reason=f"{case} 检查失败，{reason}")
        return result
    if set(fields) != {"close"}:
        return fail("price_field", "要求按收盘价计算，存在无关输入或价格字段不匹配")
    if metric == "return_std" and w < 2:
        return fail("return_std", "标准差至少需要两个收益观测")
    x=np.arange(2*w+1)
    ramp=pd.DataFrame({k:np.interp(x,[0,w,2*w],v) for k,v in
                       dict(A=[12,10,12], B=[90,100,105], C=[60,70,66]).items()})
    jump=pd.DataFrame({"A":np.where(x==2*w,105.,100.), "B":100.+2*(x%2),
                       "C":100.+0.2*(x%2)})
    rng=np.random.default_rng(417)
    noise=pd.DataFrame(100*np.exp(rng.normal(0,.014,(len(x),6)).cumsum(0)))
    gap=noise.copy()
    gap.iloc[w+1,0]=np.nan
    paths=[("scale_and_lag",ramp)] if metric=="cumulative_return" else [("jump_and_oscillation",jump)]
    paths.extend([("rolling",noise),("rescaled",noise*[1,10,.1,40,.5,1]),("missing_price",gap)])
    for case,prices in paths:
        panel=pd.concat({"close":prices},axis=1)
        fn=compile_expression(SimpleNamespace(expression=expression),panel)
        scores=fn(panel)*direction
        if metric=="return_std":
            expected=-prices.pct_change(fill_method=None).rolling(w,min_periods=w).std()
        else:
            expected=prices/prices.shift(w)-1
            if result["family"]=="reversal":
                expected=-expected
        # A missing price may invalidate additional rows under a stricter policy.
        if case=="missing_price":
            if pd.notna(scores.iloc[w+1,0]):
                return fail(case,"缺失当日价格仍给出有效分数")
            continue
        if (not np.isfinite(scores.iloc[w:].to_numpy()).all()
                or scores.iloc[:w].notna().any().any()):
            return fail(case,f"首个有效位置应为 {w}，请检查预热与重复滞后")
        if case=="rolling":
            prefix=fn(panel.iloc[:w+1])*direction
            if not np.allclose(prefix,scores.iloc[:w+1],equal_nan=True):
                return fail("future_dependence","未来行情改变了历史结果")
        # Skip tied oracle rows, since equivalent implementations can differ by ulps.
        ix=expected.index[expected.nunique(axis=1)==len(prices.columns)]
        if case in ("scale_and_lag","jump_and_oscillation"):
            ix=expected.index[-1:]
        mismatches=(scores.loc[ix].rank(axis=1)!=expected.loc[ix].rank(axis=1)).any(axis=1)
        if mismatches.any():
            i=mismatches.idxmax()
            order=lambda row: " > ".join(map(str,row.sort_values(ascending=False).index))
            return fail(case,f"{metric} 在第 {i} 行预期 {order(expected.loc[i])}，实际 {order(scores.loc[i])}")
    result["definition_cases"]=[name for name,_ in paths]+["future_dependence"]
    result["reason"]+=f" 已核对 {metric} 的窗口、价格尺度、缺失与时点。"
    return result
