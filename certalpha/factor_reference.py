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
