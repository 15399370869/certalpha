# -*- coding: utf-8 -*-
"""目标持仓暴露与约束预览（只读，不写账户、不下单）。

口径：
- 组合 = 当日合成分数最高的 top_n 只（等权起点）；
- 基准 = 当日股票池成员等权；
- 行业 = PIT 行业分类（industry 字段），缺失归入 UNKNOWN 并单列；
- 市值/流动性 = 当日截面百分位（total_mv / amount），不是风格因子回归；
- 约束预览 = 单股上限 + 行业主动偏离上限的迭代缩放，仅用于展示可约束性。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MAX_ITER = 200


def _pct(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.rank(pct=True)


def constrained_solution(scores: pd.Series, industry: pd.Series, benchmark: pd.Series,
                        *, top_n: int = 30, max_weight: float = 0.05,
                        industry_deviation: float = 0.05) -> tuple[pd.Series, dict]:
    """等权起点上施加单股上限与行业偏离上限；返回权重与可行性诊断。"""
    picked = scores.dropna().sort_values(ascending=False).head(max(1, int(top_n)))
    if picked.empty:
        return pd.Series(dtype=float), {"feasible": False, "reason": "无有效信号"}
    names = list(picked.index)
    ind = industry.reindex(names).fillna("UNKNOWN")
    keys = sorted(set(ind))
    bench = benchmark.reindex(keys).fillna(0.0)
    caps = bench + industry_deviation
    info = {"method": "slsqp", "feasible": False, "max_weight": None,
            "max_industry_active": None, "reason": None}
    if len(names) * max_weight < 1 - 1e-9:
        info["reason"] = "单股上限与持仓数不相容（n × max_weight < 1）"
        return pd.Series(1.0 / len(names), index=names), info
    if float(caps.sum()) < 1 - 1e-9:
        info["reason"] = "行业偏离上限之和不足以覆盖 100%"
        return pd.Series(1.0 / len(names), index=names), info

    base = np.full(len(names), 1.0 / len(names))
    matrix = np.array([[1.0 if ind[i] == k else 0.0 for i in names] for k in keys])

    def check(w: np.ndarray) -> tuple[float, float]:
        active = matrix @ w - bench.values
        return float(w.max()), float(np.abs(active).max())

    try:
        from scipy.optimize import minimize
        cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0},
                {"type": "ineq", "fun": lambda w: caps.values - matrix @ w},
                {"type": "ineq", "fun": lambda w: matrix @ w - (bench.values - industry_deviation)}]
        raw = picked.to_numpy(dtype=float)
        raw = raw - raw.min() + 1.0
        target = raw / raw.sum()
        best = None
        for start in (target, base, 0.5 * target + 0.5 * base):
            res = minimize(lambda w: float(((w - target) ** 2).sum()),
                           start, method="SLSQP", bounds=[(0.0, max_weight)] * len(names),
                           constraints=cons, options={"maxiter": 800, "ftol": 1e-14})
            cand = np.clip(res.x, 0.0, None)
            if cand.sum() <= 0:
                continue
            cand = cand / cand.sum()
            mw, ma = check(cand)
            if mw <= max_weight + 1e-5 and ma <= industry_deviation + 1e-4:
                info.update({"feasible": True, "max_weight": mw, "max_industry_active": ma,
                             "reason": None})
                return pd.Series(cand, index=names), info
            if best is None or ma < best[1]:
                best = (cand, ma, mw)
        if best is not None:
            active = matrix @ best[0] - bench.values
            idx = int(np.argmax(np.abs(active)))
            key = keys[idx]
            need = float(active[idx])
            count = int(sum(1 for x in names if ind[x] == key))
            info["reason"] = (f"行业 {key} 需{'至少' if need < 0 else '至多'} "
                              f"{float(bench.iloc[idx]) + (industry_deviation if need > 0 else -industry_deviation):.2%}"
                              f"（基准 {float(bench.iloc[idx]):.2%} ± {industry_deviation:.2%}），"
                              f"但 top {len(names)} 中只有 {count} 只、单股≤{max_weight:.2%}，"
                              f"可达边界不足以满足。")
        else:
            info["reason"] = "优化未返回合理解"
    except Exception as exc:  # noqa: BLE001
        info["reason"] = f"优化器异常：{type(exc).__name__}: {exc}"

    w = pd.Series(1.0 / len(names), index=names)
    for _ in range(MAX_ITER):
        w = w.clip(upper=max_weight)
        w = w / float(w.sum())
        active = w.groupby(ind).sum() - bench.reindex(w.groupby(ind).sum().index).fillna(0.0)
        over = active[active > industry_deviation + 1e-12]
        if over.empty:
            break
        for key in over.index:
            members = w.index[ind.reindex(w.index) == key]
            cap = float(bench.get(key, 0.0)) + industry_deviation
            current = float(w[members].sum())
            if current <= cap or current <= 0:
                continue
            w[members] *= cap / current
            deficit = 1.0 - float(w.sum())
            others = w.index.difference(members)
            if deficit > 0 and len(others) and float(w[others].sum()) > 0:
                w[others] = w[others] + deficit * w[others] / float(w[others].sum())
        w = w / float(w.sum())
    mw, ma = float(w.max()), float((w.groupby(ind).sum() - bench.reindex(w.groupby(ind).sum().index).fillna(0.0)).abs().max())
    info.update({"method": "iterative", "max_weight": mw, "max_industry_active": ma,
                 "feasible": bool(mw <= max_weight + 1e-5 and ma <= industry_deviation + 1e-4)})
    if info["feasible"]:
        info["reason"] = None
    return w, info


def constrained_weights(scores: pd.Series, industry: pd.Series, benchmark: pd.Series,
                        *, top_n: int = 30, max_weight: float = 0.05,
                        industry_deviation: float = 0.05) -> pd.Series:
    return constrained_solution(scores, industry, benchmark, top_n=top_n,
                                max_weight=max_weight,
                                industry_deviation=industry_deviation)[0]


def exposure_report(*, close: pd.Series, industry: pd.Series, total_mv: pd.Series,
                    amount: pd.Series, member: pd.Series, scores: pd.Series,
                    top_n: int = 30, max_weight: float = 0.05,
                    industry_deviation: float = 0.05) -> dict:
    """单日截面暴露报告；输入均为同一日期、同一证券索引的序列。"""
    eligible = member.fillna(False).astype(bool) & (pd.to_numeric(close, errors="coerce") > 0)
    scores = pd.to_numeric(scores, errors="coerce").where(eligible)
    if scores.notna().sum() < max(2, min(top_n, 2)):
        raise ValueError("当日有效信号不足，无法生成暴露报告")
    top_n = int(min(max(top_n, 1), int(scores.notna().sum())))
    ranked = scores.dropna().sort_values(ascending=False)
    picked = ranked.head(top_n).index
    n = len(picked)

    bench_ind = industry[eligible].fillna("UNKNOWN").value_counts(normalize=True)
    port_ind = industry.reindex(picked).fillna("UNKNOWN").value_counts(normalize=True)
    keys = sorted(set(bench_ind.index) | set(port_ind.index))
    industries = [{
        "name": k,
        "portfolio": round(float(port_ind.get(k, 0.0)), 4),
        "benchmark": round(float(bench_ind.get(k, 0.0)), 4),
        "active": round(float(port_ind.get(k, 0.0) - bench_ind.get(k, 0.0)), 4),
    } for k in keys]
    industries.sort(key=lambda r: -abs(r["active"]))

    size_pct = _pct(total_mv)[eligible]
    liq_pct = _pct(amount)[eligible]
    port_size = float(size_pct.reindex(picked).mean()) if n and len(size_pct) else None
    port_liq = float(liq_pct.reindex(picked).mean()) if n and len(liq_pct) else None
    if port_size is not None and not np.isfinite(port_size):
        port_size = None
    if port_liq is not None and not np.isfinite(port_liq):
        port_liq = None

    base = pd.Series(1.0 / n, index=picked)
    constrained, cinfo = constrained_solution(scores, industry, bench_ind, top_n=top_n,
                                              max_weight=max_weight,
                                              industry_deviation=industry_deviation)
    constrained = constrained.reindex(picked).fillna(0.0)
    return {
        "date": None,
        "top_n": top_n,
        "n_names": n,
        "concentration": {
            "max_weight": round(float(base.max()), 4),
            "hhi": round(float((base ** 2).sum()), 4),
            "effective_n": round(1.0 / float((base ** 2).sum()), 2),
        },
        "size": {
            "portfolio_pct": round(port_size, 4) if port_size is not None else None,
            "benchmark_pct": 0.5,
            "note": "市值百分位（1=最大）；仅描述，不做风格中性化",
        },
        "liquidity": {
            "portfolio_pct": round(port_liq, 4) if port_liq is not None else None,
            "benchmark_pct": 0.5,
            "note": "当日成交额百分位；未做 ADV 容量约束",
        },
        "industries": industries[:15],
        "constrained": {
            "max_weight": round(cinfo["max_weight"], 4) if cinfo.get("max_weight") is not None else None,
            "max_industry_active": round(cinfo["max_industry_active"], 4) if cinfo.get("max_industry_active") is not None else None,
            "limits": {"max_weight": max_weight, "industry_deviation": industry_deviation},
            "feasible": bool(cinfo.get("feasible")),
            "method": cinfo.get("method"),
            "reason": cinfo.get("reason"),
            "note": "约束预览按等权起点做线性约束优化；未启用协方差/风格模型。",
        },
        "claim": "暴露为单日截面描述，不是风险模型归因；约束预览不代表账户已启用该优化器。",
    }


def make_panel_allocator(industry: pd.DataFrame, *, top_n: int, max_weight: float,
                         industry_deviation: float):
    """把暴露约束包装成 portfolio_execution 的 target_allocator。"""
    def allocator(*, date, scores, previous, eligible, initial):
        day = pd.Timestamp(date)
        if day not in industry.index:
            raise ValueError("allocator 缺少当日行业分类")
        ind_row = industry.loc[day]
        codes = [c for c in scores.index if c in eligible]
        member = pd.Series(True, index=codes)
        close = pd.Series(1.0, index=codes)
        bench = ind_row.reindex(codes).fillna("UNKNOWN").value_counts(normalize=True)
        w, info = constrained_solution(scores.reindex(codes), ind_row, bench,
                                       top_n=top_n, max_weight=max_weight,
                                       industry_deviation=industry_deviation)
        if not info.get("feasible"):
            raise ValueError(f"目标权重不可行：{info.get('reason')}")
        audit = {
            "method": f"constrained_industry_cap:{info.get('method')}",
            "max_weight": round(float(w.max()), 6) if len(w) else None,
            "max_industry_active": (round(float(info["max_industry_active"]), 6)
                                    if info.get("max_industry_active") is not None else None),
            "n_names": int(len(w)),
            "feasible": True,
            "reason": None,
            "limits": {"max_weight": max_weight, "industry_deviation": industry_deviation},
        }
        return {str(c): float(v) for c, v in w.items()}, audit
    return allocator