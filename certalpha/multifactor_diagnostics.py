# -*- coding: utf-8 -*-
"""组合层诊断 — 因子相关性、正交化建议、组合 IC/ICIR 与净增量。

口径（与模拟账户保持一致，避免“诊断一套、执行另一套”）：
- 横截面：每个交易日只用当日可得信息（universe 成员 + 有收盘价 + 因子值）
  形成排名；未来收益不参与选股集合，只在评价 IC 时筛出已成熟标签；
- 因子值：先按当日横截面百分位排序映射到 [-1, 1]（与 paper_trading.signal 相同）；
- 组合分数：Σ wᵢ·rankᵢ / Σ wᵢ，权重按绝对值归一；
- 前瞻收益：close[t+h+1]/open[t+1]-1（T+1 开盘成交、持有 h 日），与
  multifactor_synth.build_forward_returns 同一时序；
- IC：因子日截面与前瞻收益的 Spearman（等价于秩的 Pearson）；
- ICIR：IC 均值 / IC 标准差（按期，不年化），并给出 t 值与正 IC 占比；
- 净增量：组合 ICIR − 最强单因子 ICIR；drop-one 给出剔除某因子后的 ICIR 变化。

只读：不写 history、不改账户、不下单；结果可落盘缓存供重复查看。
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .multifactor_synth import PIT_ADJUSTMENT, PIT_ASOF_RULE, PIT_FIELDS, ranked_composite, _filter_stocks
from .pit_data import get_panel

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "certalpha_runs" / "multifactor_diagnostics"

_ALLOWED_WINDOW_FUNCS = {
    "delay", "ts_delta", "ts_mean", "ts_std", "ts_sum", "ts_min", "ts_max",
    "ts_rank", "ts_corr", "ts_cov", "delta", "ref",
}


def _validate_expression(expression: str) -> str:
    expr = str(expression or "").strip()
    if not expr:
        raise ValueError("表达式为空")
    tree = ast.parse(expr, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 200:
        raise ValueError("表达式过长")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _ALLOWED_WINDOW_FUNCS:
                if not node.args:
                    raise ValueError(f"{node.func.id} 缺少参数")
                last = node.args[-1]
                if not (isinstance(last, ast.Constant) and type(last.value) is int):
                    raise ValueError(f"{node.func.id} 的窗口必须是整数常量")
                if not 1 <= last.value <= 504:
                    raise ValueError(f"{node.func.id} 的窗口必须在 1—504")
    return expr


def _rank_pct(values: pd.Series, mask: pd.Series) -> pd.Series:
    """横截面百分位 → [-1, 1]；mask 之外置 NaN。与 paper_trading.signal 同构。"""
    v = values.where(mask).replace([np.inf, -np.inf], np.nan)
    return (v.rank(pct=True) * 2 - 1).where(v.notna())


def _rank_and_label(values: pd.Series, fwd_row: pd.Series, base: pd.Series
                    ) -> tuple[pd.Series, pd.Series, pd.Series]:
    """同一日截面：排名只用 base（当日可得），标签只用于评价。

    返回 (rank, both, fwd_rank)：rank 在 base 上计算；both 为因子值与未来收益
    都非空的可评价集合；fwd_rank 只在 both 内部排序（Spearman 等价秩）。
    """
    rank = _rank_pct(values, base)
    both = rank.notna() & fwd_row.notna()
    fwd_rank = fwd_row.where(both).rank(pct=True)
    return rank, both, fwd_rank


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 5 or b.size < 5:
        return float("nan")
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _summary(ic: list[float]) -> dict:
    arr = np.array([x for x in ic if np.isfinite(x)], dtype=float)
    if arr.size == 0:
        return {"n": 0, "ic_mean": None, "icir": None, "ic_t": None, "pos_rate": None}
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    icir = mean / std if std > 1e-12 else None
    t = (mean / (std / math.sqrt(arr.size))) if std > 1e-12 and arr.size > 1 else None
    return {
        "n": int(arr.size),
        "ic_mean": round(mean, 6),
        "icir": round(icir, 4) if icir is not None else None,
        "ic_t": round(t, 2) if t is not None else None,
        "pos_rate": round(float((arr > 0).mean()), 4),
    }


def _orthogonal_residual(y: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """横截面 OLS 残差：y 对已保留因子（含截距）回归。"""
    if kept.size == 0:
        return y
    design = np.column_stack([np.ones(len(y)), kept])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ beta


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


METRIC_VERSION = "spearman-paired-target-v3"


def checked_parameters(payload):
    top = payload.get("top_n", 30)
    if type(top) is not int or not 1 <= top <= 100:
        raise ValueError("持股数须为 1 至 100 的整数")
    raw = [f.get("weight", 1.0) for f in payload["factors"]]
    if not raw or any(type(w) not in (int, float) or not math.isfinite(w) or w <= 0 for w in raw) or not math.isfinite(sum(raw)):
        raise ValueError("权重必须是有限正数")
    return top, [w / sum(raw) for w in raw]


def compare_targets(before, after, top_n, industry, benchmark_members):
    # A short eligible list is not evidence that an account could freeze this Top-K.
    if len(before) != top_n or len(after) != top_n:
        return {"available": False, "reason": "有效股票不足设定持股数",
                "before_count": len(before), "after_count": len(after)}
    codes = before.index.union(after.index)
    a, b = before.reindex(codes, fill_value=0), after.reindex(codes, fill_value=0)
    sectors = industry.reindex(benchmark_members.index).astype("string").fillna("UNKNOWN")
    bench = sectors[benchmark_members].value_counts(normalize=True)
    ai, bi = a.groupby(sectors.reindex(codes)).sum(), b.groupby(sectors.reindex(codes)).sum()
    return {"available": True, "stocks": [
        {"code": str(c), "before": float(a[c]), "after": float(b[c])} for c in codes],
        "top10": [float(x.nlargest(10).sum()) for x in (a, b)],
        "cash": [max(0., 1.-float(x.sum())) for x in (a,b)],
        "industries": [{"name": str(k), "benchmark": float(v),
                        "before": float(ai.get(k, 0.) - v), "after": float(bi.get(k, 0.) - v)}
                       for k, v in bench.items()]}

def rank_ic(score, returns):
    x = pd.DataFrame({"s": score, "y": returns}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(x) < 10:
        return float("nan")
    return _pearson(x.s.rank().to_numpy(), x.y.rank().to_numpy())


def target_snapshot(values, weights, fields, top_n):
    member = fields["universe_member"].fillna(False).astype(bool)
    scores = ranked_composite(values, weights, member)
    eligible = (member & fields["is_listed"].fillna(False).astype(bool)
                & ~fields["is_delisted"].fillna(True).astype(bool)
                & fields["has_market_row"].fillna(False).astype(bool)
                & fields["close"].notna() & fields["adjustment_factor"].notna())
    return scores, _filter_stocks(scores, eligible, top_n)


def calculate(payload: dict, progress=None, cancelled=None) -> dict:
    """执行一次组合诊断。payload 见 start_job() 的校验。"""
    def _tick(stage: str, frac: float) -> None:
        if progress is not None:
            progress(stage, frac)
        if cancelled is not None and cancelled():
            raise DiagnosticsCancelled("用户取消")

    _tick("校验参数", 0.02)
    factors = payload["factors"]
    universe = str(payload.get("universe") or "hs300")
    horizon = int(payload.get("horizon") or 5)
    step = int(payload.get("rebalance_days") or 20)
    start = str(payload.get("start") or "")
    end = str(payload.get("end") or "")
    max_dates = int(payload.get("max_dates") or 36)
    if not 1 <= len(factors) <= 10:
        raise ValueError("诊断需要 1—10 个因子")
    if not 1 <= horizon <= 20:
        raise ValueError("持有期需在 1—20 个交易日")
    if not 1 <= step <= 60:
        raise ValueError("调仓间隔需在 1—60 个交易日")

    top_n, weights = checked_parameters(payload)
    names, exprs = [], []
    for i, f in enumerate(factors):
        names.append(str(f.get("name") or f"因子{i + 1}")[:40])
        exprs.append(_validate_expression(f.get("expression")))


    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    start_ts = pd.Timestamp(start) if start else end_ts - pd.Timedelta(days=730)
    if end_ts <= start_ts:
        raise ValueError("结束日必须晚于开始日")
    warmup_ts = start_ts - pd.Timedelta(days=240)

    needed = {"close", "open", "universe_member", "industry", "total_mv", "amount", "is_listed", "is_delisted", "has_market_row", "adjustment_factor"}
    for expr in exprs:
        for node in ast.walk(ast.parse(expr, mode="eval")):
            if isinstance(node, ast.Name) and node.id in PIT_FIELDS:
                needed.add(node.id)

    _tick("加载行情面板", 0.06)
    pit = get_panel(
        fields=sorted(needed), universe=universe,
        start=str(warmup_ts.date()), end=str(end_ts.date()),
        asof_rule=PIT_ASOF_RULE, adjustment=PIT_ADJUSTMENT,
    )
    panel = pit.data
    close = pit.field("close")
    open_ = pit.field("open")
    member = pit.field("universe_member")

    from .orchestrator import compile_expression
    from .spec import FactorSpec

    frame_ranks: list[pd.DataFrame] = []
    per_factor_raw: list[pd.DataFrame] = []
    for name, expr in zip(names, exprs):
        _tick(f"计算因子值 {len(frame_ranks) + 1}/{len(names)}",
              0.08 + 0.32 * len(frame_ranks) / max(1, len(names)))
        spec = FactorSpec(
            factor_id=f"_diag_{hashlib.sha1(expr.encode()).hexdigest()[:8]}",
            hypothesis="组合诊断", economic_rationale="portfolio diagnostics",
            expression=expr,
        )
        values = compile_expression(spec, panel)(panel)
        if not isinstance(values, pd.DataFrame):
            raise ValueError(f"{name} 的表达式返回的不是面板序列")
        values = values.reindex(index=panel.index, columns=close.columns)
        per_factor_raw.append(values)
        frame_ranks.append(values)

    fwd = close.shift(-(horizon + 1)) / open_.shift(-1).replace(0, np.nan) - 1.0
    fwd = fwd.where(np.isfinite(fwd))

    dates = [d for d in close.index if start_ts <= d <= end_ts]
    dates = dates[::step][:max_dates]
    # 截面只由当日可得信息决定（成员 + 因子值）；未来收益仅用于评价，
    # 不得用于筛选排名集合，否则诊断分数会依赖未来价格是否存在。
    dates = [d for d in dates
             if (member.loc[d].fillna(False).astype(bool) & (close.loc[d].fillna(0) > 0)).sum() >= 20]
    if len(dates) < 3:
        raise ValueError("可用调仓日不足 3 个，请放宽区间或检查数据覆盖")

    ranks_by_date: list[dict] = []
    ic_factor: list[list[float]] = [[] for _ in names]
    ic_composite: list[float] = []
    comp_dates: list[pd.Timestamp] = []
    coverage: list[list[float]] = [[] for _ in names]
    valid_counts: list[int] = []
    labeled_counts: list[int] = []

    target_rows, comparisons = [], []
    common_single = [[] for _ in names]
    for idx, d in enumerate(dates):
        _tick(f"逐截面计算 {idx + 1}/{len(dates)}", 0.42 + 0.45 * (idx + 1) / max(1, len(dates)))
        base = member.loc[d].fillna(False).astype(bool) & (close.loc[d].fillna(0) > 0)
        if base.sum() < 20:
            continue
        ranks = []
        for i in range(len(names)):
            r, both, fwd_rank = _rank_and_label(frame_ranks[i].loc[d], fwd.loc[d], member.loc[d].fillna(False).astype(bool))
            ranks.append(r)
            coverage[i].append(float((base & r.notna()).sum() / max(1, int(base.sum()))))
            both &= base
            if both.sum() >= 10:
                ic_factor[i].append(rank_ic(r[both], fwd.loc[d]))
        ranks_by_date.append({d: ranks})
        fields = {k: pit.field(k).loc[d] for k in ("universe_member","is_listed","is_delisted","close","has_market_row","adjustment_factor")}
        values = [frame.loc[d] for frame in frame_ranks]
        comp, target = target_snapshot(values, weights, fields, top_n)
        if len(values) >= 2:
            _, before = target_snapshot(values[:-1], weights[:-1], fields, top_n)
            sector = panel["industry"].loc[d] if "industry" in panel else pd.Series(dtype=object)
            comparisons.append({"date": str(d.date()), **compare_targets(before, target, top_n, sector, base)})
        target_rows.append({"date": str(d.date()), "targets": [{"instrument": str(c), "score": float(comp[c]), "weight": float(w)} for c,w in target.items()]})
        both = base & comp.notna() & fwd.loc[d].notna()
        if both.sum() >= 10:
            ic_composite.append(rank_ic(comp[both], fwd.loc[d]))
            for j, r in enumerate(ranks):
                common_single[j].append(rank_ic(r[both], fwd.loc[d]))
            comp_dates.append(d)
        valid_counts.append(int(base.sum()))
        labeled_counts.append(int((base & fwd.loc[d].notna()).sum()))

    if not ranks_by_date:
        raise ValueError("没有可用的横截面（股票数不足）")

    # ── 平均相关矩阵（秩相关，逐日平均）──
    k = len(names)
    corr_sum = np.zeros((k, k))
    corr_cnt = np.zeros((k, k))
    for entry in ranks_by_date:
        ranks = next(iter(entry.values()))
        for i in range(k):
            for j in range(i, k):
                both = ranks[i].notna() & ranks[j].notna()
                if both.sum() >= 10:
                    c = _pearson(ranks[i][both].to_numpy(), ranks[j][both].to_numpy())
                    if np.isfinite(c):
                        corr_sum[i, j] += c
                        corr_cnt[i, j] += 1
                        corr_sum[j, i] += c
                        corr_cnt[j, i] += 1
    corr = np.divide(corr_sum, corr_cnt, out=np.full((k, k), np.nan), where=corr_cnt > 0)
    np.fill_diagonal(corr, 1.0)

    factor_stats = []
    for i, name in enumerate(names):
        s = _summary(ic_factor[i])
        s.update({
            "name": name,
            "expression": exprs[i],
            "weight": round(weights[i], 4),
            "coverage": round(float(np.mean(coverage[i])), 4) if coverage[i] else None,
        })
        factor_stats.append(s)

    # ── 正交化：按 |ICIR| 从强到弱依次保留，残差再算 IC ──
    order = sorted(range(k), key=lambda i: -abs(factor_stats[i]["icir"] or 0))
    kept_idx: list[int] = []
    kept_cols: list[np.ndarray] = []
    ortho = []
    prev_icir = 0.0
    for i in order:
        residual_ic = []
        # 逐日残差 IC
        for d in dates:
            base = member.loc[d].fillna(False).astype(bool) & (close.loc[d].fillna(0) > 0)
            if base.sum() < 20:
                continue
            r, both, fwd_rank = _rank_and_label(frame_ranks[i].loc[d], fwd.loc[d], member.loc[d].fillna(False).astype(bool))
            both &= base
            if both.sum() < 10:
                continue
            y = r[both].to_numpy()
            yr = fwd_rank[both].to_numpy()
            if kept_idx:
                X = np.column_stack([
                    _rank_pct(frame_ranks[j].loc[d], base).reindex(r[both].index).to_numpy()
                    for j in kept_idx
                ])
                ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
                if ok.sum() < 10:
                    continue
                y = _orthogonal_residual(y[ok], X[ok])
                residual_ic.append(rank_ic(pd.Series(y),pd.Series(yr[ok])))
            else:
                residual_ic.append(rank_ic(pd.Series(y),pd.Series(yr)))
        st = _summary(residual_ic)
        ortho.append({
            "name": names[i],
            "order": len(kept_idx) + 1,
            "residual_ic_mean": st["ic_mean"],
            "residual_icir": st["icir"],
            "incremental_icir": round((st["icir"] or 0) - prev_icir, 4),
        })
        prev_icir = st["icir"] or 0.0
        kept_idx.append(i)

    comp = _summary(ic_composite)

    stability = None
    if len(comp_dates) >= 6:
        pairs = list(zip(comp_dates, ic_composite))
        cut = len(pairs) // 2

        def _half(part: list[tuple]) -> dict:
            s = _summary([v for _, v in part])
            s["start"] = str(part[0][0].date()) if part else None
            s["end"] = str(part[-1][0].date()) if part else None
            return s

        first, second = _half(pairs[:cut]), _half(pairs[cut:])
        stability = {
            "split": str(comp_dates[cut].date()),
            "first": first,
            "second": second,
            "ic_decay": round((second["ic_mean"] or 0.0) - (first["ic_mean"] or 0.0), 6),
            "sign_consistent": (first["ic_mean"] or 0.0) * (second["ic_mean"] or 0.0) > 0,
        }

    # ── 字段覆盖：识别止于某个日期或覆盖偏低的字段（如 STK_MKT_DALYR 止于 2026-09-30）──
    factor_fields = sorted(f for f in needed if f not in ("close", "open", "universe_member"))
    field_coverage = []
    panel_last = panel.index.max()
    for fld in factor_fields:
        try:
            block = panel[fld]
        except (KeyError, IndexError):
            continue
        if not isinstance(block, pd.DataFrame):
            continue
        shares = []
        for d in dates:
            if d not in block.index or d not in member.index:
                continue
            m = member.loc[d].reindex(block.columns).fillna(False).astype(bool)
            denom = int(m.sum())
            if denom:
                shares.append(float((block.loc[d].notna() & m).sum()) / denom)
        valid_any = block.notna().any(axis=1)
        last_date = block.index[valid_any][-1] if valid_any.any() else None
        field_coverage.append({
            "field": fld,
            "coverage": round(float(np.mean(shares)), 4) if shares else None,
            "last_date": str(last_date.date()) if last_date is not None else None,
            "stale_days": int((panel_last - last_date).days) if last_date is not None else None,
        })

    singles = [dict(_summary(vals), name=n) for vals,n in zip(common_single,names)]
    best_single = max(singles, key=lambda x: x["icir"] if x["icir"] is not None else -np.inf)
    def diff(a,b,n):
        return round(a-b,n) if a is not None and b is not None else None
    net_icir = diff(comp["icir"],best_single["icir"],4)
    net_ic = diff(comp["ic_mean"],best_single["ic_mean"],6)
    drop_one = []
    for i in range(k) if k > 1 else ():
        paired, full, own, counts = [], [], [], []
        for entry in ranks_by_date:
            d, rs = next(iter(entry.items()))
            keep = [j for j in range(k) if j != i]
            wo = sum(weights[j]*rs[j] for j in keep) / sum(weights[j] for j in keep)
            all_s = sum(w*r for w,r in zip(weights,rs))
            labels = fwd.loc[d].where(close.loc[d].gt(0))
            common = labels.where(all_s.notna())
            x, y = rank_ic(wo, common), rank_ic(all_s, common)
            if np.isfinite(x) and np.isfinite(y):
                paired.append(x); full.append(y)
            own.append(rank_ic(wo, labels))
            counts.append(int((wo.notna() & labels.notna()).sum()))
        x,y = _summary(paired),_summary(full)
        drop_one.append({"name": names[i], "icir_without": x["icir"],
                         "delta_icir": diff(y["icir"],x["icir"],4),
                         "paired_dates":len(paired),"own_coverage_mean":float(np.mean(counts)),
                         "own_sample":_summary(own)})
    off = corr[~np.eye(k, dtype=bool)]
    avg_abs_corr = float(np.nanmean(np.abs(off))) if np.isfinite(off).any() else None
    pair = None
    if k >= 2 and np.isfinite(off).any():
        idx = np.nanargmax(np.abs(corr - np.eye(k)))
        i, j = divmod(int(idx), k)
        pair = {"a": names[i], "b": names[j], "corr": round(float(corr[i, j]), 4)}

    hints = []
    if pair and abs(pair["corr"]) >= 0.6:
        hints.append(f"{pair['a']} 与 {pair['b']} 平均相关 {pair['corr']:.2f}，请结合公式方向、持仓及其他窗口核查；相关性本身不决定去留。")
    if avg_abs_corr is not None and avg_abs_corr >= 0.35:
        hints.append(f"因子池平均绝对相关 {avg_abs_corr:.2f}，冗余偏高；直接等权会重复计价同一信号。")
    weak = [o for o in ortho if o["order"] > 1 and o["residual_icir"] is not None and (o["incremental_icir"] or 0) <= 0]
    for o in weak[:2]:
        hints.append(
            f"「{o['name']}」在剔除更强因子已解释部分后残差 ICIR 为 {o['residual_icir']:.3f}"
            f"（增量 {o['incremental_icir']:+.3f}），该窗口的结果需在独立区间复核。"
        )
    if net_icir is not None and net_icir <= 0:
        hints.append(f"组合 ICIR {comp['icir']:.3f} 未超过最强单因子「{best_single['name']}」{best_single['icir']:.3f}，该窗口的信号 ICIR 差值未提升。")
    elif net_icir is not None:
        hints.append(f"组合 ICIR {comp['icir']:.3f} 高于最强单因子「{best_single['name']}」{best_single['icir']:.3f}，同样本 ICIR 差值 {net_icir:+.3f}。")
    if comp["n"] < 12:
        hints.append(f"仅 {comp['n']} 个有效截面，样本偏短；该结论只能作为方向性参考。")
    if stability and not stability["sign_consistent"] \
            and stability["first"]["n"] >= 3 and stability["second"]["n"] >= 3:
        hints.append(
            f"组合 IC 前后半段符号相反（{stability['first']['ic_mean']:+.4f} → "
            f"{stability['second']['ic_mean']:+.4f}），边缘不稳定，不能当作持续能力。"
        )
    stale_fields = [f for f in field_coverage if (f["stale_days"] or 0) > 7]
    for f in stale_fields[:2]:
        hints.append(
            f"字段「{f['field']}」最新值止于 {f['last_date']}（比行情晚 {f['stale_days']} 天），"
            f"尾段因子值缺失，结论对该字段不成立。"
        )
    thin = [f for f in field_coverage if f["coverage"] is not None and f["coverage"] < 0.9]
    for f in thin[:2]:
        if f in stale_fields[:2]:
            continue
        hints.append(
            f"字段「{f['field']}」在调仓日平均覆盖 {f['coverage'] * 100:.0f}%，低于 90%，因子值依赖少量股票。"
        )
    if not hints:
        hints.append("相关性与增量未触发明显告警；仍需用滚动窗口复核稳定性。")

    _tick("汇总诊断结果", 0.95)
    exposure: dict = {}
    try:
        from .factor_exposure import exposure_report
        last_d = dates[-1]
        last_ranks = ranks_by_date[-1][last_d]
        comp_last = sum(w * r.fillna(0.0) for w, r in zip(weights, last_ranks))
        comp_last = comp_last.where(pd.concat(last_ranks, axis=1).notna().all(axis=1)
                                    & pit.field("is_listed").loc[last_d].fillna(False).astype(bool)
                                    & ~pit.field("is_delisted").loc[last_d].fillna(True).astype(bool)
                                    & pit.field("has_market_row").loc[last_d].fillna(False).astype(bool)
                                    & close.loc[last_d].notna() & pit.field("adjustment_factor").loc[last_d].notna())
        exposure = exposure_report(
            close=close.loc[last_d],
            industry=panel["industry"].loc[last_d] if "industry" in panel else pd.Series(dtype=object),
            total_mv=panel["total_mv"].loc[last_d] if "total_mv" in panel else pd.Series(dtype=float),
            amount=panel["amount"].loc[last_d],
            member=member.loc[last_d], scores=comp_last,
            top_n=top_n,
            max_weight=float(payload.get("max_weight") or 0.05),
            industry_deviation=float(payload.get("industry_deviation") or 0.05),
        )
        exposure["date"] = str(last_d.date())
    except Exception as exc:  # noqa: BLE001 — 暴露失败不阻断主诊断
        exposure = {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "metric_version": METRIC_VERSION,
        "target_snapshots": target_rows,
        "target_comparison": comparisons,
        "window": {
            "start": str(dates[0].date()), "end": str(dates[-1].date()),
            "n_dates": len(dates), "universe": universe,
            "horizon": horizon, "rebalance_days": step, "top_n": top_n,
            "method": "rank_pct[-1,1] 加权合成；IC=Spearman(score, close[t+h+1]/open[t+1]-1)",
        },
        "coverage": {
            "mean_stocks": int(round(float(np.mean(valid_counts)))) if valid_counts else 0,
            "min_stocks": int(min(valid_counts)) if valid_counts else 0,
        },
        "label": {
            "mean_labeled": int(round(float(np.mean(labeled_counts)))) if labeled_counts else 0,
            "missing_ratio": round(1 - sum(labeled_counts) / max(1, sum(valid_counts)), 4)
            if labeled_counts else None,
            "n_dates": len(labeled_counts),
            "note": "截面排名只用当日成员与因子值；未来收益仅用于评价，标签未成熟的股票会计入缺失比例而不是被提前剔除。",
        },
        "factors": factor_stats,
        "corr": {
            "names": names,
            "matrix": [[round(float(x), 4) if np.isfinite(x) else None for x in row] for row in corr],
            "avg_abs_offdiag": round(avg_abs_corr, 4) if avg_abs_corr is not None else None,
            "max_pair": pair,
        },
        "orthogonal": ortho,
        "composite": {
            **comp,
            "net_incremental_icir": round(net_icir, 4) if net_icir is not None else None,
            "net_incremental_ic": round(net_ic, 6) if net_ic is not None else None,
            "best_single": {"name": best_single["name"], "icir": best_single["icir"]},
            "drop_one": drop_one,
        },
        "stability": stability,
        "field_coverage": field_coverage,
        "exposure": exposure,
        "hints": hints,
        "claim_boundary": "描述性诊断：未计交易成本、未做样本外切分、未验证容量；不得据此宣称可交易收益。",
    }


def payload_hash(payload: dict) -> str:
    body = json.dumps([METRIC_VERSION,payload], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def cache_path(key: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{key}.json"


def load_cached(key: str) -> dict | None:
    p = cache_path(key)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("status") != "done":
        return None
    return data


def save_cached(key: str, result: dict) -> None:
    p = cache_path(key)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"status": "done", "at": datetime.now(timezone.utc).isoformat(),
                               "result": result}, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


# ---------------------------------------------------------------------------
# 后台任务：面板装载耗时较长，接口只登记与轮询，不阻塞请求线程
# ---------------------------------------------------------------------------

_JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()
TIMEOUT_SECONDS = 600
STALL_SECONDS = 90


class DiagnosticsCancelled(Exception):
    """用户在界面上取消了诊断任务。"""


class DiagnosticsTimeout(Exception):
    """诊断超过内部预算，主动终止并回传原因。"""


def _run(key: str, payload: dict) -> None:
    started = time.time()

    def checkpoint(stage: str, progress: float) -> None:
        now_ts = time.time()
        with _LOCK:
            job = _JOBS.setdefault(key, {"status": "running", "started": started})
            job.update(stage=stage, progress=round(min(max(progress, 0.0), 1.0), 3),
                       last_stage_at=now_ts)
            cancel = bool(job.get("cancel"))
        if cancel:
            raise DiagnosticsCancelled("用户取消")
        if now_ts - started > TIMEOUT_SECONDS:
            raise DiagnosticsTimeout(
                f"诊断超过 {TIMEOUT_SECONDS} 秒仍未完成（当前阶段：{stage}），"
                "可能是 PIT 面板装载或数据 IO 阻塞；已终止，请缩小区间或稍后重试")

    try:
        result = calculate(payload, progress=checkpoint, cancelled=lambda: bool(
            _JOBS.get(key, {}).get("cancel")))
        save_cached(key, result)
        with _LOCK:
            _JOBS[key] = {"status": "done", "result": result, "stage": "完成",
                          "progress": 1.0, "started": started,
                          "elapsed": round(time.time() - started, 1),
                          "at": datetime.now(timezone.utc).isoformat()}
    except DiagnosticsCancelled:
        with _LOCK:
            _JOBS[key] = {"status": "cancelled", "stage": "已取消", "started": started,
                          "elapsed": round(time.time() - started, 1),
                          "error": "诊断已被用户取消"}
    except DiagnosticsTimeout as exc:
        with _LOCK:
            _JOBS[key] = {"status": "error", "stage": "超时", "started": started,
                          "elapsed": round(time.time() - started, 1), "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 — 结果回传给轮询方
        with _LOCK:
            _JOBS[key] = {"status": "error", "stage": "失败", "started": started,
                          "elapsed": round(time.time() - started, 1),
                          "error": f"{type(exc).__name__}: {exc}"}


def start_job(payload: dict) -> dict:
    factors = payload.get("factors")
    if not isinstance(factors, list) or not 1 <= len(factors) <= 10:
        raise ValueError("需要 1—10 个因子")
    for f in factors:
        if not isinstance(f, dict) or not str(f.get("expression") or "").strip():
            raise ValueError("每个因子必须带 expression")
    checked_parameters(payload)
    key = payload_hash(payload)
    cached = load_cached(key)
    if cached is not None:
        return {"jobId": key, "status": "done", "cached": True}
    with _LOCK:
        job = _JOBS.get(key)
        if job and job.get("status") == "running":
            return {"jobId": key, "status": "running", "cached": False}
        _JOBS[key] = {"status": "running", "stage": "排队中", "progress": 0.0,
                      "started": time.time(), "last_stage_at": time.time(),
                      "at": datetime.now(timezone.utc).isoformat()}
    threading.Thread(target=_run, args=(key, payload), daemon=True).start()
    return {"jobId": key, "status": "running", "cached": False}


def get_job(job_id: str) -> dict:
    with _LOCK:
        job = _JOBS.get(job_id)
        if job:
            out = dict(job)
            started = out.get("started")
            if out.get("status") == "running" and started:
                out["elapsed"] = round(time.time() - started, 1)
                last = out.get("last_stage_at")
                if last and time.time() - last > STALL_SECONDS:
                    out["stalled_seconds"] = round(time.time() - last, 1)
                    out["hint"] = (f"阶段「{out.get('stage', '未知')}」已 "
                                   f"{out['stalled_seconds']:.0f} 秒无进展，"
                                   "可能是面板装载或数据 IO 阻塞；可取消后重试")
            out["timeout_seconds"] = TIMEOUT_SECONDS
            return out
    cached = load_cached(job_id)
    if cached is not None:
        return {"status": "done", "result": cached["result"], "cached": True}
    return {"status": "unknown"}


def cancel_job(job_id: str) -> dict:
    with _LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise ValueError("诊断任务不存在或已结束")
        if job.get("status") != "running":
            return {"status": job.get("status")}
        job["cancel"] = True
        job["stage"] = "取消中"
    return {"status": "cancelling"}
