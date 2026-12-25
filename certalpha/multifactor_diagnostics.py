# -*- coding: utf-8 -*-
"""组合层诊断 — 因子相关性、正交化建议、组合 IC/ICIR 与净增量。

口径（与模拟账户保持一致，避免“诊断一套、执行另一套”）：
- 横截面：每个交易日只用当日可得信息（universe 成员 + 有收盘价 + 因子值）
  形成排名；未来收益不参与选股集合，只在评价 IC 时筛出已成熟标签；
- 因子值：先按当日横截面百分位排序映射到 [-1, 1]（与 paper_trading.signal 相同）；
- 组合分数：Σ wᵢ·rankᵢ / Σ wᵢ，权重按绝对值归一；
- 前瞻收益：close[t+h]/open[t+1]-1（T+1 开盘成交、持有 h 日），与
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
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .multifactor_synth import PIT_ADJUSTMENT, PIT_ASOF_RULE, PIT_FIELDS, ranked_composite, _filter_stocks
from .pit_data import get_panel
from .research_cache import FACTORS, digest, reusable_panel
from .multifactor_comparison import DRAWS, SEED, compare_weights, correlation_report, paired_delta
from .panel_loader import build_fwd_returns
from .multifactor_contract import FlatSignal, direction_of, require_spread, validate_factors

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


METRIC_VERSION = "spearman-paired-rolling-v7"


def checked_parameters(payload):
    validate_factors(payload["factors"])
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
    if len(x) < 10 or x.s.std(ddof=0) < 1e-10:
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


def _evaluation_dates(index, start, end, step, horizon, limit):
    # Only calendar maturity determines eligibility. Never pick dates by future returns.
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("交易日期重复或乱序")
    calendar = index[index <= end]
    scheduled = calendar[calendar >= start][::step]
    mature = scheduled[scheduled.isin(calendar[:-horizon])]
    return list(mature[-limit:] if limit is not None else mature)


def _panel_key(payload, pit, start, end):
    # Include actual values: revisions need not change the supplier manifest.
    panel = pd.DataFrame(pit.data, copy=False)
    digest = hashlib.sha256(str(list(panel.columns)).encode())
    digest.update(pd.util.hash_pandas_object(panel, index=True).values.tobytes())
    return payload_hash({**payload, "start": str(start.date()), "end": str(end.date()),
                         "asof_rule": PIT_ASOF_RULE, "adjustment": PIT_ADJUSTMENT,
                         "query": getattr(pit, "metadata", {}).get("query_hash"),
                         "panel": digest.hexdigest()})


def calculate(payload: dict, progress=None, cancelled=None, *, use_cache=False) -> dict:
    """执行一次组合诊断。payload 见 start_job() 的校验。"""
    def _tick(stage: str, frac: float) -> None:
        if progress is not None:
            progress(stage, frac)
        if cancelled is not None and cancelled():
            raise DiagnosticsCancelled("用户取消")

    _tick("校验参数", 0.02)
    factors = payload["factors"]
    universe = str(payload.get("universe") or "hs300")
    step = payload.get("rebalance_days", 5)
    horizon = payload.get("horizon", step)
    start = str(payload.get("start") or "")
    end = str(payload.get("end") or "")
    max_dates = payload.get("max_dates", 24)
    if max_dates is not None and (type(max_dates) is not int or max_dates < 1):
        raise ValueError("调仓期数须为正整数或全部")
    if not 1 <= len(factors) <= 10:
        raise ValueError("诊断需要 1—10 个因子")
    if type(horizon) is not int or not 1 <= horizon <= 60:
        raise ValueError("持有期需在 1—60 个交易日")
    if type(step) is not int or not 1 <= step <= 60:
        raise ValueError("调仓间隔需在 1—60 个交易日")

    top_n, weights = checked_parameters(payload)
    names, exprs = [], []
    for i, f in enumerate(factors):
        names.append(str(f.get("name") or f"因子{i + 1}")[:40])
        exprs.append(_validate_expression(f.get("expression")))


    now = pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None)
    end_ts = pd.Timestamp(end) if end else now.normalize() - pd.Timedelta(days=int(now.hour < 18))
    floor = pd.Timestamp("2012-01-01")
    if start:
        start_ts = pd.Timestamp(start)
    elif max_dates is None:
        start_ts = floor
    else:
        lookback = min(6000, max(730, 2 * (step * max_dates + horizon)))
        start_ts = max(floor, end_ts - pd.Timedelta(days=lookback))
    if pd.isna(start_ts) or pd.isna(end_ts) or end_ts <= start_ts:
        raise ValueError("结束日必须晚于开始日")
    warmup_ts = start_ts - pd.Timedelta(days=240)

    needed = {"close", "open", "universe_member", "industry", "total_mv", "amount", "is_listed", "is_delisted", "has_market_row", "adjustment_factor"}
    from .csmar_loader import _UNIVERSE_INDEX
    from .factor_contract import CSMAR_FINANCE_FIELDS, CSMAR_DERIVED_FIELDS
    pinned = universe not in _UNIVERSE_INDEX
    if pinned:
        # Independent ten-index snapshots have their own quarantine policy
        # and do not contain the industry classification panel.
        needed.discard("industry")
    financial = CSMAR_FINANCE_FIELDS | CSMAR_DERIVED_FIELDS
    finance_exprs = set()
    for expr in exprs:
        inputs = {node.id for node in ast.walk(ast.parse(expr, mode="eval")) if isinstance(node, ast.Name)}
        needed.update(inputs & (PIT_FIELDS | financial))
        if inputs & financial:
            finance_exprs.add(expr)

    _tick("加载行情面板", 0.06)
    query = dict(
        fields=sorted(needed), universe=universe,
        start=str(warmup_ts.date()), end=str(end_ts.date()),
        asof_rule=PIT_ASOF_RULE, adjustment=PIT_ADJUSTMENT,
        **({"quarantine_invalid": True} if finance_exprs and not pinned else {}),
    )
    def result_key(source):
        return digest([METRIC_VERSION, source, payload, str(start_ts), str(end_ts)])

    def lookup(source):
        key = result_key(source)
        entry = load_cached(key)
        if entry and entry["result"].get("cache_key") == key:
            return entry["result"]

    pit, source, hit = reusable_panel(get_panel, query, use_cache, lookup)
    if pit is None:
        _tick("已核验诊断缓存", 0.98)
        return {**hit, "cache_hit": True, "cache_usage": {"panel": "skipped", "factor_hits": 0}}
    # Keep PIT metadata on the source. A local frame avoids pandas copying the
    # entire historical membership audit on every slice, rank and arithmetic op.
    panel = pd.DataFrame(pit.data, copy=False)
    _tick("核对数据版本", 0.07)
    cache_key = result_key(source) if source else _panel_key(payload, pit, start_ts, end_ts)
    if use_cache and not source:
        cached = load_cached(cache_key)
        if cached and cached["result"].get("cache_key") == cache_key:
            return {**cached["result"], "cache_hit": True}
    blocks = {k: panel[k] for k in needed}
    close = blocks["close"]
    open_ = blocks["open"]
    member = blocks["universe_member"]

    from .orchestrator import compile_expression
    from .spec import FactorSpec

    meta = getattr(pit, "metadata", {})
    blocked = meta.get("finance", {}).get("blocked_financial_versions", [])
    cutoffs = {}
    for incident in blocked:
        code = incident["code"]
        cutoffs[code] = min(cutoffs.get(code, pd.Timestamp.max), pd.Timestamp(incident["effective_date"]))
    frame_ranks: list[pd.DataFrame] = []
    factor_hits = 0
    # A factor's raw values are independent of portfolio weights and direction.
    # Ablations can drop a whole field. Bind the actual inputs of each expression
    # plus the implicit membership mask used by rank, independently of other factors.
    hashes = {}
    def factor_identity(expr, params):
        names = {n.id for n in ast.walk(ast.parse(expr, mode="eval")) if isinstance(n, ast.Name)}
        deps = sorted((names & blocks.keys()) | {"universe_member", "close"})
        for field in deps:
            if field not in hashes:
                frame = blocks[field]
                h = hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
                h.update(str(list(zip(frame.columns, frame.dtypes))).encode())
                hashes[field] = h.hexdigest()
        return digest([METRIC_VERSION, universe, PIT_ADJUSTMENT, PIT_ASOF_RULE, expr, params,
                       meta.get("source_version"), [(name, hashes[name]) for name in deps]])
    for name, expr, factor in zip(names, exprs, factors):
        _tick(f"计算因子值 {len(frame_ranks) + 1}/{len(names)}",
              0.08 + 0.32 * len(frame_ranks) / max(1, len(names)))
        spec = FactorSpec(
            factor_id=f"_diag_{hashlib.sha1(expr.encode()).hexdigest()[:8]}",
            hypothesis="组合诊断", economic_rationale="portfolio diagnostics",
            expression=expr, params=factor.get("params", {}),
        )
        factor_key = factor_identity(expr, factor.get("params", {})) if use_cache else None
        found = FACTORS.get(factor_key) if use_cache else None
        if found is None:
            values = compile_expression(spec, panel)(panel)
            if not isinstance(values, pd.DataFrame):
                raise ValueError(f"{name} 的表达式返回的不是面板序列")
            if use_cache:
                FACTORS.put(factor_key, values)
        else:
            values = found[0]
            factor_hits += 1
        values = values.reindex(index=panel.index, columns=close.columns) * direction_of(factor)
        # Rolling or lagged expressions can otherwise revive a quarantined value.
        if expr in finance_exprs:
            for code, cutoff in cutoffs.items():
                if code in values.columns:
                    values.loc[values.index >= cutoff, code] = np.nan
        frame_ranks.append(values)

    fwd = build_fwd_returns(close, horizon, open_=open_.replace(0, np.nan), timing="next_open")
    fwd = fwd.where(np.isfinite(fwd))
    dates = _evaluation_dates(close.index, start_ts, end_ts, step, horizon, max_dates)
    for d in dates:
        if (member.loc[d].fillna(False).astype(bool) & close.loc[d].gt(0)).sum() < 20:
            raise ValueError(f"{d.date()} 股票覆盖不足 20 只，请检查数据覆盖")
    if len(dates) < 3:
        raise ValueError("可用调仓日不足 3 个，请放宽区间或检查数据覆盖")

    ranks_by_date: list[dict] = []
    ic_factor: list[list[float]] = [[] for _ in names]
    ic_composite: list[float] = []
    comp_dates: list[pd.Timestamp] = []
    coverage: list[list[float]] = [[] for _ in names]
    market_counts: list[int] = []
    valid_counts: list[int] = []
    labeled_counts: list[int] = []

    target_rows, comparisons = [], []
    common_single = [[] for _ in names]
    for idx, d in enumerate(dates):
        _tick(f"逐截面计算 {idx + 1}/{len(dates)}", 0.42 + 0.45 * (idx + 1) / max(1, len(dates)))
        base = member.loc[d].fillna(False).astype(bool) & (close.loc[d].fillna(0) > 0)
        ranks = []
        for i in range(len(names)):
            r, both, fwd_rank = _rank_and_label(frame_ranks[i].loc[d], fwd.loc[d], member.loc[d].fillna(False).astype(bool))
            ranks.append(r)
            coverage[i].append(float((base & r.notna()).sum() / max(1, int(base.sum()))))
            both &= base
            if both.sum() >= 10:
                ic_factor[i].append(rank_ic(r[both], fwd.loc[d]))
        ranks_by_date.append({d: ranks})
        fields = {k: blocks[k].loc[d] for k in ("universe_member","is_listed","is_delisted","close","has_market_row","adjustment_factor")}
        values = [frame.loc[d] for frame in frame_ranks]
        comp, target = target_snapshot(values, weights, fields, top_n)
        if len(values) >= 2:
            try:
                _, before = target_snapshot(values[:-1], weights[:-1], fields, top_n)
            except FlatSignal:
                before = pd.Series(dtype=float)
            sector = panel["industry"].loc[d] if "industry" in panel else pd.Series(dtype=object)
            comparisons.append({"date": str(d.date()), **compare_targets(before, target, top_n, sector, base)})
        target_rows.append({"date": str(d.date()), "targets": [{"instrument": str(c), "score": float(comp[c]), "weight": float(w)} for c,w in target.items()]})
        scored = base & comp.notna()
        both = scored & np.isfinite(fwd.loc[d])
        if both.sum() >= 10:
            ic_composite.append(rank_ic(comp[both], fwd.loc[d]))
            for j, r in enumerate(ranks):
                common_single[j].append(rank_ic(r[both], fwd.loc[d]))
            comp_dates.append(d)
        market_counts.append(int(base.sum()))
        valid_counts.append(int(scored.sum()))
        labeled_counts.append(int(both.sum()))

    if not ranks_by_date:
        raise ValueError("没有可用的横截面（股票数不足）")

    _tick("计算相关矩阵和配对增量", .87)
    k = len(names)
    rank_rows = [row[d] for row, d in zip(ranks_by_date, dates)]
    corr_report = correlation_report(names, rank_rows)
    block_floor = math.ceil(horizon / step)

    factor_stats = []
    for i, name in enumerate(names):
        s = _summary(ic_factor[i])
        s.update({
            "name": name,
            "expression": exprs[i], "direction": direction_of(factors[i]),
            "weight": round(weights[i], 4),
            "coverage": round(float(np.mean(coverage[i])), 4) if coverage[i] else None,
        })
        factor_stats.append(s)

    # Fixed input order, never chosen by the realized evaluation ICIR.
    # Fit OLS at signal time, without conditioning on future label availability.
    ortho = []
    for i in range(k):
        residual_ic, before, after = [], [], []
        for d, rs in zip(dates, rank_rows):
            prefix = pd.concat(rs[:i+1], axis=1)
            valid = prefix.notna().all(axis=1) & close.loc[d].gt(0)
            x = prefix.loc[valid].to_numpy(dtype=float)
            if len(x) < 10:
                continue
            labels = fwd.loc[d].loc[valid]
            residual = _orthogonal_residual(x[:, i], x[:, :i])
            residual_ic.append(rank_ic(pd.Series(residual, index=labels.index), labels))
            if i:
                old = sum(r*w for r,w in zip(rs[:i],weights[:i]))
                new = old + rs[i]*weights[i]
                before.append(rank_ic(old[valid] / sum(weights[:i]), labels))
                after.append(rank_ic(new[valid] / sum(weights[:i+1]), labels))
        st = _summary(residual_ic)
        delta = paired_delta(after, before, min_block=block_floor) if i else None
        ortho.append(dict(name=names[i], order=i+1, residual_ic_mean=st["ic_mean"],
                          residual_icir=st["icir"], residual_n=st["n"], addition=delta,
                          incremental_icir=delta["delta_icir"] if delta else None))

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

    common = np.asarray([ic_composite, *common_single], dtype=float).T
    common = common[np.isfinite(common).all(axis=1)]
    best = paired_delta(common[:,0], common[:,1:], min_block=block_floor)
    best_single = {"name": "不可比较", "icir": None}
    net_ic = None
    if best["delta_icir"] is not None:
        controls = common[:,1:]
        winner = int(np.argmax(controls.mean(axis=0)/controls.std(axis=0, ddof=1)))
        best_single = {"name": names[winner], "icir": best["before_icir"]}
        net_ic = round(float(common[:,0].mean() - controls[:,winner].mean()),6)
    net_icir = best["delta_icir"]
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
        delta = paired_delta(full, paired, min_block=block_floor)
        drop_one.append(dict(name=names[i], icir_without=delta["before_icir"], **delta,
                             own_coverage_mean=float(np.mean(counts)), own_sample=_summary(own)))

    hints = []
    affected = sorted(cutoffs)
    if pinned:
        hints.append("使用独立十指数冻结快照及其财务隔离规则。快照未提供行业分类，行业暴露无法核验。")
    if affected:
        hints.append(f"财务时点核查涉及 {len(affected)} 只股票，自各自首个异常生效日隔离相关证券的财务字段，未用旧值填补。")
    pair = corr_report["max_pair"]
    if pair and pair["mean_abs"] >= 0.6:
        hints.append(f"{pair['a']} 与 {pair['b']} 平均绝对相关 {pair['mean_abs']:.2f}，有符号均值 {pair['corr']:.2f}。请复核持仓重合度和方向变化。")
    if best["ci95"] and best["ci95"][0] <= 0 <= best["ci95"][1]:
        hints.append("组合相对最强单因子的配对区间包含零，当前窗口无法确认稳定增量。")
    if net_icir is not None and net_icir <= 0:
        hints.append(f"配对组合 ICIR {best['after_icir']:.3f} 未超过最强单因子「{best_single['name']}」{best_single['icir']:.3f}，该窗口的信号 ICIR 差值未提升。")
    elif net_icir is not None:
        hints.append(f"配对组合 ICIR {best['after_icir']:.3f} 高于最强单因子「{best_single['name']}」{best_single['icir']:.3f}，同样本 ICIR 差值 {net_icir:+.3f}。")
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

    _tick("计算已到期日度 IC", .88)
    eligible = (member.fillna(False).astype(bool) & blocks["is_listed"].fillna(False).astype(bool)
                & ~blocks["is_delisted"].fillna(True).astype(bool)
                & blocks["has_market_row"].fillna(False).astype(bool)
                & close.notna() & blocks["adjustment_factor"].notna())
    comparison = compare_weights(dates=dates, values=frame_ranks, ranks=rank_rows, weights=weights,
                                 fwd=fwd, member=member, close=close, eligible=eligible,
                                 horizon=horizon, step=step, top_n=top_n, rank_ic=rank_ic,
                                 summary=_summary, tick=_tick)
    _tick("汇总诊断结果", 0.95)
    exposure: dict = {}
    try:
        from .factor_exposure import exposure_report
        last_d = close.index[close.index <= end_ts][-1]
        comp_last = ranked_composite([v.loc[last_d] for v in frame_ranks], weights,
                                     member.loc[last_d].fillna(False).astype(bool))
        comp_last = comp_last.where(comp_last.notna()
                                    & blocks["is_listed"].loc[last_d].fillna(False).astype(bool)
                                    & ~blocks["is_delisted"].loc[last_d].fillna(True).astype(bool)
                                    & blocks["has_market_row"].loc[last_d].fillna(False).astype(bool)
                                    & close.loc[last_d].notna() & blocks["adjustment_factor"].loc[last_d].notna())
        require_spread(comp_last)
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
        if pinned:
            exposure = {"error": "十指数快照未提供行业分类，无法核验行业暴露。"}
    except Exception as exc:  # noqa: BLE001 — 暴露失败不阻断主诊断
        exposure = {"error": f"{type(exc).__name__}: {exc}"}
    result = {
        "metric_version": METRIC_VERSION, "cache_key": cache_key, "cache_hit": False,
        "cache_usage": {"panel": "hit" if hit else "loaded", "factor_hits": factor_hits},
        "target_snapshots": target_rows,
        "pit_evidence": {"source_version": meta.get("source_version") or meta.get("finance", {}).get("version"),
                         "query_hash": meta.get("query_hash"),
                         "snapshot_sha256": meta.get("universe_coverage", {}).get("snapshot_sha256"),
                         "snapshot_quarantine": meta.get("finance", {}).get("quarantined_codes", []),
                         "roster_sha256": meta.get("universe_coverage", {}).get("roster_sha256"),
                         "financial_quarantine": affected,
                         "quarantine_from": {k: str(v.date()) for k, v in cutoffs.items()}, "financial_incidents": len(blocked)},
        "target_comparison": comparisons,
        "window": {
            "start": str(dates[0].date()), "end": str(dates[-1].date()),
            "n_dates": len(dates), "universe": universe,
            "requested_end": str(end_ts.date()), "market_end": str(close.index[-1].date()),
            "last_exit": str(close.index[close.index.get_loc(dates[-1]) + horizon].date()),
            "horizon": horizon, "rebalance_days": step, "top_n": top_n,
            "method": "rank_pct[-1,1] 加权合成；IC=Spearman(score, close[t+h]/open[t+1]-1)",
        },
        "coverage": {
            "mean_market_stocks": int(round(float(np.mean(market_counts)))),
            "min_market_stocks": int(min(market_counts)),
            "mean_stocks": int(round(float(np.mean(valid_counts)))) if valid_counts else 0,
            "min_stocks": int(min(valid_counts)) if valid_counts else 0,
        },
        "label": {
            "mean_labeled": int(round(float(np.mean(labeled_counts)))) if labeled_counts else 0,
            "missing_ratio": round(1 - sum(labeled_counts) / sum(valid_counts), 4)
            if sum(valid_counts) else None,
            "n_dates": len(labeled_counts),
            "note": "有效股票需有当日行情和完整合成得分。到期收益缺失率以有效股票为分母。",
        },
        "factors": factor_stats,
        "corr": corr_report,
        "weight_comparison": comparison,
        "bootstrap": dict(method="paired_circular_block_percentile", draws=DRAWS, seed=SEED, level=.95),
        "orthogonal": ortho,
        "composite": {
            **comp,
            "net_incremental_icir": net_icir,
            "paired_best": best,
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
    if use_cache:
        save_cached(cache_key, result)
    return result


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
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("result"), dict):
        return None
    if data.get("sha256") != digest([key, data["result"]]):
        return None
    if data.get("status") != "done" or data["result"].get("metric_version") != METRIC_VERSION:
        return None
    return data


def save_cached(key: str, result: dict) -> None:
    p = cache_path(key)
    tmp = p.with_suffix(f".{secrets.token_hex(6)}.tmp")
    tmp.write_text(json.dumps({"status": "done", "at": datetime.now(timezone.utc).isoformat(),
                               "result": result, "sha256": digest([key, result])}, ensure_ascii=False), encoding="utf-8")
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
            _JOBS.get(key, {}).get("cancel")), use_cache=True)
        checkpoint("保存诊断", 0.99)
        # Job handles are small references to immutable, input-specific results.
        save_cached(key, {"metric_version": METRIC_VERSION, "result_ref": result["cache_key"],
                          "cache_hit": result["cache_hit"]})
        with _LOCK:
            _JOBS.pop(key, None)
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
    # Job IDs identify a particular run, not a timeless result for a rolling request.
    request_key = payload_hash(payload)
    with _LOCK:
        for key, job in _JOBS.items():
            if job.get("request_key") == request_key and job.get("status") == "running" and not job.get("cancel"):
                return {"jobId": key, "status": "running", "cached": False}
        key = secrets.token_hex(8)
        _JOBS[key] = {"request_key": request_key, "status": "running", "stage": "排队中", "progress": 0.0,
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
        snapshot = cached["result"]
        if "result_ref" in snapshot:
            cached = load_cached(snapshot["result_ref"])
            if not cached or cached["result"].get("cache_key") != snapshot["result_ref"]:
                return {"status": "unknown"}
        return {"status": "done", "result": cached["result"], "cached": snapshot.get("cache_hit", False)}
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
