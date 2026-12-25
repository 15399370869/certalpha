"""Small, deliberately independent reference implementation for scoped evidence.

No production factor, label, prescreen, or portfolio helpers are imported here.
This is a computation cross-check, not an Alpha/OOS/portfolio validity test.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_files(entries: list[dict]) -> None:
    if not entries:
        raise ValueError("No source files declared")
    for entry in entries:
        path = Path(entry["path"])
        if not path.is_file() or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Content hash mismatch or missing file: {path}")


def raw_to_panels(raw: pd.DataFrame, symbols: list[str], *, before: str) -> dict:
    """Build adjusted OHLC panels by explicit row placement, without production IO.

    TRD_Dalyr is a locally stored vendor dataset, not an independently sourced
    exchange feed. Adjusted open = raw open * adjusted close / raw close.
    Nonpositive open/close/volume rows are unavailable; no forward fill.
    """
    required = {"Trddt", "Stkcd", "Opnprc", "Clsprc", "Adjprcwd", "Dnshrtrd"}
    if not required.issubset(raw.columns):
        raise ValueError("Raw source schema missing required columns")
    data = raw.copy()
    data["Trddt"] = pd.to_datetime(data["Trddt"], errors="raise")
    if data["Trddt"].isna().any() or (data["Trddt"] >= pd.Timestamp(before)).any():
        raise ValueError("Raw data touches or crosses the sealed boundary")
    if data.duplicated(["Trddt", "Stkcd"]).any():
        raise ValueError("Duplicate date/security records")
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("Invalid fixed security list")
    dates = pd.DatetimeIndex(sorted(data["Trddt"].unique()), name="date")
    positions = {date: i for i, date in enumerate(dates)}
    codes = {code: i for i, code in enumerate(symbols)}
    arrays = {field: np.full((len(dates), len(symbols)), np.nan)
              for field in ("open", "close", "volume")}
    for row in data.itertuples(index=False):
        if row.Stkcd not in codes:
            continue
        values = np.asarray([row.Opnprc, row.Clsprc, row.Adjprcwd, row.Dnshrtrd], float)
        if not np.isfinite(values).all() or (values <= 0).any():
            continue
        i, j = positions[row.Trddt], codes[row.Stkcd]
        arrays["open"][i, j] = row.Opnprc * (row.Adjprcwd / row.Clsprc)
        arrays["close"][i, j] = row.Adjprcwd
        arrays["volume"][i, j] = row.Dnshrtrd
    return {name: pd.DataFrame(arr, index=dates, columns=symbols)
            for name, arr in arrays.items()}


def evaluate_expression(expression: str, panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Interpret only arithmetic, delay, ts_delta and strict-window ts_mean.

    There is no eval/exec. Unsupported DSL fails closed instead of silently
    falling back to the production implementation.
    """
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ValueError("Expression exceeds independent reference limit")

    def visit(node):
        if isinstance(node, ast.Name) and node.id in {"open", "close", "volume"}:
            if node.id not in panels:
                raise ValueError(f"Unavailable field: {node.id}")
            return panels[node.id].copy()
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not np.isfinite(node.value):
                raise ValueError("Nonfinite constant")
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            result = visit(node.operand)
            return -result if isinstance(node.op, ast.USub) else result
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in {"delay", "ts_delta", "ts_mean"}:
                raise ValueError(f"Unsupported independent DSL: {node.func.id}")
            if len(node.args) != 2 or node.keywords:
                raise ValueError("Expected two positional arguments")
            frame, window = visit(node.args[0]), visit(node.args[1])
            if not isinstance(frame, pd.DataFrame) or type(window) is not int or not 1 <= window <= 252:
                raise ValueError("Expected panel and causal integer window 1..252")
            source = frame.to_numpy(dtype=float)
            out = np.full_like(source, np.nan)
            if node.func.id in {"delay", "ts_delta"}:
                out[window:] = source[:-window]
                if node.func.id == "ts_delta":
                    out = source - out
            else:
                for end in range(window - 1, len(source)):
                    out[end] = np.mean(source[end - window + 1:end + 1], axis=0)
            return pd.DataFrame(out, index=frame.index, columns=frame.columns)
        raise ValueError(f"Unsupported independent DSL node: {type(node).__name__}")

    result = visit(tree.body)
    if not isinstance(result, pd.DataFrame):
        raise ValueError("Expression must return a factor panel")
    if np.isinf(result.to_numpy()).any():
        raise ValueError("Infinite factor values are outside reference scope")
    return result


def next_open_labels(panels: dict, horizon: int = 5) -> pd.DataFrame:
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Invalid horizon")
    close, open_ = panels["close"], panels["open"]
    if not close.index.equals(open_.index) or not close.columns.equals(open_.columns):
        raise ValueError("Input axes do not align")
    out = np.full(close.shape, np.nan)
    c, o = close.to_numpy(), open_.to_numpy()
    for day in range(max(0, len(close) - horizon)):
        out[day] = c[day + horizon] / o[day + 1] - 1.0
    return pd.DataFrame(out, index=close.index, columns=close.columns)


def independent_metrics(factor: pd.DataFrame, labels: pd.DataFrame, n_top: int = 30) -> dict:
    if not factor.index.equals(labels.index) or not factor.columns.equals(labels.columns):
        raise ValueError("Factor and label axes do not align")
    if n_top < 1 or factor.empty:
        raise ValueError("Empty factor or invalid Top-N")
    daily_ic, daily_turn, daily_spread = {}, [], {}
    groups = [[] for _ in range(5)]
    old = np.zeros(factor.shape[1])
    for day, (date, row) in enumerate(factor.iterrows()):
        f = row.to_numpy(float)
        y = labels.loc[date].to_numpy(float)
        valid = np.isfinite(f) & np.isfinite(y)
        if valid.sum() >= 10:
            x, r = f[valid], y[valid]
            rho = float(spearmanr(x, r).statistic) if np.std(x) > 0 and np.std(r) > 0 else float("nan")
            daily_ic[date] = rho
            edges = np.unique(np.quantile(x, np.linspace(0, 1, 6)))
            if len(edges) >= 2:
                bins = np.clip(np.searchsorted(edges, x, side="left") - 1, 0, len(edges) - 2)
                for group in range(len(edges) - 1):
                    if np.any(bins == group):
                        groups[group].append(float(np.mean(r[bins == group])))
                if len(edges) >= 3:
                    daily_spread[date] = float(np.mean(r[bins == 0]) - np.mean(r[bins == len(edges) - 2]))
        eligible = [i for i, value in enumerate(f) if np.isfinite(value)]
        chosen = sorted(eligible, key=lambda i: (-f[i], i))[:n_top]
        weights = np.zeros(len(f))
        if chosen:
            weights[chosen] = 1.0 / len(chosen)
        # Production contract currently INCLUDES first day with zero turnover.
        daily_turn.append(0.0 if day == 0 else float(np.abs(weights - old).sum() / 2))
        old = weights
    series = pd.Series(daily_ic, dtype=float)
    mean = float(series.mean())
    std = float(series.std(ddof=1))
    ir = mean / std if std > 1e-12 else 0.0
    group_means = [round(float(np.mean(g)), 6) if g else 0.0 for g in groups]
    mono = float(spearmanr(group_means, range(5)).statistic) if np.std(group_means) > 1e-12 else 0.0
    diff = np.diff(group_means)
    return {
        "mean_rankic": round(mean, 5), "icir": round(ir, 4),
        "coverage": round(float(np.isfinite(factor.to_numpy()).mean()), 4),
        "turnover": round(float(np.mean(daily_turn)), 4),
        "annual_turnover": round(float(np.mean(daily_turn)) * 244, 2),
        "monotonicity": round(mono, 4), "strict_monotonic": bool((diff > 1e-9).all() or (diff < -1e-9).all()),
        "group_means": group_means,
        "top_bottom_spread": round(float(np.mean(list(daily_spread.values()))), 6) if len(daily_spread) > 2 else 0.0,
        "n_ic_days": len(series), "raw_mean_rankic": mean, "raw_icir": ir,
        "turnover_excluding_initial_day": float(np.mean(daily_turn[1:])) if len(daily_turn) > 1 else None,
        "daily_ic": {str(k.date()): v for k, v in daily_ic.items()},
        "daily_turnover": dict(zip([str(d.date()) for d in factor.index], daily_turn)),
        "daily_spread": {str(k.date()): v for k, v in daily_spread.items()},
    }


def compare_panels(a: pd.DataFrame, b: pd.DataFrame, atol: float = 1e-10, rtol: float = 1e-10) -> dict:
    axes = a.index.equals(b.index) and a.columns.equals(b.columns)
    if not axes:
        return {"passed": False, "axes_equal": False, "max_absolute_difference": None}
    x, y = a.to_numpy(float), b.to_numpy(float)
    valid = np.isfinite(x) & np.isfinite(y)
    nan_equal = np.array_equal(np.isnan(x), np.isnan(y))
    maximum = float(np.max(np.abs(x[valid] - y[valid]))) if valid.any() else None
    return {"passed": bool(nan_equal and np.allclose(x, y, atol=atol, rtol=rtol, equal_nan=True)),
            "axes_equal": True, "nan_positions_equal": nan_equal,
            "max_absolute_difference": maximum, "atol": atol, "rtol": rtol}


# ---------------------------------------------------------------------------
# Prescreen-card information metrics, independently reimplemented from the
# published card contract (no production helper is imported; see the module
# docstring).  Used by scripts/build_defense_replay_evidence.py for a
# field-by-field reconciliation against the production card.
# ---------------------------------------------------------------------------

def independent_cs_autocorr(factor: pd.DataFrame, max_days: int = 250) -> float:
    """截面滞后1日自相关的独立实现(公开读数口径: 相邻两日截面 Pearson 均值)。

    成对剔除 NaN; 有效对 <10 只的相邻日跳过; 任一侧为常数序列(方差 <1e-12)
    的相邻日跳过; 只统计最近 max_days 对。无可用相邻对时返回 0.0。
    """
    values = factor.to_numpy(dtype=float)
    correlations: list[float] = []
    for day in range(1, min(len(values), max_days + 1)):
        previous, current = values[day - 1], values[day]
        mask = ~(np.isnan(previous) | np.isnan(current))
        if int(mask.sum()) < 10:
            continue
        a, b = previous[mask], current[mask]
        if a.std() < 1e-12 or b.std() < 1e-12:
            continue
        correlations.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(correlations)) if correlations else 0.0


def independent_cs_autocorr_curve(
    factor: pd.DataFrame,
    lags: tuple[int, ...] = (1, 2, 3, 5, 10),
    max_days: int = 250,
) -> dict:
    """自相关衰减曲线 ρ(k) 与信号半衰期的独立实现(读数升级 #5 口径)。

    ρ(k) = 最近 max_days 个起始日内 (t−k, t) 截面 Pearson 均值, 逐 lag 四舍五入
    到4位; 半衰期由 ρ(k) ≈ ρ0·exp(−k/τ) 的 ln 线性最小二乘得 τ·ln2, 只取
    ρ(k) > 1e-6 的点; 斜率非负或点不足 → None(当日衰减完)。
    返回 {"autocorr_lags": {lag: ρ}, "signal_halflife_days": τ·ln2 | None}。
    """
    values = factor.to_numpy(dtype=float)
    n = len(values)
    curve: dict[int, float] = {}
    for lag in lags:
        if lag >= n:
            continue
        correlations: list[float] = []
        for day in range(lag, min(n, max_days + lag)):
            previous, current = values[day - lag], values[day]
            mask = ~(np.isnan(previous) | np.isnan(current))
            if int(mask.sum()) < 10:
                continue
            a, b = previous[mask], current[mask]
            if a.std() < 1e-12 or b.std() < 1e-12:
                continue
            correlations.append(float(np.corrcoef(a, b)[0, 1]))
        curve[lag] = round(float(np.mean(correlations)), 4) if correlations else 0.0
    points = [(lag, rho) for lag, rho in curve.items() if rho > 1e-6]
    halflife: float | None = None
    if len(points) >= 2:
        xs = np.array([lag for lag, _ in points], dtype=float)
        ys = np.array([rho for _, rho in points], dtype=float)
        slope, _ = np.polyfit(xs, np.log(ys), 1)
        if slope < -1e-9:
            halflife = round(float((-1.0 / slope) * np.log(2.0)), 2)
    return {"autocorr_lags": curve, "signal_halflife_days": halflife}


def independent_monthly_ic_pos_share(daily_ic) -> tuple[float, int]:
    """月度 IC 正号占比的独立实现(读数口径: 日度 IC 按月取均值, 月均为正占比)。

    输入: dict{日期: IC}(independent_metrics 的 daily_ic)或已对齐的 Series。
    月均含 NaN 视为非正; 空输入或无法解析为日期索引 → (0.0, 0)。
    """
    if isinstance(daily_ic, pd.Series):
        series = daily_ic.astype(float)
    else:
        series = pd.Series(dict(daily_ic), dtype=float)
    if len(series) == 0:
        return 0.0, 0
    try:
        series.index = pd.to_datetime(series.index)
    except (TypeError, ValueError):
        return 0.0, 0
    monthly = series.groupby(series.index.to_period("M")).mean()
    n_months = int(len(monthly))
    if n_months == 0:
        return 0.0, 0
    return float((monthly > 0).sum() / n_months), n_months


def independent_monotonicity_pvalue(group_means: list, n_perm: int = 1000, seed: int = 42) -> float | None:
    """分组单调性置换检验 p 值的独立实现(读数升级 #4 口径)。

    H0: 组均值对组序号可交换。使用 scipy Spearman 独立复算；
    <=7 组枚举所有排列，较多组使用 Monte Carlo 加一校正。
    该零假设不等同于整个因子无预测能力。
    """
    cleaned = [group for group in group_means if group is not None]
    if len(cleaned) < 3 or len(cleaned) != len(group_means):
        return None
    x = np.arange(len(cleaned), dtype=float)
    y = np.asarray(cleaned, dtype=float)
    if not np.isfinite(y).all() or type(n_perm) is not int or n_perm <= 0:
        return None
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 1.0
    rho_observed = float(spearmanr(x, y).statistic)
    if len(y) <= 7:
        from itertools import permutations
        exceed = total = 0
        for perm in permutations(y):
            total += 1
            exceed += abs(float(spearmanr(x, perm).statistic)) >= abs(rho_observed) - 1e-12
        return exceed / total
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(int(n_perm)):
        permuted = rng.permutation(y)
        if permuted.std() < 1e-12:
            continue
        rho_permuted = float(spearmanr(x, permuted).statistic)
        if abs(rho_permuted) >= abs(rho_observed) - 1e-12:
            exceed += 1
    return (exceed + 1) / float(n_perm + 1)


def independent_turnover_profile(factor: pd.DataFrame, n_top: int = 30) -> dict:
    """Top-N 等权组合逐日单边换手序列与统计的独立实现(P1-3 公开口径)。

    每期取因子值最大的至多 min(n_top, 可选数) 只等权(1/N, 其余 0; 并列按
    列序; NaN 当期不可入选), 日换手 = 0.5·Σ|w_t − w_{t−1}|; 首日无前值记
    0.0 并计入分母(零换手日不剔除)。返回:
      daily                 逐日序列(与因子同长)
      mean_daily_turnover   全日均值(分母含零换手日)
      mean_turnover_days    换手>0 日均值(无换手日 → NaN)
      median / p95          全日序列中位数与95%分位
      n_valid_days / n_zero_days / n_rebalance_days / first_day_excluded
    """
    if factor.empty:
        return {"daily": [], "mean_daily_turnover": 0.0, "mean_turnover_days": 0.0,
                "median": 0.0, "p95": 0.0, "n_valid_days": 0, "n_zero_days": 0,
                "n_rebalance_days": 0, "first_day_excluded": 0}
    values = factor.to_numpy(dtype=float)
    n_days, n_cols = values.shape
    width = min(int(n_top), n_cols)
    daily: list[float] = []
    previous = np.zeros(n_cols, dtype=float)
    for day in range(n_days):
        row = values[day]
        eligible = [i for i in range(n_cols) if not np.isnan(row[i])]
        chosen = sorted(eligible, key=lambda i: (-row[i], i))[:width]
        weights = np.zeros(n_cols, dtype=float)
        if chosen:
            weights[chosen] = 1.0 / len(chosen)
        daily.append(0.0 if day == 0 else float(np.abs(weights - previous).sum() / 2.0))
        previous = weights
    array = np.asarray(daily, dtype=float)
    positive = array[array > 0]
    return {
        "daily": daily,
        "mean_daily_turnover": float(array.mean()),
        "mean_turnover_days": float(positive.mean()) if len(positive) else float("nan"),
        "median": float(np.median(array)),
        "p95": float(np.quantile(array, 0.95)),
        "n_valid_days": int(len(array)),
        "n_zero_days": int((array <= 0).sum()),
        "n_rebalance_days": int((array > 0).sum()),
        "first_day_excluded": 0,
    }


def independent_prescreen_reasons(
    n_ic_days: int,
    coverage_raw: float,
    mean_rankic_raw: float,
    icir_raw: float,
    turnover_raw: float | None,
    *,
    min_abs_rankic: float = 0.02,
    min_icir: float = 0.3,
    min_coverage: float = 0.8,
    max_turnover: float | None = 3.0,
    turnover_n_top: int = 30,
) -> dict:
    """按公开预筛判定合同独立推导失败原因清单(预筛拒绝原因逐字段对账)。

    顺序与生产合同一致: 有效截面日 <20 → 只给"有效截面日不足"早退;
    否则依次 换手 → |RankIC| → ICIR → 覆盖率。所有拒绝字符串用未经四舍五入
    的原始读数按生产模板格式化(换手先 round4 再 :.2f), 供与生产 failures
    做逐字相等比对。返回 {"failures": [...], "early_exit": bool, "icir_valid": bool}。
    """
    if n_ic_days < 20:
        return {"failures": [f"有效截面日不足({n_ic_days}<20)"],
                "early_exit": True, "icir_valid": False}
    failures: list[str] = []
    if max_turnover is not None and turnover_raw is not None:
        turnover = round(float(turnover_raw), 4)
        if turnover > max_turnover:
            failures.append(
                f"日均单边换手={turnover:.2f} > {max_turnover} "
                f"(Top-{turnover_n_top} 等权组合, 分母含零换手日)")
    if abs(mean_rankic_raw) < min_abs_rankic:
        failures.append(f"|RankIC|={abs(mean_rankic_raw):.4f} < {min_abs_rankic}")
    if icir_raw < min_icir:
        failures.append(f"ICIR={icir_raw:.3f} < {min_icir}")
    if coverage_raw < min_coverage:
        failures.append(f"覆盖率={coverage_raw:.2%} < {min_coverage:.0%}")
    return {"failures": failures, "early_exit": False, "icir_valid": True}


def independent_eps_tol(a: np.ndarray, b: np.ndarray, bits: int = 64) -> float:
    """确定性截断重算比对容差: max(1e-12, 64·eps·scale), scale=两侧有限值
    绝对值最大者(下限1.0)。float32 参与时按 float32 eps。"""
    finite = np.isfinite(a) & np.isfinite(b)
    scale = 1.0
    if finite.any():
        scale = max(float(np.max(np.abs(a[finite]))), float(np.max(np.abs(b[finite]))), 1.0)
    eps = np.finfo(np.float32).eps if (a.dtype == np.float32 or b.dtype == np.float32) \
        else np.finfo(np.float64).eps
    return max(1e-12, bits * float(eps) * scale)


def _independent_compare_row(a: np.ndarray, b: np.ndarray, tol: float) -> dict | None:
    """截断重算单行比对: NaN 位置不一致 / inf 与有限混排 / inf 符号翻转 /
    有限差 > tol → 违规 dict; 否则 None。"""
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    if (nan_a ^ nan_b).any():
        return {"n_nan_mismatch": int((nan_a ^ nan_b).sum())}
    inf_a, inf_b = np.isinf(a), np.isinf(b)
    if (inf_a ^ inf_b).any():
        return {"n_inf_vs_finite": int((inf_a ^ inf_b).sum())}
    if (inf_a & inf_b & (a != b)).any():
        return {"n_inf_sign_flip": int((inf_a & inf_b & (a != b)).sum())}
    finite = ~(nan_a | inf_a)
    if finite.sum() == 0:
        return None
    worst = float(np.abs(a[finite] - b[finite]).max())
    return None if worst <= tol else {"diff": worst}


def _independent_default_probe_positions(n: int, k: int = 12) -> list[int]:
    """公开探针日程: 内部均匀 k−3 点(10%..90%) + 强制末尾 3 个位置。"""
    inner = list(np.unique(np.linspace(int(n * 0.1), int(n * 0.9), max(k - 3, 4)).astype(int)))
    tail = [n - 3, n - 2, n - 1]
    return sorted(set(inner) | set(tail))


def independent_lookahead_probe(
    factor_fn,
    panels: dict[str, pd.DataFrame],
    probe_positions: list[int] | None = None,
    tol: float | None = None,
) -> dict:
    """截断重算法前视检测的独立实现(黑盒、模型无关)。

    factor_fn(panels dict) -> 因子 DataFrame; 全样本算 f_full, 再对每个探针日
    把每个面板截断到 <= 该日重算, 逐日比对 f_full[d] vs f_cut[d]。探针日程:
    因子输出行数的 10%..90% 均匀点 + 末尾 3 个位置; 容差 = independent_eps_tol
    (或调用方显式 tol)。返回 {"lookahead", "worst_diff", "tol", "checked_points",
    "requested_points", "violations"} — 字段语义与生产检测器公开合同一致。
    """
    if not panels:
        raise ValueError("Empty panels")
    columns = next(iter(panels.values())).columns
    for frame in panels.values():
        if not frame.index.equals(next(iter(panels.values())).index) or not frame.columns.equals(columns):
            raise ValueError("Panel axes do not align")
    full = factor_fn(panels)
    if not isinstance(full, pd.DataFrame):
        raise TypeError("factor_fn must return pandas.DataFrame")
    if full.index.has_duplicates or full.columns.has_duplicates:
        raise ValueError("Factor output contains duplicate index/columns")
    if not full.columns.equals(columns):
        raise ValueError("Factor output columns must equal input columns (含顺序)")
    panel_index = next(iter(panels.values())).index
    unknown = full.index.difference(panel_index)
    if len(unknown):
        raise ValueError("Factor output contains dates outside the panels")
    expected_subset = panel_index[panel_index.isin(full.index)]
    if not full.index.equals(expected_subset):
        raise ValueError("Factor output index must be an ordered subset of panel dates")

    if probe_positions is None:
        probe_positions = _independent_default_probe_positions(len(full.index))
    positions = [i for i in probe_positions if i < len(full.index)]
    violations: list[dict] = []
    checked = 0
    for position in positions:
        date = full.index[position]
        cut = factor_fn({key: frame.loc[:date] for key, frame in panels.items()})
        if not isinstance(cut, pd.DataFrame):
            violations.append({"date": str(date), "diff": None, "note": "截断重算未返回 DataFrame"})
            continue
        if cut.index.has_duplicates or cut.columns.has_duplicates or not cut.columns.equals(columns):
            violations.append({"date": str(date), "diff": None, "note": "截断输出 index/columns 合同违反"})
            continue
        if date not in cut.index:
            violations.append({"date": str(date), "diff": None, "note": "截断后缺失该日"})
            continue
        a = full.loc[date].to_numpy(dtype=float)
        b = cut.loc[date].to_numpy(dtype=float)
        row_tol = float(tol) if tol is not None else independent_eps_tol(a, b)
        mismatch = _independent_compare_row(a, b, row_tol)
        checked += 1
        if mismatch:
            violations.append({"date": str(date), "tol": row_tol, **mismatch})
    effective_tol = float(tol) if tol is not None else max(
        (float(v.get("tol", 0.0)) for v in violations), default=1e-12)
    numeric_diffs = [float(v["diff"]) for v in violations
                     if isinstance(v.get("diff"), (int, float, np.integer, np.floating))]
    worst_diff = (max(numeric_diffs) if numeric_diffs
                  else (float("inf") if violations else 0.0))
    return {
        "lookahead": len(violations) > 0,
        "worst_diff": worst_diff,
        "tol": effective_tol,
        "checked_points": checked,
        "requested_points": len(positions),
        "violations": violations,
    }
