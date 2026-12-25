"""廉价预筛 (Cheap Prescreen) — 30 秒内毙掉 90% 垃圾因子的第一道闸.

口径铁律: 这里只算因子级指标(IC 系)。Sharpe/MDD 等
组合级指标属于 L5 组合净值, 严禁在此出现(防误杀 IC 扎实的因子)。

阈值默认值与 formulaic-alpha-mining 技能第 4 步一致:
    |RankIC| 均值 >= 0.02 且 ICIR >= 0.3 且截面覆盖率 >= 80%
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 阈值合同(可被 FactorSpec 覆盖)
# ---------------------------------------------------------------------------

@dataclass
class PrescreenThresholds:
    min_abs_rankic: float = 0.02
    min_icir: float = 0.3
    min_coverage: float = 0.80
    max_turnover: float = 3.0        # 日均单边换手上限(倍), None=不查
    turnover_n_top: int = 30         # 换手按 Top-N 等权组合计算(默认 30 只)


@dataclass
class PrescreenResult:
    passed: bool = False
    mean_rankic: float = 0.0
    icir: float = 0.0
    coverage: float = 0.0
    rankic_interval: tuple = ()
    daily_ic_series_mean: float = 0.0
    turnover: float = 0.0            # E-07: 日均单边换手(倍), 0=未计算
    turnover_detail: dict = field(default_factory=dict)  # P1-3: 换手统计明细(零换手日口径)
    # R18: AlphaAgent 式信息指标(仅信息, 不参与 pass/fail 判定)
    cs_autocorr: float = 0.0         # 截面滞后1日自相关(高换手噪声因子代理), 0=未计算
    # 区分度(仅信息, 不参与 pass/fail — 与 cs_autocorr 同性质)
    monotonicity: float = 0.0        # 分组单调性: 分层组均值与组序号的 Spearman 相关, ±1 越单调
    strict_monotonic: bool = False   # 严格单调: 5 组组均值严格递增或严格递减(无跳变)
    group_means: list = field(default_factory=list)  # 各组未来收益均值(诊断用)
    top_bottom_spread: float = 0.0   # 第1组-第N组 日收益差(区分度幅度)
    # 实操性(仅信息, 不参与 pass/fail)
    annual_turnover: float = 0.0     # 年化单边换手率 = 日均单边换手 × 年交易日数
    monthly_ic_pos_share: float = 0.0  # 月度IC均值为正的月份占比, 0=未计算
    n_months: int = 0                # 参与月度统计的月份数
    icir_valid: bool = False         # P0-①: icir 是否被真实计算(早退时保持 False, 勿记 DSR 横截面)
    # 读数升级 #4/#5: 单调性置换检验 p 值 + 信号半衰期(仅信息, 不参与判定)
    monotonicity_pvalue: float | None = None    # None=组数不足或含 None 无法检验
    signal_halflife_days: float | None = None   # ρ(k)=ρ0·exp(-k/τ) 拟合; None=当日衰减完
    autocorr_lags: dict = field(default_factory=dict)  # {lag: mean_cs_pearson}
    failures: list[str] = field(default_factory=list)


def prescreen_evidence_state(result: PrescreenResult) -> str:
    """Map diagnostic availability and thresholds to the common three states."""
    if not result.icir_valid:
        return "insufficient"
    return "pass" if result.passed else "fail"


# ---------------------------------------------------------------------------
# 核心计算
# ---------------------------------------------------------------------------

def daily_rank_ic(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    min_stocks: int = 10,
) -> pd.Series:
    """逐日截面 Spearman RankIC(向量化版, R23 性能优化)。

    factor / forward_returns: 同形状 date × stock; NaN 自动成对剔除。

    语义与旧逐日循环版逐位一致:
      * 行内 rank 对 NaN 保持 NaN、非 NaN 值按 'average' 打秩 —— 与
        pd.Series(x[m]).rank() 在掩码子集上的结果相同(秩只依赖有效值相对序)。
      * 有效对数 < min_stocks 的日期跳过(不出现在结果索引中)。
      * 退化日(某侧秩方差为 0)输出 NaN —— 与 np.corrcoef 行为一致。
    实测: 2838×430 面板 1.9s → 0.05s。
    """
    if (factor.index.has_duplicates or forward_returns.index.has_duplicates
            or factor.columns.has_duplicates or forward_returns.columns.has_duplicates):
        raise ValueError("因子与收益面板不得包含重复日期或证券")
    if not factor.index.equals(forward_returns.index):
        raise ValueError("因子与收益面板日期未对齐")
    if not factor.columns.equals(forward_returns.columns):
        raise ValueError("因子与收益面板证券列及顺序未对齐")
    X = factor.to_numpy(dtype=float)
    Y = forward_returns.to_numpy(dtype=float)
    # 关键: 先成对剔除(把对方 NaN 的位置也置 NaN), 再行内 rank ——
    # 与旧逐日循环 "rank 掩码子集" 语义逐位一致(秩只数交集内的股票)。
    m = np.isfinite(X) & np.isfinite(Y)
    rx = pd.DataFrame(np.where(m, X, np.nan)).rank(axis=1).to_numpy(dtype=float)
    ry = pd.DataFrame(np.where(m, Y, np.nan)).rank(axis=1).to_numpy(dtype=float)
    n = m.sum(axis=1)
    x = np.where(m, rx, 0.0)
    y = np.where(m, ry, 0.0)
    sx = x.sum(axis=1); sy = y.sum(axis=1)
    sxx = (x * x).sum(axis=1); syy = (y * y).sum(axis=1); sxy = (x * y).sum(axis=1)
    nn = n.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sy / nn
        vx = sxx - sx * sx / nn
        vy = syy - sy * sy / nn
        ic = cov / np.sqrt(vx * vy)
    ok = (n >= min_stocks) & (vx > 1e-12) & (vy > 1e-12)
    out = np.where(ok, ic, np.nan)
    # 旧口径: 有效对数 >= min_stocks 的日期保留(即使秩退化→NaN); 其余整行剔除
    keep = n >= min_stocks
    return pd.Series(out, index=factor.index, dtype=float)[keep]


def coverage_of(factor: pd.DataFrame) -> float:
    """全样本截面覆盖率均值。"""
    vals = factor.to_numpy(dtype=float)
    return float(np.isfinite(vals).mean()) if vals.size else 0.0


def cross_sectional_autocorr(factor: pd.DataFrame, max_days: int = 250) -> float:
    """截面滞后1日自相关(AlphaAgent cs_pearson_autocorr 口径)。

    逐日计算相邻两交易日因子值的截面 Pearson 相关(成对剔除 NaN, 至少 10 只),
    取均值。低自相关≈高换手噪声因子(换手代理), 高自相关≈信号粘滞。
    仅信息指标, 不参与预筛判定(不影响任何既有闸门数字)。
    """
    vals = factor.to_numpy(dtype=float)
    cors: list[float] = []
    for t in range(1, min(len(vals), max_days + 1)):
        a, b = vals[t - 1], vals[t]
        m = ~(np.isnan(a) | np.isnan(b))
        if m.sum() < 10:
            continue
        sa, sb = a[m], b[m]
        if sa.std() < 1e-12 or sb.std() < 1e-12:
            continue                 # 常数序列无相关意义
        cors.append(float(np.corrcoef(sa, sb)[0, 1]))
    return float(np.mean(cors)) if cors else 0.0


def cross_sectional_autocorr_curve(factor: pd.DataFrame,
                                   lags: tuple[int, ...] = (1, 2, 3, 5, 10),
                                   max_days: int = 250) -> dict:
    """读数升级 #5: 截面自相关衰减曲线 + 信号半衰期。

    对每个 lag k 计算逐日截面 Pearson(t vs t-k)均值(与 cross_sectional_autocorr
    同口径), 得 ρ(k) 序列; 拟合 ρ(k) ≈ ρ0·exp(-k/τ) 得衰减常数 τ,
    signal_halflife = τ·ln(2) (交易日)。半衰期 < 换手持仓周期 → 信号未及
    兑现已翻仓(高换手噪声); 半衰期长 → 信号粘滞(低换手可持有)。
    仅信息读数, 不参与判定。
    """
    vals = factor.to_numpy(dtype=float)
    n = len(vals)
    curve: dict[int, float] = {}
    for k in lags:
        if k >= n:
            continue
        cors: list[float] = []
        for t in range(k, min(n, max_days + k)):
            a, b = vals[t - k], vals[t]
            m = ~(np.isnan(a) | np.isnan(b))
            if m.sum() < 10:
                continue
            sa, sb = a[m], b[m]
            if sa.std() < 1e-12 or sb.std() < 1e-12:
                continue
            cors.append(float(np.corrcoef(sa, sb)[0, 1]))
        curve[k] = round(float(np.mean(cors)), 4) if cors else 0.0
    # 拟合半衰期: 对 ln(ρ(k)) 做最小二乘(只取 ρ>0 的点, ρ≤0 视为已衰减完)
    pts = [(k, r) for k, r in curve.items() if r > 1e-6]
    halflife: float | None = None
    if len(pts) >= 2:
        ks = np.array([p[0] for p in pts], dtype=float)
        rs = np.array([p[1] for p in pts], dtype=float)
        # ln(r) = ln(r0) - k/τ  → 线性最小二乘斜率
        slope, _ = np.polyfit(ks, np.log(rs), 1)
        if slope < -1e-9:
            tau = -1.0 / slope
            halflife = round(float(tau * np.log(2.0)), 2)
    return {"autocorr_lags": curve, "signal_halflife_days": halflife,
            "note": "halflife: ρ(k)=ρ0·exp(-k/τ) 拟合; None=ρ≤0 或点不足(信号当日即衰减完)"}


def monotonicity_permutation_pvalue(group_means: list,
                                    n_perm: int = 1000,
                                    seed: int = 42) -> float | None:
    """读数升级 #4: 分组单调性的置换检验 p 值。

    H0: 组均值与组序号无序关系(可交换性)。对组序号随机置换 n_perm 次,
    每次算 Spearman(组序号, 置换后均值), p = P(|ρ_perm| >= |ρ_obs|)。
    此处仅检验组均值的排序；组间可交换性需另外论证，不能视为整体有效性。
    返回 None 当组数 < 3 或含 None(无法检验)。
    """
    gm = [g for g in group_means if g is not None]
    if len(gm) < 3 or len(gm) != len(group_means):
        return None
    x = np.arange(len(gm), dtype=float)
    y = np.asarray(gm, dtype=float)
    if not np.isfinite(y).all() or type(n_perm) is not int or n_perm <= 0:
        return None
    y = pd.Series(y).rank(method="average").to_numpy()  # Spearman, including ties
    sx = x.std()
    sy = y.std()
    if sx < 1e-12 or sy < 1e-12:
        return 1.0                      # 常数: 完全无单调证据
    rho_obs = float(np.corrcoef(x, y)[0, 1])
    if len(y) <= 7:
        from itertools import permutations
        values = [abs(float(np.corrcoef(x, p)[0, 1])) >= abs(rho_obs) - 1e-12
                  for p in permutations(y)]
        return float(np.mean(values))
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(int(n_perm)):
        yp = rng.permutation(y)
        if yp.std() < 1e-12:
            continue
        rho_p = float(np.corrcoef(x, yp)[0, 1])
        if abs(rho_p) >= abs(rho_obs) - 1e-12:
            exceed += 1
    return (exceed + 1) / float(n_perm + 1)


def monthly_ic_pos_share(ics: pd.Series) -> tuple[float, int]:
    """月度 IC 正号占比(AlphaAgent monthly_ic_robustness 口径)。

    IC 日序列按月聚合取月均, 返回 (月均>0 的月份占比, 月份数)。
    杀"少数幸运月份驱动"的因子的诊断信息 —— 仅信息, 不设闸(负 IC 因子
    合法, 方向由 holdout 终审)。
    """
    if len(ics) == 0:
        return 0.0, 0
    if not isinstance(ics.index, pd.DatetimeIndex):
        return 0.0, 0            # 非日期索引(合成测试面板)不统计, 诚实置 0
    monthly = ics.groupby(ics.index.to_period("M")).mean()
    n = int(len(monthly))
    if n == 0:
        return 0.0, 0
    return float((monthly > 0).sum() / n), n


def turnover_daily_series(
    factor: pd.DataFrame,
    n_top: int = 30,
    universe_mask: pd.DataFrame | None = None,
) -> pd.Series:
    """Top-N 等权组合逐日单边换手序列(P1-3 口径; R23 向量化)。

    turn_t = 0.5 * Σ|w_t - w_{t-1}|, 首日无 w_{t-1} 记 0.0 计入序列;
    分母口径(含零换手日)由消费方处理, 见 `turnover_stats`。
    NaN(停牌/不可成交)视该股当期不可入选(w=0); 有效股不足 n_top 时按实际数等权。

    对账用途: 独立复算证据(build_defense_replay_evidence)以本函数为生产侧
    逐日换手来源, 与独立实现的 daily 序列逐日比对。
    语义与 turnover_stats 内联实现逐位一致(重构抽函数, 数值零变化)。
    """
    if factor.empty:
        return pd.Series([], index=factor.index, dtype=float)
    V = factor.notna().to_numpy()
    if universe_mask is not None:
        um = universe_mask.reindex(index=factor.index, columns=factor.columns,
                                   fill_value=False).to_numpy(dtype=bool)
        V = V & um
    X = np.where(V, factor.to_numpy(dtype=float), np.nan)
    n_days, n_cols = X.shape
    k = min(int(n_top), n_cols)
    order = np.argsort(-X, axis=1, kind="stable")          # NaN 沉底
    rows = np.arange(n_days)[:, None]
    top_vals = X[rows, order]                              # (n_days, n_cols) 按降序取
    take = (np.arange(n_cols)[None, :] < k) & ~np.isnan(top_vals)
    weights = np.zeros((n_days, n_cols), dtype=float)
    np.put_along_axis(weights, order, take.astype(float), axis=1)
    cnt = take.sum(axis=1)
    weights = weights / np.where(cnt > 0, cnt, 1.0)[:, None]
    diffs = np.abs(np.diff(weights, axis=0)).sum(axis=1)   # (n_days-1,)
    daily_turn = np.concatenate([[0.0], 0.5 * diffs])      # 首日=0.0(旧口径)
    return pd.Series(daily_turn, index=factor.index, dtype=float)


def turnover_stats(
    factor: pd.DataFrame,
    n_top: int = 30,
    universe_mask: pd.DataFrame | None = None,
) -> dict:
    """Top-N 等权组合换手统计(P1-3 修复: 零换手日不再被剔除; R23 向量化)。

    每期取 factor 最大的 Top-N 等权入选(w=1/N, 其余 0):
        turn_t = 0.5 * Σ|w_t - w_{t-1}|   (单边换手)
    口径修正(原实现 `daily_turn[daily_turn > 0]` 删除零换手日, 高估均值):
    - 分母 = 完整有效交易日(含零换手日); 首日无 w_{t-1} 剔除并单独计数。
    - 同时报告调仓日(换手>0)平均、中位数、95% 分位, 供不同统计口径选择。
    NaN(停牌/不可成交)视该股当期不可入选(w=0); 有效股不足 n_top 时按实际数等权。

    R23 向量化: 逐行 nlargest 循环 → 整面板 argsort(stable)。语义逐位一致:
      * argsort(-X, kind='stable') 并列值保持列序 = nlargest(keep='first') 选集;
      * NaN 排到末尾 = dropna 后不参与 nlargest;
      * 首日 diffs 全 NaN 经 pandas sum(skipna=True) 得 0.0 → 计入分母,
        向量化版显式置首日为 0.0(与旧口径一致)。
    实测: 2838×430 面板 9.0s → 0.3s。
    """
    if factor.empty:
        return {"mean_daily_turnover": 0.0, "mean_turnover_days": 0.0,
                "median": 0.0, "p95": 0.0, "n_valid_days": 0,
                "n_zero_days": 0, "n_rebalance_days": 0, "first_day_excluded": 0}
    daily_turn = turnover_daily_series(factor, n_top=n_top,
                                       universe_mask=universe_mask).to_numpy(dtype=float)
    if len(daily_turn) == 0:
        return {"mean_daily_turnover": 0.0, "mean_turnover_days": 0.0,
                "median": 0.0, "p95": 0.0, "n_valid_days": 0,
                "n_zero_days": 0, "n_rebalance_days": 0,
                "first_day_excluded": 0}
    n_zero = int((daily_turn <= 0).sum())
    n_rebal = int((daily_turn > 0).sum())
    reb = daily_turn[daily_turn > 0]
    return {
        "mean_daily_turnover": float(daily_turn.mean()),   # 分母=完整有效交易日(含零)
        "mean_turnover_days": float(reb.mean()) if len(reb) else float("nan"),
        "median": float(np.median(daily_turn)),
        "p95": float(np.quantile(daily_turn, 0.95)),
        "n_valid_days": int(len(daily_turn)),
        "n_zero_days": n_zero,
        "n_rebalance_days": n_rebal,
        "first_day_excluded": 0,
    }


def turnover_of(
    factor: pd.DataFrame,
    n_top: int = 30,
    universe_mask: pd.DataFrame | None = None,
) -> float:
    """Top-N 等权组合的日均单边换手(倍) — P1-3 修正口径。

    分母 = 完整有效交易日(含零换手日); 首日无 w_{t-1} 剔除。
    完整统计(调仓日平均/中位数/p95/零换手日数)见 `turnover_stats`。
    """
    return float(turnover_stats(factor, n_top=n_top,
                                universe_mask=universe_mask)["mean_daily_turnover"])


def prescreen(
    factor_fn: Callable[[pd.DataFrame], pd.DataFrame],
    panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    thresholds: PrescreenThresholds | None = None,
    info_metrics: bool = True,
    universe_mask: pd.DataFrame | None = None,
) -> PrescreenResult:
    result, _ = prescreen_with_ic(factor_fn, panel, forward_returns, thresholds,
                                  info_metrics, universe_mask)
    return result


def prescreen_with_ic(
    factor_fn: Callable[[pd.DataFrame], pd.DataFrame],
    panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    thresholds: PrescreenThresholds | None = None,
    info_metrics: bool = True,
    universe_mask: pd.DataFrame | None = None,
    *, exploration_layers: list | None = None,
) -> tuple[PrescreenResult, pd.Series]:
    """跑一遍廉价预筛并给出 pass/fail 与失败原因清单。

    设计目标: 单因子秒级返回(pandas 向量化), 让 Agent 循环里
    90% 的垃圾假设在进入 walk-forward/DSR 全检前就被毙掉。

    R23 性能优化:
      * daily_rank_ic / turnover_stats 已向量化(16s → ~5.5s 全量口径)。
      * info_metrics=False 跳过 layer_backtest/cs_autocorr/monthly 等
        仅信息指标(再省 ~5s), 供批量挖掘场景; pass/fail 判定与默认口径
        完全一致。默认 True 保持官方行为逐位不变。
    """
    th = thresholds or PrescreenThresholds()
    res = PrescreenResult()

    factor = factor_fn(panel)
    if not isinstance(factor, pd.DataFrame):
        raise TypeError("factor_fn 必须返回 pandas.DataFrame")

    factor = factor.replace([np.inf, -np.inf], np.nan)

    # 时间轴切割(2026-09-08): 挖掘段评估截面必须限定"当日真实成分" ——
    # universe_mask 内(按日 PIT)的票参与 RankIC/换手/覆盖度/分层,
    # 池外票信号置 NaN(不可交易即不可评估)。None 时行为逐位不变。
    _mask_frac: float | None = None
    if universe_mask is not None:
        _um = universe_mask.reindex(index=factor.index, columns=factor.columns,
                                    fill_value=False)
        # 覆盖率口径修正: 分母 = mask 内(当日可选)单元格, 不是全面板。
        # PIT 池早期只有一两百只成分(2015 年 66 只), 固定快照分母 1000
        # 会把"池本来就这么小"误杀成"信号覆盖不足"。
        factor = factor.where(_um)
        _mask_frac = float(_um.to_numpy().mean())
    cov = coverage_of(factor)
    if universe_mask is not None and _mask_frac and _mask_frac > 0:
        # 折算回 mask 内口径: 分子=信号且池内, 分母=池内(行情存在者)
        cov = min(1.0, cov / _mask_frac)
    res.coverage = round(cov, 4)

    # R23 短路重排: 便宜的 IC 先算(向量化后 0.05s), 有效截面日不足直接早退
    calendar_ic = daily_rank_ic(factor, forward_returns).reindex(panel.index)
    ics = calendar_ic.dropna()
    if len(ics) < 20:
        res.failures.append(f"有效截面日不足({len(ics)}<20)")
        return res, calendar_ic

    res.rankic_interval = (str(ics.index[0])[:10], str(ics.index[-1])[:10])
    mean_ic = float(ics.mean())
    std_ic = float(ics.std(ddof=1))
    icir = mean_ic / std_ic if std_ic > 1e-12 else 0.0
    res.mean_rankic = round(mean_ic, 5)
    res.icir = round(icir, 4)
    res.icir_valid = True   # P0-①: icir 真实计算过(非早退占位), 供 DSR 横截面口径统一
    res.daily_ic_series_mean = round(mean_ic, 5)

    # E-07/P1-3: 换手约束真实参与判定(Top-N 等权组合单边换手)
    # 口径: 分母=完整有效交易日(含零换手日); 明细见 res.turnover_detail
    if th.max_turnover is not None:
        # 换手必须与 RankIC/覆盖率使用同一按日股票池。此前此处漏传 mask，
        # 导致池外证券仍可能进入 Top-N，形成跨指标口径漂移。
        detail = turnover_stats(factor, n_top=th.turnover_n_top,
                                universe_mask=universe_mask)
        res.turnover_detail = detail
        res.turnover = round(detail["mean_daily_turnover"], 4)
        # 实操性: 年化单边换手率 = 日均单边换手 × 年交易日数(约244)
        # 仅信息展示, 不参与 pass/fail —— 但暴露给 UI 供"越低越好"的实操性判断
        TRADING_DAYS = 244
        res.annual_turnover = round(detail["mean_daily_turnover"] * TRADING_DAYS, 2)
        if res.turnover > th.max_turnover:
            res.failures.append(
                f"日均单边换手={res.turnover:.2f} > {th.max_turnover} "
                f"(Top-{th.turnover_n_top} 等权组合, 分母含零换手日)")

    # 区分度: 分层回测 → 分组单调性/严格单调/Top-Bottom价差 (仅信息, 不参与判定)
    if info_metrics:
        try:
            from certalpha.pipeline import layer_backtest
            if exploration_layers is None:
                lr = layer_backtest(factor, forward_returns, n_groups=5)
            else:
                lr = layer_backtest(factor, forward_returns, n_groups=5,
                                    exploration_layers=exploration_layers)
            res.group_means = list(lr.group_mean_ic)
            res.top_bottom_spread = lr.top_bottom_spread
            res.monotonicity = round(lr.monotonic, 4)
            # 严格单调: 5 组组均值严格递增或严格递减(相邻组不跳变)
            gm = [g for g in lr.group_mean_ic if g is not None]
            if len(gm) == lr.n_groups:
                diffs = [gm[i + 1] - gm[i] for i in range(len(gm) - 1)]
                # 严格单调: 全部同向且无零差(保留小容差)
                if all(d > 1e-9 for d in diffs) or all(d < -1e-9 for d in diffs):
                    res.strict_monotonic = True
                else:
                    res.strict_monotonic = False
            else:
                res.strict_monotonic = False
        except Exception:  # noqa: BLE001 — 分层计算失败不阻塞预筛(仅信息指标)
            if exploration_layers is not None:
                raise
            res.monotonicity = 0.0
            res.strict_monotonic = False
            res.group_means = []

    if info_metrics:
        # R18: AlphaAgent 式信息指标(仅信息, 不影响 passed 判定)
        res.cs_autocorr = round(cross_sectional_autocorr(factor), 4)
        pos_share, n_months = monthly_ic_pos_share(ics)
        res.monthly_ic_pos_share = round(pos_share, 4)
        res.n_months = n_months
        # 读数升级 #4/#5: 置换检验 p 值 + 信号半衰期(失败不阻塞, 仅信息)
        try:
            res.monotonicity_pvalue = monotonicity_permutation_pvalue(res.group_means)
        except Exception:  # noqa: BLE001
            res.monotonicity_pvalue = None
        try:
            _curve = cross_sectional_autocorr_curve(factor)
            res.autocorr_lags = _curve.get("autocorr_lags", {})
            res.signal_halflife_days = _curve.get("signal_halflife_days")
        except Exception:  # noqa: BLE001
            res.autocorr_lags = {}
            res.signal_halflife_days = None

    if abs(mean_ic) < th.min_abs_rankic:
        res.failures.append(f"|RankIC|={abs(mean_ic):.4f} < {th.min_abs_rankic}")
    if icir < th.min_icir:
        res.failures.append(f"ICIR={icir:.3f} < {th.min_icir}")
    if cov < th.min_coverage:
        res.failures.append(f"覆盖率={cov:.2%} < {th.min_coverage:.0%}")

    res.passed = len(res.failures) == 0
    return res, calendar_ic
