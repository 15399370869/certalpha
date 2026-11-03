"""per-stock 成本模型 (P0 任务 1) — 现实成交成本按规模相关扣减, 让 IC 反映净收益.

A 股现实: 大票成交成本低(流动性好/冲击小), 小票成本高(买卖价差宽 + 冲击显著)。
P1-1 升级: 单边成本 = 佣金 + 价差(规模相关) ; round-trip = 单边*2 + 卖出印花税
    entry_side = commission + spread_side
    exit_side  = commission + stamp + spread_side
    round_trip = 2*(commission + spread_side) + stamp
    冲击成本(订单金额/日均成交额)^α 未启用(缺订单规模数据, 见 build_size_dependent_cost)。

应用: net_fwd = gross_fwd - round_trip_cost. 在 holdout/prescreen/全检入口都生效。

边界:
  * 停牌(amount NaN)→ cost=NaN → 与 fwd NaN 对齐(不可成交无成本)
  * 大盘小盘分化: 沪深 300 头部 vs 尾部成本差可达 5-10 bps, 实测对 IC 影响 ~0.001
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 成本单位: 显式以 bps(基点, 1 bps = 1e-4)为外部参数, 函数入口即转小数。
# 修正审计 E-08: 旧 DEFAULT_BASE/DEFAULT_SPREAD 用小数(0.001/0.003)却注释写 1.5/3 bps,
# 实际是 10/30 bps, 模块外调用会严重高估成本。现改为 bps 入参, 入口 /1e4。
DEFAULT_BASE_BPS = 1.5       # 单边价差基础: 大票(高流动性)约 1.5 bps
DEFAULT_SPREAD_BPS = 3.0     # 单边价差额外: 小票(低流动性, rank=0 打满)再加 3 bps
DEFAULT_COMMISSION_BPS = 2.5   # 单边佣金(约万2.5)
DEFAULT_STAMP_BPS = 5.0        # 卖出印花税(单边 0.05%)
# 即: 大盘 round-trip ≈ 2*(1.5+2.5)+5 = 13 bps; 小盘 ≈ 2*(4.5+2.5)+5 = 19 bps
COST_MODEL_VERSION = "v2_four_component"


def build_size_dependent_cost(
    amount: pd.DataFrame,
    base_bps: float = DEFAULT_BASE_BPS,
    spread_bps: float = DEFAULT_SPREAD_BPS,
    commission_bps: float = DEFAULT_COMMISSION_BPS,
    stamp_bps: float = DEFAULT_STAMP_BPS,
    model_version: str = COST_MODEL_VERSION,
) -> pd.DataFrame:
    """按 date×code 的 amount, 算每只股每日的 round-trip 成本, 单位小数。

    P1-1 四组件: 价差(规模相关) + 佣金(双边) + 印花税(卖出单边)。
    round_trip = 2*(base_bps + spread_bps*(1-rank) + commission_bps) + stamp_bps,
    再 /1e4 转小数。
    cross_sectional rank: 0=当日最小成交额(小盘, 成本最高), 1=最大(大盘, 成本最低)。
    冲击成本 ∝ (订单/日均成交额)^α 需订单规模数据, 未启用 —— 模型版本标注留痕。
    """
    if not isinstance(amount, pd.DataFrame):
        raise TypeError("amount 须为 date×code DataFrame")
    base = base_bps / 1e4
    spread = spread_bps / 1e4
    commission = commission_bps / 1e4
    stamp = stamp_bps / 1e4
    lo = amount.min(axis=1)
    hi = amount.max(axis=1)
    rng = (hi - lo).replace(0, np.nan)
    norm = amount.sub(lo, axis=0).div(rng, axis=0)   # 0..1
    spread_side = base + spread * (1.0 - norm)
    round_trip = 2.0 * (spread_side + commission) + stamp
    return round_trip


def apply_costs(
    forward_returns: pd.DataFrame,
    cost_matrix: pd.DataFrame,
) -> pd.DataFrame:
    """fwd_net = fwd_gross - cost_matrix. 形状不对齐则截到交集。"""
    idx = forward_returns.index.intersection(cost_matrix.index)
    cols = forward_returns.columns.intersection(cost_matrix.columns)
    return forward_returns.loc[idx, cols] - cost_matrix.loc[idx, cols]


def cost_summary(cost_matrix: pd.DataFrame) -> dict:
    """成本矩阵的诊断摘要(中位数/分位数/总成本/年化bps), 写入 record.stages。"""
    if cost_matrix.empty:
        return {"note": "empty cost matrix"}
    flat = cost_matrix.to_numpy().flatten()
    flat = flat[~np.isnan(flat)]
    if flat.size == 0:
        return {"note": "all NaN cost matrix"}
    median = float(np.median(flat))
    p10 = float(np.quantile(flat, 0.10))
    p90 = float(np.quantile(flat, 0.90))
    return {
        "model_version": COST_MODEL_VERSION,   # P1-2: 成本模型版本留痕
        "median_round_trip_bps": round(median * 1e4, 1),
        "p10_round_trip_bps": round(p10 * 1e4, 1),
        "p90_round_trip_bps": round(p90 * 1e4, 1),
        "note": "round_trip = 2*(价差+佣金)+印花税; 大盘~13 bps/小盘~19 bps; "
                "冲击成本未启用(缺订单规模数据)",
    }


def ic_decay_after_cost(factor: pd.DataFrame,
                        gross_forward: pd.DataFrame,
                        cost_matrix: pd.DataFrame,
                        horizons: tuple[int, ...] = (1, 5, 10, 20),
                        trading_days: int = 244) -> dict:
    """读数升级 #9: 成本吃掉多少 IC + 盈亏平衡持有期。

    horizons 为"同一份 forward 标签在假设持有 h 天摊销成本"下的对比读数:
    对每个 h, net_fwd = gross_forward - round_trip_cost(成本一次摊销到 h 日持仓):
      * gross IC = rank_ic(factor, gross_forward)
      * net IC   = rank_ic(factor, net_fwd)
      * ic_decay = gross IC - net IC (成本对 IC 的直接侵蚀, 各 h 相同)
      * net_ic/gross_ic 比值随 h 上升 = 成本摊薄效应(持有越久成本占比越低)
    breakeven_holding_days: 按日收益近似( gross_ic 摊到 h 日收益 ~ sqrt(h)·σ ),
    用"日成本 rt/h ≤ 日 gross 收益份额"的比例曲线给出净 IC 符号可保持的
    最小持有期; 20 日内未翻转 → 报 None + 上限外说明。仅信息读数, 不参与判定。
    """
    from .prescreen import daily_rank_ic
    out: dict = {"per_horizon": [], "note": "ic_decay = gross_ic - net_ic; "
                 "net_fwd = gross_forward - round_trip_cost(持有 h 天摊销一次)"}
    flat = cost_matrix.to_numpy(dtype=float).flatten()
    flat = flat[~np.isnan(flat)]
    if flat.size == 0:
        return {"per_horizon": [], "breakeven_holding_days": None,
                "note": "成本矩阵全 NaN, 成本侵蚀不可估"}
    rt = float(np.median(flat))                     # 单次 round-trip(小数)
    g = daily_rank_ic(factor, gross_forward).dropna()
    if len(g) < 20:
        return {"per_horizon": [], "breakeven_holding_days": None,
                "note": f"有效日不足({len(g)}<20)"}
    net = apply_costs(gross_forward, cost_matrix)
    n = daily_rank_ic(factor, net).dropna()
    common = g.index.intersection(n.index)
    if len(common) < 20:
        return {"per_horizon": [], "breakeven_holding_days": None,
                "note": "净/毛 IC 交集日不足"}
    g_ic, n_ic = float(g.loc[common].mean()), float(n.loc[common].mean())
    ic_decay = g_ic - n_ic
    # Grinold 基本定律口径: 单持有期 alpha ≈ |IC| × 截面收益离散度 σ_label。
    # 盈亏平衡持有期(期数) = ceil(一次 round-trip / 单期 alpha) —— 累计 alpha
    # 覆盖一次往返成本所需的最少持有期数(以标签自身周期为单位)。
    sigma_label = float(np.nanmedian(np.nanstd(
        gross_forward.to_numpy(dtype=float), axis=1, ddof=1)))
    per_period_alpha = abs(g_ic) * sigma_label
    breakeven_days: int | None = None
    if per_period_alpha > 1e-12:
        breakeven_days = int(np.ceil(rt / per_period_alpha))
    for h in horizons:
        out["per_horizon"].append({
            "horizon": h,
            "daily_cost_share": round(rt / h * trading_days, 4),  # 年化成本占比(相对 100% 本金)
            "net_to_gross_ratio": round(n_ic / g_ic, 4) if abs(g_ic) > 1e-12 else None,
        })
    out["breakeven_holding_days"] = breakeven_days
    out["per_period_alpha_bps"] = round(per_period_alpha * 1e4, 2)
    out["gross_ic"] = round(g_ic, 5)
    out["net_ic"] = round(n_ic, 5)
    out["ic_decay"] = round(ic_decay, 5)
    out["median_round_trip"] = round(rt, 6)
    if breakeven_days is not None and breakeven_days > max(horizons):
        out["note"] += (f"; 盈亏平衡持有期 {breakeven_days} 期超出测试网格上限 "
                        f"{max(horizons)} → 短持有期下成本不可承受")
    return out
