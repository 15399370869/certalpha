"""规范网格报告 (Spec Grid Report) — R18/R20 锚点落地的防过拟合纪律模块.

背景与锚点:
  * R18 Cakici: 32/96 规范下多数因子结论翻转 → 单参数族显著 ≠ 可外报。
  * R19 GA 寻优: 组合夏普 0.98→1.03(结构>参数) → 参数微调不是收益来源。
  * R20 西南: 集中度因子须报 IC 正比例 62.7% + IR → 少数幸运日驱动需显式披露。
  * cost.py: 大盘 round-trip≈13bps / 小盘≈19bps(四组件模型)。

三件套输出:
1. direction_consistency — 参数族网格下, 扰动配置的 IC 方向与原因子一致的占比
   (不含原配置; <70% 建议 downgrade — 阈值由审查 Agent 定夺, 本模块只给 label 建议)。
2. sensitivity_heatmap   — 参数值 × 调仓/口径 → mean_rankic / icir / 与原配置的 Δ。
3. breakeven_cost_bps    — 盈亏平衡成本: 把 round-trip 成本按倍数放大扣减净收益,
   IC 衰减至 <=0 前的最大可承受倍数及其对应 median bps(以成本矩阵实测分布为尺度)。

诚实边界:
  * 无参数族(build_param_family_returns 返回 None) → direction_consistency=None,
    label=inconclusive(合法状态, 不假装有参数族 —— 与 fullcheck 的 pbo 范畴一致)。
  * 无成本矩阵 → breakeven=None, 显式标注"缺成本矩阵未评估"(不编造)。
  * 本模块是报告器, 不修改任何既有判定闸门 —— run_all 既有断言不受影响。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .cost import apply_costs
from .param_family import build_param_family_returns
from .prescreen import daily_rank_ic


# ---------------------------------------------------------------------------
# 结果结构
# ---------------------------------------------------------------------------

@dataclass
class SpecGridReport:
    """规范网格报告(JSON 可序列化)。"""

    factor_id: str = ""
    n_configs: int = 0                    # 有效扰动配置数(不含原配置)
    direction_consistency: Optional[float] = None   # 扰动配置同向占比(0-1); None=无参数族
    sensitivity: list = field(default_factory=list)  # [{param_value, mean_rankic, icir, delta_ic, delta_icir}]
    breakeven: Optional[dict] = None      # {median_cost_bps, max_mult_before_break, ...}
    base: dict = field(default_factory=dict)        # 原因子基准 {mean_rankic, icir, n_days}
    param_curve_shape: Optional[dict] = None  # 读数升级 #6: {shape, n_flips, ic_spread, note}
    label: str = "inconclusive"           # ok | downgrade | inconclusive
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "factor_id": self.factor_id,
            "n_configs": self.n_configs,
            "direction_consistency": self.direction_consistency,
            "sensitivity": self.sensitivity,
            "breakeven": self.breakeven,
            "base": self.base,
            "param_curve_shape": self.param_curve_shape,
            "label": self.label,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# 1. 方向一致性 — 扰动配置与原因子是否同向
# ---------------------------------------------------------------------------

def _direction_consistency(
    base_ic: pd.Series,
    family_returns: pd.DataFrame,
) -> tuple[Optional[float], int]:
    """扰动配置 IC 方向与原因子一致占比(不含原配置)。

    每列配置算其日度 IC 序列, 与该列与原因子 IC 的共同日期上计算均值,
    符号与 base_ic 均值一致 → 同向。返回 (占比, 有效配置数)。
    """
    if family_returns is None or family_returns.shape[1] < 2:
        return None, 0
    base_mean = float(base_ic.mean())
    if not np.isfinite(base_mean) or base_mean == 0:
        return None, 0
    same = 0
    total = 0
    for col in family_returns.columns:
        ser = family_returns[col].dropna()
        if len(ser) < 20:
            continue
        total += 1
        if float(ser.mean()) * base_mean > 0:
            same += 1
    if total == 0:
        return None, 0
    return round(same / total, 4), total


# ---------------------------------------------------------------------------
# 2. 敏感性热力图
# ---------------------------------------------------------------------------

def _sensitivity(
    base_ic: pd.Series,
    family_returns: pd.DataFrame,
) -> list[dict]:
    """逐配置: param_value / mean_rankic / icir / 与原配置的 ΔIC、ΔICIR。"""
    rows = []
    base_mean = float(base_ic.mean())
    base_std = float(base_ic.std(ddof=1))
    base_icir = base_mean / base_std if base_std > 1e-12 else 0.0
    for col in family_returns.columns:
        ser = family_returns[col].dropna()
        if len(ser) < 20:
            continue
        m = float(ser.mean())
        s = float(ser.std(ddof=1))
        icir = m / s if s > 1e-12 else 0.0
        # 列名形如 "window=20", 取 '=' 后的数值
        pv = col.split("=")[1] if "=" in col else col
        rows.append({
            "config": col,
            "param_value": pv,
            "mean_rankic": round(m, 5),
            "icir": round(icir, 4),
            "delta_ic": round(m - base_mean, 5),
            "delta_icir": round(icir - base_icir, 4),
        })
    rows.sort(key=lambda r: str(r["param_value"]))
    return rows


def _param_curve_shape(sensitivity_rows: list[dict]) -> dict:
    """读数升级 #6: 参数敏感性曲线形态 —— IC 是否随参数单调衰减。

    把 sensitivity 行按 param_value 数值排序后看 mean_rankic 曲线形态:
      monotonic_decay : |IC| 随参数单调衰减 → 因子对窗口不敏感的极端形态,
                        信号可能来自低频结构而非特定窗口(较可信)
      peak            : 中间高两端低 → 存在最优窗口(需警惕过拟合到格点)
      noisy           : 无序抖动 → IC 差异在噪声量级, 窗口参数无实际意义
    判据: 相邻点差分符号翻转次数(0=单调, 1=峰, ≥2=噪声)。
    仅信息读数, 不参与判定。
    """
    if len(sensitivity_rows) < 3:
        return {"shape": None, "note": "参数族配置<3, 曲线形态不可判"}
    pts = []
    for r in sensitivity_rows:
        try:
            pts.append((float(r["param_value"]), abs(float(r["mean_rankic"]))))
        except (TypeError, ValueError, KeyError):
            return {"shape": None, "note": "param_value 非数值, 曲线形态不可判"}
    pts.sort(key=lambda p: p[0])
    ys = [p[1] for p in pts]
    diffs = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
    signs = [1 if d > 1e-12 else (-1 if d < -1e-12 else 0) for d in diffs]
    flips = sum(1 for i in range(len(signs) - 1)
                if signs[i] != 0 and signs[i + 1] != 0 and signs[i] != signs[i + 1])
    spread = max(ys) - min(ys)
    mean_y = float(np.mean(ys))
    if spread <= 1e-9 or (mean_y > 0 and spread / max(mean_y, 1e-12) < 0.05):
        shape, note = "flat", "IC 随参数变化 <5% → 窗口参数无实际意义"
    elif flips == 0:
        shape, note = "monotonic_decay", "|IC| 随参数单调 → 信号来自结构而非特定窗口"
    elif flips == 1:
        shape, note = "peak", "存在单峰最优窗口 → 警惕过拟合到格点"
    else:
        shape, note = "noisy", "差分多次翻转 → 参数间差异在噪声量级"
    return {"shape": shape, "n_flips": flips,
            "ic_spread": round(spread, 5),
            "note": note}


# ---------------------------------------------------------------------------
# 3. 盈亏平衡成本 — IC 随成本倍数放大衰减
# ---------------------------------------------------------------------------

_BREAK_MULT_GRID = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0)


def breakeven_cost_analysis(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    cost_matrix: Optional[pd.DataFrame],
    mult_grid: tuple = _BREAK_MULT_GRID,
) -> Optional[dict]:
    """按成本倍数放大 round-trip 扣净收益, 找 IC 衰减至 <=0 的盈亏平衡点。

    口径: gross IC 序列 vs 各倍数下 net IC 序列(同一日期集), 符号翻转即 break。
    返回 None 当: 缺成本矩阵 / 日期不足 / gross IC 恒零(无意义)。
    附带 median cost bps 作为可承受成本的绝对尺度。
    """
    if cost_matrix is None or cost_matrix.empty:
        return None
    gross = daily_rank_ic(factor, forward_returns)
    if len(gross) < 20 or abs(float(gross.mean())) < 1e-12:
        return None
    gross_mean = float(gross.mean())
    flat = cost_matrix.to_numpy(dtype=float).flatten()
    flat = flat[~np.isnan(flat)]
    if flat.size == 0:
        return None
    median_bps = round(float(np.median(flat)) * 1e4, 1)

    rows = []
    broke_at = None
    for mult in mult_grid:
        net_fwd = apply_costs(forward_returns, cost_matrix * mult)
        net_ic = daily_rank_ic(factor, net_fwd)
        idx = gross.index.intersection(net_ic.index)
        if len(idx) < 20:
            rows.append({"mult": mult, "cost_bps": round(mult * median_bps, 1),
                         "net_ic": None})
            continue
        net_mean = float(net_ic.loc[idx].mean())
        rows.append({"mult": mult, "cost_bps": round(mult * median_bps, 1),
                     "net_ic": round(net_mean, 5)})
        if broke_at is None and net_mean * gross_mean <= 0:
            broke_at = mult
    if broke_at is None:
        # 20 倍 median 成本仍不翻转 → 声明上限外, 不编造更大倍数
        max_mult = max(mult_grid)
        return {
            "median_cost_bps": median_bps,
            "max_mult_tested": max_mult,
            "break_even_bps": None,
            "note": f"成本放大至 {max_mult}×median 仍不翻转 → 盈亏平衡成本 > "
                    f"{round(max_mult * median_bps, 1)}bps(上限外)",
            "curve": rows,
        }
    prev = [r for r in rows if r.get("net_ic") is not None]
    # 取翻转点前一个未翻转的倍数作为"可承受上限"(保守)
    before = [r["mult"] for r in prev if r["net_ic"] * gross_mean > 0]
    max_survive = max(before) if before else 0.0
    return {
        "median_cost_bps": median_bps,
        "break_even_bps": round(broke_at * median_bps, 1),
        "max_survive_mult": max_survive,
        "max_survive_bps": round(max_survive * median_bps, 1),
        "note": f"盈亏平衡: median round-trip ≈ {median_bps}bps; "
                f"成本放大至 {broke_at}×(≈{round(broke_at * median_bps, 1)}bps) "
                f"时 IC 符号翻转",
        "curve": rows,
    }


# ---------------------------------------------------------------------------
# 组装
# ---------------------------------------------------------------------------

def spec_grid_report(
    spec,
    panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    cost_matrix: Optional[pd.DataFrame] = None,
    min_direction_share: float = 0.7,
    source_grid: Optional[list] = None,
    gross_forward_returns: Optional[pd.DataFrame] = None,
    family_returns: Optional[pd.DataFrame] = None,
) -> SpecGridReport:
    """为候选因子生成规范网格报告三件套。

    spec: FactorSpec(params 含主数值参数才能出参数族)。
    panel/forward_returns: 评估用面板(train 段或全样本 —— 由调用方保证不偷看 holdout)。
        forward_returns 建议传**已扣成本**的净收益(与预筛/全检同口径);
        direction_consistency / sensitivity 基于此口径。
    cost_matrix: 可选; 传入则评估盈亏平衡成本。
    gross_forward_returns: 可选; **未扣成本**的毛收益, 供 breakeven 分析使用。
        当 forward_returns 已是净收益且 cost_matrix 非空时, 必须传毛收益,
        否则成本会被双重扣减(净收益再减 cost_matrix)。
        缺省 None → breakeven 直接基于 forward_returns(调用方负责口径正确)。
    source_grid: 可选; 覆盖默认参数网格(测试/复现用)。
    family_returns: 可选; 调用方已构建的参数族 IC 矩阵(T×N), 传入则跳过内部重建
        (orchestrator 已在全检路径构建过, 避免重复计算)。

    不抛异常: 无参数族/缺成本矩阵都返回带 notes 的合法报告(诚实三态)。
    """
    from .orchestrator import compile_expression

    out = SpecGridReport(factor_id=getattr(spec, "factor_id", ""))

    # 原因子基准 IC
    fn = compile_expression(spec, panel)
    from .factor_window import selection_sign
    sign = selection_sign(spec.params)
    base_factor = fn(panel) * sign
    idx = base_factor.index.intersection(forward_returns.index)
    if len(idx) < 20:
        out.notes.append(f"有效截面日不足({len(idx)}<20)")
        return out
    base_ic = daily_rank_ic(base_factor.loc[idx], forward_returns.loc[idx])
    bmean = float(base_ic.mean())
    bstd = float(base_ic.std(ddof=1))
    out.base = {
        "mean_rankic": round(bmean, 5),
        "icir": round(bmean / bstd, 4) if bstd > 1e-12 else 0.0,
        "n_days": int(len(base_ic)),
    }

    # 参数族: 优先复用调用方已构建的(避免 orchestrator 全检路径重复计算)
    if family_returns is not None and family_returns.shape[1] >= 2:
        family = family_returns
    else:
        family = build_param_family_returns(spec, panel, forward_returns,
                                            source_grid=source_grid)
    if family is None or family.shape[1] < 2:
        out.notes.append(
            "无参数族可扫描(无数值参数/主参数未以唯一字面量出现在表达式/退化网格) "
            "→ direction_consistency=None(合法状态, 不假装有参数族)")
        out.label = "inconclusive"
    else:
        family = family * sign  # build_param_family_returns stores raw formula IC
        share, n_cfg = _direction_consistency(base_ic, family)
        out.n_configs = n_cfg
        out.direction_consistency = share
        out.sensitivity = _sensitivity(base_ic, family)
        out.param_curve_shape = _param_curve_shape(out.sensitivity)  # 读数升级 #6
        if share is not None:
            out.label = "ok" if share >= min_direction_share else "downgrade"
        if out.label == "ok" and share < 0.8:
            out.notes.append(
                f"方向一致率 {share:.1%} ∈ [{min_direction_share:.0%}, 80%): "
                "通过但仍偏弱, 建议审查 Agent 结合 IC 正比例/IR 综合定夺")
        out.notes.append(
            f"方向一致率阈值参考: <{min_direction_share:.0%} 建议 downgrade "
            "(R18: 32/96 规范下多数结论翻转; R20: 需报 IC 正比例+IR)")

    # 盈亏平衡成本 —— 优先用毛收益(避免净收益上双重扣成本)
    _be_fwd = gross_forward_returns if gross_forward_returns is not None \
        else forward_returns
    out.breakeven = breakeven_cost_analysis(base_factor.loc[idx], _be_fwd.loc[idx],
                                            cost_matrix.loc[idx] if cost_matrix is not None else None)
    if out.breakeven is None:
        out.notes.append("缺成本矩阵(或成本全 NaN) → breakeven=None, 未评估盈亏平衡成本")

    return out
