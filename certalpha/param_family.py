"""参数族生成 (P0-5 修复 / E-06 精确绑定) — 让自动 LLM/种子候选也能算 CSCV/PBO.

问题: 旧版 run_agent_loop 不传 param_family_fn, 导致归档的 spec.oos.pbo 恒为空,
单因子"无参数族"被当作范畴正确而放过; 但自动挖掘出的候选本应有可扫描的参数
(如 lookback 窗口、拐点阈值), 不扫等于放弃了对"最佳参数是否靠运气"的检验。

做法: 从 FactorSpec.params 中选主数值参数(window / delta_p / 其他首个数值),
在合理网格上扰动, 通过 **AST 精确绑定**(E-06: 不再用全局字符串替换)生成
同一公式的不同参数化配置, 逐配置算日度 RankIC → 组装成 T×N 矩阵
(日度 IC 序列, 非策略收益), 交给 cscv_pbo。

PBO 口径声明 (E-06 / 审计): cscv_pbo 的输入是**日度 RankIC 序列**, 因此
本参数族 PBO 只能解释为「IC 序列选择的过拟合风险」, 不能表述成交易策略
Sharpe 的 PBO。报告中应以此口径呈现。

诚实边界:
  * 依赖 params 的"主数值"在表达式中以字面量出现且**唯一**——用 AST 找到
    恰一个数值常量节点才替换; 0 个(无法扰动)或多个(歧义, 避免误改其他
    常数)都返回 None —— PBO 仍合法地视为"无参数族"。
  * 仅扰动数值参数, 公式形态不变 → 因果性/前视性质与原因子一致(无需重跑前视检测)。
  * 有封存区间时，仅允许编排器传入已隔离标签边界的 train_eval 数据；
    不允许工作台先用全样本构建再裁结果。无封存的历史复现可显式传完整研究输入。
"""
from __future__ import annotations

import ast
import copy
from typing import Optional

import numpy as np
import pandas as pd


# 主参数优先级(越靠前越"像 lookback/窗口")
_PRIMARY_PREF = ("window", "lookback", "period", "n", "k", "delta_p", "span")


def validate_param_family_dates(frame: pd.DataFrame,
                                allowed_dates: pd.DatetimeIndex) -> None:
    """拒绝异常日期轴或越出实际训练输入的参数族结果；不静默裁剪。"""
    if not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("parameter family requires a DatetimeIndex DataFrame")
    if frame.empty or frame.index.hasnans or not frame.index.is_unique:
        raise ValueError("parameter family dates must be nonempty, valid and unique")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("parameter family dates must be increasing")
    if not frame.index.isin(allowed_dates).all():
        raise ValueError("parameter family contains dates outside train_eval")


def _primary_param(params: dict) -> Optional[tuple[str, float]]:
    """选主数值参数 (name, value)。"""
    numeric = {k: v for k, v in params.items()
               if isinstance(v, (int, float)) and not isinstance(v, bool)}
    if not numeric:
        return None
    for pref in _PRIMARY_PREF:
        if pref in numeric:
            return pref, float(numeric[pref])
    # 退而求其次: 取第一个数值参数
    k = next(iter(numeric))
    return k, float(numeric[k])


def _grid(value: float, is_int: bool) -> list[float]:
    """围绕中心值生成 5 点网格(去重, 整数≥2)。"""
    if is_int:
        v = int(round(value))
        raw = [v - 10, v - 5, v, v + 5, v + 10]
        grid = sorted({max(2, int(x)) for x in raw})
    else:
        raw = [value * m for m in (0.5, 0.75, 1.0, 1.25, 1.5)]
        grid = sorted({round(x, 4) for x in raw})
    return grid


def _bind_replace_ast(expr: str, old_value: float, new_value: float) -> str | None:
    """E-06: AST 精确绑定替换 —— 仅当表达式含**恰一个**等于 old_value 的
    数值常量节点时, 将其替换为 new_value 并 unparse 返回新表达式。

    返回 None 的情形:
      * 语法错误
      * 0 个匹配(主参数未以字面量出现 → 无法扰动)
      * >1 个匹配(同值多节点, 全局替换会误改其他常数 → 诚实拒绝)
    """
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    target = float(old_value)
    nodes = []
    for n in ast.walk(tree):
        if (isinstance(n, ast.Constant)
                and isinstance(n.value, (int, float))
                and not isinstance(n.value, bool)
                and float(n.value) == target):
            nodes.append(n)
    if len(nodes) != 1:
        return None                     # 无法唯一绑定 → 诚实拒绝
    nodes[0].value = new_value
    try:
        return ast.unparse(tree)
    except Exception:                    # noqa: BLE001
        return None


def build_param_family_returns(
    spec,
    panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    source_grid: Optional[list] = None,
) -> Optional[pd.DataFrame]:
    """为候选因子生成参数族日度 RankIC 矩阵 (T×N, 行=日期, 列=配置)。

    E-06: 配置生成用 AST 精确绑定(_bind_replace_ast), 不再全局字符串替换。

    返回 None 的情形:
      * 无数值参数可扰动
      * 主参数值不在表达式字面量中(0 个匹配)或同值多节点(歧义, 防误改)
      * 生成的"不同"配置不足 2 个(退化, PBO 无意义)

    依赖: spec.params / spec.expression / spec.factor_id。
    """
    from .prescreen import daily_rank_ic
    from .orchestrator import compile_expression

    prim = _primary_param(spec.params)
    if prim is None:
        return None
    pname, pval = prim

    grid = source_grid if source_grid is not None else _grid(float(pval),
                                                             isinstance(spec.params[pname], int))
    grid = [g for g in grid if g != float(pval)] + [float(pval)]   # 始终含原值
    grid = sorted(set(grid))

    cols = {}
    for g in grid:
        new_expr = _bind_replace_ast(spec.expression, float(pval), g)
        if new_expr is None or new_expr == spec.expression:
            continue  # 无法唯一绑定或替换无效 → 跳过
        try:
            variant = copy.copy(spec)
            variant.expression = new_expr
            fn = compile_expression(variant, panel)
            fac = fn(panel)
        except Exception:   # noqa: BLE001 — 单配置失败不影响整族
            continue
        if not isinstance(fac, pd.DataFrame):
            continue
        # 与 forward_returns 对齐日期轴
        idx = fac.index.intersection(forward_returns.index)
        if len(idx) < 60:
            continue
        ic = daily_rank_ic(fac.loc[idx], forward_returns.loc[idx])
        if ic.notna().sum() >= 20:
            cols[f"{pname}={g}"] = ic

    if len(cols) < 2:
        return None
    return pd.DataFrame(cols)
