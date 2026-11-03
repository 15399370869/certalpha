"""截断重算法前视检测器 (Truncation-Rerun Lookahead Detector).

原理
----
对因子计算函数 ``factor_fn(panel) -> DataFrame(index=dates, columns=stocks)``:

1. 全样本跑一遍, 记 f_full[t]。
2. 把面板截断到 t 日(只保留 <= t 的行), 重新计算, 取 f_cut[t]。
3. 逐 t 比对: 若 |f_full[t] - f_cut[t]| > tol, 说明 t 日因子值依赖了 >t 的
   数据 —— 前视成立。

这是对指定探针日的黑盒重算检查：仅能发现这些日期上表现为截断结果变化的
未来依赖。抽样可能漏检；日频截断不能证明收盘信号可在同日收盘成交，
也不能单独证明数据修订或完整训练链无前视。

用法
----
>>> report = detect_lookahead(factor_fn, panel, probe_dates)
>>> if report["lookahead"]:
...     ...  # 一票否决: spec.verdict = "rejected"

工程注意
--------
* probe_dates 默认均匀抽样 + 强制包含末端日期(末端最容易藏 shift(-1))。
* 确定性重算使用机器精度容差，不允许“1% 业务量级”的变化。
* 这是旧接口的安全兼容实现；retired_source候选认证仍必须使用
  :func:`certalpha.lookahead_v2.certify_isolated` 的子进程链。
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pandas as pd


def _default_probe_dates(n: int, k: int = 12) -> list[int]:
    """均匀抽 k 个内部探针 + 强制末尾 3 个位置。"""
    inner = list(np.unique(np.linspace(int(n * 0.1), int(n * 0.9), max(k - 3, 4)).astype(int)))
    tail = [n - 3, n - 2, n - 1]
    return sorted(set(inner) | set(tail))


def auto_tol(f_full: pd.DataFrame, rel: float = 0.01, floor: float = 1e-9) -> float:
    """自适应容差: 全样本值绝对值的 1% 分位尺度, 带 1e-9 下限。
    ⚠ 已被 v2 取代 (审计 P0-2 2.1: 确定性截断比对不应允许 1% 业务量级变化)。
    保留仅为主仓旧调用兼容; retired_source链必须用 eps_tol。"""
    scale = float(np.nanpercentile(np.abs(f_full.to_numpy(dtype=float)), 75))
    return max(rel * scale, floor)


def eps_tol(a: np.ndarray, b: np.ndarray, bits: int = 64) -> float:
    """审计 P0-2 修复: 确定性截断重算的容差 = max(1e-12, 64·eps·scale)。
    scale = max(nanmax|a|, nanmax|b|, 1.0)。两侧混合 float32/64 时按 float32 eps。"""
    fin = np.isfinite(a) & np.isfinite(b)
    scale = 1.0
    if fin.any():
        scale = max(float(np.max(np.abs(a[fin]))), float(np.max(np.abs(b[fin]))), 1.0)
    eps = np.finfo(np.float32).eps if (a.dtype == np.float32 or b.dtype == np.float32) \
        else np.finfo(np.float64).eps
    return max(1e-12, bits * float(eps) * scale)


def _compare_row(a: np.ndarray, b: np.ndarray, tol: float) -> dict | None:
    """审计 P0-2 修复 2.4: 非有限值分类矩阵。返回违规 dict 或 None。
    - 一侧 NaN 另一侧非 NaN → 违规 (截断改变了可算性)
    - 一侧 ±inf 另一侧有限 → 违规 (inf 参与差分不可信, inf−inf=NaN 会静默漏检)
    - 两侧 inf 符号不同 → 违规
    - 两侧均有限: |a−b| > tol → 违规
    """
    na, nb = np.isnan(a), np.isnan(b)
    if (na ^ nb).any():
        return {"n_nan_mismatch": int((na ^ nb).sum())}
    ia, ib = np.isinf(a), np.isinf(b)
    if (ia ^ ib).any():
        return {"n_inf_vs_finite": int((ia ^ ib).sum())}
    if (ia & ib & (a != b)).any():
        return {"n_inf_sign_flip": int((ia & ib & (a != b)).sum())}
    fin = ~(na | ia)
    if fin.sum() == 0:
        return None
    d = np.abs(a[fin] - b[fin])
    worst = float(d.max())
    return None if worst <= tol else {"diff": worst}


def detect_lookahead(
    factor_fn: Callable[[pd.DataFrame], pd.DataFrame],
    panel: pd.DataFrame,
    probe_dates: Optional[list[int]] = None,
    tol: Optional[float] = None,
    f_full_precomputed: Optional[pd.DataFrame] = None,
) -> dict:
    """对 factor_fn 做截断重算前视检测。

    Parameters
    ----------
    factor_fn : panel -> factor DataFrame(date × stock)
    panel     : 输入面板(行=日期升序), 只要求可被 ``panel.loc[:d]`` 截断
    probe_dates: 探针位置的整数下标(None=自动)
    tol       : 绝对容差(None=按比较行动态计算 eps_tol)
    f_full_precomputed : 调用方已算好的全样本因子(F9: 避免重复计算 factor_fn(panel))

    Returns
    -------
    dict(lookahead, worst_diff, tol, checked_points, violations)
    """
    if panel.index.has_duplicates or not panel.index.is_monotonic_increasing:
        raise ValueError("前视检测要求日期唯一且升序")
    # 即使调用方传入了缓存结果，也必须由 factor_fn 重算并绑定。
    # 否则调用方可传入一份“干净”假结果绕过检测。
    f_recomputed = factor_fn(panel)
    f_full = f_recomputed
    if not isinstance(f_full, pd.DataFrame):
        raise TypeError("factor_fn 必须返回 pandas.DataFrame")

    expected_columns = (panel.columns.get_level_values(
        "code" if "code" in panel.columns.names else panel.columns.nlevels - 1
    ).drop_duplicates() if isinstance(panel.columns, pd.MultiIndex) else panel.columns)
    if f_full.index.has_duplicates or f_full.columns.has_duplicates:
        raise ValueError("因子输出含重复 index/columns")
    if not f_full.columns.equals(expected_columns):
        raise ValueError("因子输出 columns 必须与输入面板完全一致(含顺序)")
    unknown_rows = f_full.index.difference(panel.index)
    if len(unknown_rows):
        raise ValueError("因子输出包含面板之外的日期")
    # 旧链上尚有用 iloc 删掉滚动热身行的因子，暂保留这一兼容性；
    # 但输出必须是面板索引的严格保序子序列。
    expected_subset = panel.index[panel.index.isin(f_full.index)]
    if not f_full.index.equals(expected_subset):
        raise ValueError("因子输出 index 不是输入日期的保序子序列")

    if f_full_precomputed is not None:
        if not isinstance(f_full_precomputed, pd.DataFrame):
            raise TypeError("f_full_precomputed 必须是 pandas.DataFrame")
        if (not f_full_precomputed.index.equals(f_full.index)
                or not f_full_precomputed.columns.equals(f_full.columns)):
            raise ValueError("预计算因子的 index/columns 与重算结果不一致")
        aa = f_full_precomputed.to_numpy(dtype=float)
        bb = f_full.to_numpy(dtype=float)
        mismatch = _compare_row(aa.ravel(), bb.ravel(), eps_tol(aa, bb))
        if mismatch:
            raise ValueError(f"预计算因子与重算结果不一致: {mismatch}")

    n = len(panel)
    dates = panel.index
    pos = {d: i for i, d in enumerate(dates)}

    # 对齐: 因子输出可能比输入少头部行(如滚动窗口 NaN 烧掉前段),
    # 统一按"因子输出的 index"回查面板位置。
    f_idx_pos = [pos[d] for d in f_full.index if d in pos]
    if not f_idx_pos:
        raise ValueError("因子输出与面板日期无法对齐")

    if probe_dates is None:
        probe_dates = [i for i in _default_probe_dates(len(f_idx_pos))
                       if 0 <= i < len(f_idx_pos)]
    if any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
           or i < 0 or i >= len(f_idx_pos) for i in probe_dates):
        raise ValueError("探针下标必须在因子输出范围内，且不能为负")
    probes = [f_idx_pos[i] for i in probe_dates]
    if not probes or not any(i < n - 1 for i in probes):
        raise ValueError("前视检测需要至少一个非末日探针，空探针不能证明无前视")

    violations: list[dict] = []
    checked = 0
    informative = 0
    for d in probes:
        date_d = dates[d]
        if date_d not in f_full.index:
            violations.append({"date": str(date_d), "diff": None,
                               "note": "全样本输出缺失探针日"})
            continue
        f_cut = factor_fn(panel.loc[:date_d])
        if not isinstance(f_cut, pd.DataFrame):
            violations.append({"date": str(date_d), "diff": None,
                               "note": "截断重算未返回 DataFrame"})
            continue
        if (f_cut.index.has_duplicates or f_cut.columns.has_duplicates
                or not f_cut.columns.equals(expected_columns)):
            violations.append({"date": str(date_d), "diff": None,
                               "note": "截断输出 index/columns 合同违反"})
            continue
        if date_d not in f_cut.index:
            violations.append({"date": str(date_d), "diff": None, "note": "截断后缺失该日"})
            continue
        a = f_full.loc[date_d].to_numpy(dtype=float)
        b = f_cut.loc[date_d].to_numpy(dtype=float)
        row_tol = float(tol) if tol is not None else eps_tol(a, b)
        v = _compare_row(a, b, row_tol)
        checked += 1
        if d < n - 1 and (np.isfinite(a) & np.isfinite(b)).any():
            informative += 1
        if v:
            violations.append({"date": str(date_d), "tol": row_tol, **v})

    if informative == 0 and not violations:
        raise ValueError("前视检测无可比较的有限值，证据不足")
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
        "informative_points": informative,
        "requested_points": len(probes),
        "violations": violations,
    }
