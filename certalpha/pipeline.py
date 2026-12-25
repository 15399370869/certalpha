"""四步流水线: 批量生成 → 评估筛选(IC/RankIC/ICIR/分层回测→三档分类) → 多因子合成 → 迭代进化(低冗余门槛).

吸收 QuantaAlpha [2602.07085] 轨迹级进化思想 + RD-Agent 双智能体 + AlphaEval 评估框架:
- Step1 批量生成: 复用 hybrid_miner.GeneSpliceSearch(模板GA) + llm_evolve.LLMEvolutionSearch(LLM语义进化)
  + FunctionFactory(LLM函数生成), 本模块提供统一批生成入口 batch_generate()
- Step2 评估筛选: prescreen(IC/RankIC/ICIR/coverage/turnover) + layer_backtest(分层回测收益)
  + classify(综合得分 → 无效/合格/精英 三档)
- Step3 多因子合成: 线性加权(IC加权) / 机器学习(可选 LightGBM/sklearn, 缺失时 numpy 岭回归兜底)
  / 遗传规划交叉(GeneSpliceSearch) / 深度学习(可选 torch, 缺失时跳过)
- Step4 迭代进化: 低冗余门槛(两两相关矩阵贪心选择, 保留预测强+低相关) + 反馈回注生成端

设计约束(与 orchestrator 一致):
- 表达式受 AST 白名单保护(compile_expression), 任何候选必须可编译
- 分层回测用 forward_returns(next_open 口径), 与全检一致
- 不降闸门: 分类是报告层, 入池仍须走完整五阶段验证
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .prescreen import prescreen, PrescreenThresholds, daily_rank_ic
from .spec import FactorSpec, LabelSpec, Source

# ────────────────────────────────────────────────────────────────
# Step2 分层回测
# ────────────────────────────────────────────────────────────────

@dataclass
class LayerResult:
    n_groups: int = 5
    group_mean_ic: list = field(default_factory=list)       # 各组未来收益均值
    group_std: list = field(default_factory=list)
    top_bottom_spread: float = 0.0                          # 第1组 - 第N组 日收益差
    spread_t: float = 0.0                                   # spread 的 t 统计量
    monotonic: float = 0.0                                  # 单调性得分 (组均值秩相关)
    n_days: int = 0
    spread_series: list = field(default_factory=list)       # 逐日 top-bottom 价差


def layer_backtest(factor: pd.DataFrame, forward_returns: pd.DataFrame,
                   n_groups: int = 5, min_stocks: int = 10, *,
                   exploration_layers: list | None = None) -> LayerResult:
    """分层回测: 每日按因子值截面分 n_groups 组, 计算各组未来收益均值。

    与 orchestrator 的 tail_portfolio 互补: 这里是全截面分层, 那边是 Top-N 尾部。
    返回各组收益 + top-bottom 价差(带 t 统计量) + 单调性。
    """
    res = LayerResult(n_groups=n_groups)
    assert factor.index.equals(forward_returns.index), "因子与收益面板日期未对齐"

    group_rets: dict[int, list] = {g: [] for g in range(n_groups)}
    spread_series: list[float] = []

    for d in factor.index:
        f = factor.loc[d].to_numpy(dtype=float)
        r = forward_returns.loc[d].to_numpy(dtype=float)
        # Exploratory group cutoffs cannot depend on the future availability
        # of returns. Preserve the historical diagnostic for unrelated runs.
        valid = np.isfinite(f) if exploration_layers is not None else ~(np.isnan(f) | np.isnan(r))
        if valid.sum() < min_stocks:
            continue
        fv, rv = f[valid], r[valid]
        # 按因子值分位分组
        q = pd.qcut(pd.Series(fv), n_groups, labels=False, duplicates="drop")
        if q is None or q.isna().all():
            continue
        gidx = q.to_numpy()
        n_used = int(gidx.max()) + 1
        if exploration_layers is not None:
            groups = [rv[gidx == g] for g in range(n_groups)]
            observed = [x[np.isfinite(x)] for x in groups]
            means = [float(x.mean()) if len(x) else None for x in observed]
            exploration_layers.append(dict(date=str(d)[:10], members=list(map(len, groups)),
                                            observed=list(map(len, observed)), returns=means))
            if n_used == n_groups and all(v is not None for v in means):
                for g, mean in enumerate(means):
                    group_rets[g].append(mean)
                spread_series.append(means[0] - means[-1])
            continue
        for g in range(n_used):
            sel = rv[gidx == g]
            if len(sel):
                group_rets[g].append(float(sel.mean()))
        if n_used >= 2:
            spread_series.append(float(rv[gidx == 0].mean() - rv[gidx == n_used - 1].mean()))
    res.spread_series = spread_series
    if exploration_layers is not None and not spread_series:
        return res

    for g in range(n_groups):
        arr = np.asarray(group_rets.get(g, []), dtype=float)
        res.group_mean_ic.append(round(float(arr.mean()), 6) if len(arr) else 0.0)
        res.group_std.append(round(float(arr.std(ddof=1)), 6) if len(arr) > 1 else 0.0)

    sp = np.asarray(spread_series, dtype=float)
    if len(sp) > 2:
        res.top_bottom_spread = round(float(sp.mean()), 6)
        se = float(sp.std(ddof=1) / math.sqrt(len(sp)))
        res.spread_t = round(float(sp.mean() / se) if se > 1e-12 else 0.0, 3)
        res.n_days = len(sp)
    # 单调性: 组均值与组序号的 Spearman 相关
    means = np.asarray(res.group_mean_ic, dtype=float)
    if len(means) >= 3 and means.std() > 1e-12:
        res.monotonic = round(float(pd.Series(means).corr(
            pd.Series(range(len(means))), method="spearman")), 4)
    return res


# ────────────────────────────────────────────────────────────────
# Step2 三档分类 (综合得分 → 无效/合格/精英)
# ────────────────────────────────────────────────────────────────

@dataclass
class FactorGrade:
    factor_id: str = ""
    expression: str = ""
    mean_rankic: float = 0.0
    icir: float = 0.0
    coverage: float = 0.0
    layer_spread: float = 0.0
    spread_t: float = 0.0
    monotonic: float = 0.0
    monthly_pos_share: float = 0.0
    composite: float = 0.0        # 0-100 综合得分
    grade: str = "无效"           # 无效/合格/精英
    reasons: list = field(default_factory=list)


def _z_scale(x: float, ref_mean: float, ref_std: float) -> float:
    if ref_std < 1e-12:
        return 0.0
    return float((x - ref_mean) / ref_std)


def classify_factors(evaluations: list[dict], n_groups: int = 5) -> list[FactorGrade]:
    """综合得分三档分类。

    两阶段: (1) 计算 raw composite score; (2) min-max 归一化到 0-100, 按阈值分档。
    小批量(<5)时回退到绝对阈值模式。
    档位:
      - 精英: composite ≥ 60 且 ICIR ≥ 0.15 且 |spread_t| ≥ 1.5 (永久保存候选)
      - 合格: composite ≥ 40 且 ICIR ≥ 0.08 (进入下一轮进化)
      - 无效: 其余
    """
    if not evaluations:
        return []
    ics = [e.get("mean_rankic", 0.0) or 0.0 for e in evaluations]
    icirs = [e.get("icir", 0.0) or 0.0 for e in evaluations]
    spreads = [e.get("spread", 0.0) or 0.0 for e in evaluations]
    mu_ic, sd_ic = float(np.mean(ics)), float(np.std(ics))
    mu_i, sd_i = float(np.mean(icirs)), float(np.std(icirs))
    mu_s, sd_s = float(np.mean(spreads)), float(np.std(spreads))

    small_batch = len(evaluations) < 5
    raw_scores: list[float] = []
    grades_data: list[dict] = []

    # --- Phase 1: 计算 raw score ---
    for e in evaluations:
        icir = e.get("icir", 0.0) or 0.0
        ic = abs(e.get("mean_rankic", 0.0) or 0.0)
        spread_t = e.get("spread_t", 0.0) or 0.0
        abs_spread = abs(e.get("spread", 0.0) or 0.0)
        mps = e.get("monthly_pos_share", 0.5) or 0.5

        if small_batch:
            # 绝对阈值模式: IC*5000+ICIR*100+spread*20000 → clip(0,100)
            raw = ic * 5000 + icir * 100 + abs_spread * 20000 + (mps - 0.5) * 100
            raw_scores.append(float(np.clip(raw, 0, 100)))
        else:
            z_ic = _z_scale(e.get("mean_rankic", 0.0), mu_ic, sd_ic)
            z_i = _z_scale(icir, mu_i, sd_i)
            z_s = _z_scale(e.get("spread", 0.0), mu_s, sd_s)
            raw = 40 * z_ic + 30 * z_i + 20 * z_s + 10 * (mps - 0.5) * 2
            raw_scores.append(raw)
        grades_data.append({
            "factor_id": e.get("factor_id", ""),
            "expression": e.get("expression", ""),
            "mean_rankic": round(e.get("mean_rankic", 0.0), 5),
            "icir": round(icir, 4),
            "coverage": round(e.get("coverage", 0.0), 4),
            "layer_spread": round(e.get("spread", 0.0), 6),
            "spread_t": round(spread_t, 3),
            "monotonic": round(e.get("monotonic", 0.0), 4),
            "monthly_pos_share": round(mps, 4),
        })

    # --- Phase 2: 归一化 + 分档 ---
    if small_batch:
        # 小批量: raw score 已 clip(0,100), 直接作为 composite
        composites = [float(raw_scores[i]) for i in range(len(raw_scores))]
    else:
        # 大批量: min-max 归一化到 0-100
        arr = np.asarray(raw_scores, dtype=float)
        lo, hi = float(arr.min()), float(arr.max())
        if hi - lo > 1e-12:
            composites = [float((v - lo) / (hi - lo) * 100) for v in raw_scores]
        else:
            composites = [50.0] * len(raw_scores)

    grades = []
    for i, gd in enumerate(grades_data):
        composite = composites[i]
        icir = gd["icir"]
        spread_t = gd["spread_t"]
        if small_batch:
            if icir >= 0.15 and abs(spread_t) >= 1.5 and abs(gd["mean_rankic"]) >= 0.01:
                grade = "精英"
                reasons = [f"abs: ICIR={icir:.3f}>=0.15", f"IC={gd['mean_rankic']:.4f}>=0.01"]
            elif icir >= 0.08 and abs(gd["mean_rankic"]) >= 0.005:
                grade = "合格"
                reasons = [f"abs: ICIR={icir:.3f}>=0.08", f"IC={gd['mean_rankic']:.4f}>=0.005"]
            else:
                grade = "无效"
                reasons = [f"abs: ICIR={icir:.3f}, IC={gd['mean_rankic']:.4f}"]
        else:
            if composite >= 60 and icir >= 0.15 and abs(spread_t) >= 1.5:
                grade = "精英"
                reasons = [f"composite={composite:.0f}>=60", f"ICIR={icir:.3f}>=0.15"]
            elif composite >= 40 and icir >= 0.08:
                grade = "合格"
                reasons = [f"composite={composite:.0f}>=40", f"ICIR={icir:.3f}>=0.08"]
            else:
                grade = "无效"
                reasons = [f"composite={composite:.0f}, ICIR={icir:.3f}"]
        grades.append(FactorGrade(
            factor_id=gd["factor_id"],
            expression=gd["expression"],
            mean_rankic=gd["mean_rankic"],
            icir=gd["icir"],
            coverage=gd["coverage"],
            layer_spread=gd["layer_spread"],
            spread_t=gd["spread_t"],
            monotonic=gd["monotonic"],
            monthly_pos_share=gd["monthly_pos_share"],
            composite=round(composite, 1),
            grade=grade,
            reasons=reasons,
        ))
    return grades


# ────────────────────────────────────────────────────────────────
# Step4 低冗余门槛 (两两相关矩阵 + 贪心选择)
# ────────────────────────────────────────────────────────────────

def low_redundancy_select(factor_matrix: dict[str, pd.DataFrame],
                          scores: dict[str, float],
                          corr_threshold: float = 0.6,
                          keep_ratio: float = 0.5) -> list[str]:
    """低冗余门槛: 优先保留预测能力强、且与已选因子相关性较低的因子。

    贪心: 按得分降序, 逐个检查与已选集的 max|corr|, 低于阈值才保留。
    factor_matrix: {factor_id: date×stock 因子面板}
    scores: {factor_id: 综合得分/IC}
    返回保留的 factor_id 列表(按得分降序)。
    """
    ids = sorted(scores, key=lambda k: scores[k], reverse=True)
    if not ids:
        return []
    # 预计算两两相关矩阵 (用共同有效期的截面秩相关, 采样加速)
    cols = {i: ids[i] for i in range(len(ids))}
    corr_mat = {}
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            fa = factor_matrix[a].reindex_like(factor_matrix[b])
            fb = factor_matrix[b]
            # 采样最多 200 个交易日计算日均截面相关
            days = fa.index[:: max(1, len(fa) // 200)]
            rs = []
            for d in days:
                x, y = fa.loc[d].to_numpy(dtype=float), fb.loc[d].to_numpy(dtype=float)
                v = ~(np.isnan(x) | np.isnan(y))
                if v.sum() >= 10:
                    c = np.corrcoef(x[v], y[v])[0, 1]
                    if not np.isnan(c):
                        rs.append(float(c))
            corr_mat[(a, b)] = float(np.mean(rs)) if rs else 0.0

    kept: list[str] = []
    for cid in ids:
        if not kept:
            kept.append(cid)
            continue
        max_c = max(abs(corr_mat.get((min(cid, k), max(cid, k)), 0.0)) for k in kept)
        if max_c < corr_threshold:
            kept.append(cid)
    # keep_ratio 裁剪 (默认保留一半)
    if keep_ratio < 1.0:
        kept = kept[: max(1, int(len(ids) * keep_ratio))]
    return kept


# ────────────────────────────────────────────────────────────────
# Step3 多因子合成
# ────────────────────────────────────────────────────────────────

def ic_weighted_combine(factor_matrix: dict[str, pd.DataFrame],
                        ic_values: dict[str, float],
                        ids: Optional[list[str]] = None) -> pd.DataFrame:
    """线性加权合成: 权重 ∝ IC (截断负权重为 0)。"""
    if ids is None:
        ids = list(factor_matrix)
    w = {}
    for fid in ids:
        w[fid] = max(0.0, ic_values.get(fid, 0.0))
    tw = sum(w.values())
    if tw <= 1e-12:
        return pd.DataFrame(0.0, index=next(iter(factor_matrix.values())).index,
                            columns=next(iter(factor_matrix.values())).columns)
    out = None
    for fid, wi in w.items():
        f = factor_matrix[fid].fillna(0.0)
        out = f * (wi / tw) if out is None else out + f * (wi / tw)
    return out


def ridge_combine(factor_matrix: dict[str, pd.DataFrame],
                  forward_returns: pd.DataFrame,
                  ids: Optional[list[str]] = None,
                  alpha: float = 1.0,
                  vif_threshold: Optional[float] = None) -> tuple[pd.DataFrame, dict]:
    """机器学习合成 (numpy 岭回归兜底, 无 sklearn/LightGBM 依赖)。

    逐日截面: y = 未来收益, X = 因子值(标准化), 岭回归系数 → 加权合成。
    返回 (合成因子面板, {fid: 平均系数, ridge_alpha, n_days})。

    vif_threshold: 若指定(如 10.0), 先在岭回归前做 VIF 多重共线性筛查,
    剔除 VIF 超阈值的因子(R22 优化五: 岭回归只能压缩系数不能自动剔除无效因子)。
    """
    if ids is None:
        ids = list(factor_matrix)
    ids = list(ids)
    if vif_threshold is not None and len(ids) > 1:
        ids, vif_meta = vif_screen(factor_matrix, ids, threshold=vif_threshold)
    else:
        vif_meta = {"removed": [], "vif": {}}
    if not ids:
        # 全被 VIF 剔除: 退化为空合成(调用方应处理)
        return pd.DataFrame(0.0,
                            index=next(iter(factor_matrix.values())).index,
                            columns=next(iter(factor_matrix.values())).columns), {
            "fids": [], "ridge_alpha": alpha, "n_days": 0, "coefs": {},
            "vif": vif_meta, "all_removed": True}
    X_all = {fid: factor_matrix[fid] for fid in ids}
    n = len(forward_returns)
    coef_sum = {fid: 0.0 for fid in ids}
    n_days = 0
    for d in forward_returns.index:
        y = forward_returns.loc[d].to_numpy(dtype=float)
        X = np.column_stack([X_all[fid].loc[d].to_numpy(dtype=float) for fid in ids])
        v = ~(np.isnan(y) | np.isnan(X).any(axis=1))
        if v.sum() < 30:
            continue
        Xv = X[v]
        yv = y[v]
        # 标准化
        mu = Xv.mean(axis=0); sd = Xv.std(axis=0) + 1e-9
        Xs = (Xv - mu) / sd
        # 岭回归闭式解: (X^T X + αI)^-1 X^T y
        XtX = Xs.T @ Xs + alpha * np.eye(Xs.shape[1])
        try:
            beta = np.linalg.solve(XtX, Xs.T @ yv)
        except np.linalg.LinAlgError:
            continue
        for i, fid in enumerate(ids):
            coef_sum[fid] += float(beta[i])
        n_days += 1

    if n_days == 0:
        return ic_weighted_combine(factor_matrix, {fid: 0.0 for fid in ids}, ids), {
            "fids": ids, "ridge_alpha": alpha, "n_days": 0, "coefs": {},
            "vif": vif_meta}
    coefs = {fid: round(coef_sum[fid] / n_days, 5) for fid in ids}
    # 负系数截断 (只做多)
    pos = {fid: max(0.0, c) for fid, c in coefs.items()}
    tw = sum(pos.values())
    if tw <= 1e-12:
        pos = {fid: 1.0 for fid in ids}
        tw = float(len(ids))
    out = None
    for fid, c in pos.items():
        f = factor_matrix[fid].fillna(0.0)
        out = f * (c / tw) if out is None else out + f * (c / tw)
    return out, {"fids": ids, "ridge_alpha": alpha, "n_days": n_days, "coefs": coefs,
                 "vif": vif_meta}


def vif_screen(factor_matrix: dict[str, pd.DataFrame],
               ids: Optional[list[str]] = None,
               threshold: float = 10.0,
               max_days: int = 200) -> tuple[list[str], dict]:
    """方差膨胀因子 (VIF) 筛查: 剔除 VIF > threshold 的因子。

    动机 (R22 优化五): 岭回归能压缩系数但无法自动剔除无效因子。若候选池
    含严重共线因子, 组合在极端行情下不稳。VIF = 1/(1-R²), R² = 该因子对
    其余因子的回归决定系数。VIF > 10 视为严重多重共线性。

    实现: 逐日截面回归(采样 ≤max_days 日), 每因子取平均 VIF, 迭代剔除
    当前 VIF 最高且超阈值的因子(贪心, 每轮重算), 直到全部 ≤ 阈值或剩 1 个。

    返回 (保留 ids, {"removed": [...], "vif": {fid: 均值VIF}})。
    """
    if ids is None:
        ids = list(factor_matrix)
    ids = [i for i in ids if i in factor_matrix]
    if len(ids) <= 1:
        return list(ids), {"removed": [], "vif": {i: 0.0 for i in ids}}

    # 采样交易日 (共同索引交集)
    idxs = [set(factor_matrix[i].dropna(how="all").index) for i in ids]
    common = sorted(set.intersection(*idxs)) if idxs else []
    if len(common) > max_days:
        step = len(common) // max_days
        common = common[::step]
    if not common:
        return list(ids), {"removed": [], "vif": {i: float("inf") for i in ids}}

    def _mean_vif(remain: list[str]) -> dict[str, float]:
        """对 remain 因子算平均 VIF (逐日截面回归)。"""
        sums = {i: 0.0 for i in remain}
        cnt = {i: 0 for i in remain}
        for d in common:
            X = np.column_stack(
                [factor_matrix[i].loc[d].to_numpy(dtype=float) for i in remain])
            v = ~np.isnan(X).any(axis=1)
            if v.sum() < max(10, len(remain) + 1):
                continue
            Xv = X[v]
            # 标准化
            mu = Xv.mean(axis=0); sd = Xv.std(axis=0) + 1e-12
            Xs = (Xv - mu) / sd
            n, k = Xs.shape
            for j in range(k):
                y = Xs[:, j]
                Xo = np.delete(Xs, j, axis=1)
                # 加极小对角正则, 防奇异
                try:
                    beta = np.linalg.lstsq(Xo.T @ Xo + 1e-6 * np.eye(k - 1),
                                           Xo.T @ y, rcond=None)[0]
                    pred = Xo @ beta
                    sse = float(np.sum((y - pred) ** 2))
                    sst = float(np.sum((y - y.mean()) ** 2))
                    r2 = 1.0 - sse / sst if sst > 1e-12 else 0.0
                    vif = 1.0 / (1.0 - r2) if r2 < 0.999999 else float("inf")
                except np.linalg.LinAlgError:
                    vif = float("inf")
                sums[remain[j]] += vif
                cnt[remain[j]] += 1
        return {i: (sums[i] / cnt[i] if cnt[i] else float("inf")) for i in remain}

    remain = list(ids)
    vif_record: dict[str, float] = {}
    removed: list[str] = []
    # 贪心迭代剔除
    for _ in range(len(ids)):
        vifs = _mean_vif(remain)
        vif_record.update(vifs)
        # 找 VIF 最高且超阈值的
        over = {i: v for i, v in vifs.items() if v > threshold}
        if not over:
            break
        worst = max(over, key=lambda i: over[i])
        removed.append(worst)
        remain.remove(worst)
        if len(remain) <= 1:
            break
    return remain, {"removed": removed, "vif": {i: round(vif_record[i], 2) for i in vif_record}}


# ────────────────────────────────────────────────────────────────
# Step1 批生成统一入口
# ────────────────────────────────────────────────────────────────

def batch_generate(panel: pd.DataFrame,
                   seeds: list[str],
                   n_per_route: int = 10,
                   rng_seed: int = 42) -> dict[str, list[str]]:
    """批生成: 从种子出发, 模板GA (GeneSpliceSearch) + 简单变异/交叉 生成候选表达式。

    返回 {"gene_splice": [expr...], "mutated": [expr...]}。
    注: LLM 语义进化路线 (llm_evolve.LLMEvolutionSearch) 需要 client, 由调用方
    自行接入; 本入口提供无 LLM 的确定性生成 (测试/离线可用)。
    """
    from .hybrid_miner import LLMGeneBank, GeneSpliceSearch

    rng = random.Random(rng_seed)
    bank = LLMGeneBank([{"expression": s, "rationale": "seed"} for s in seeds])
    gs = GeneSpliceSearch(bank, panel, rng_seed=rng_seed)
    # 直接调用内部表达式生成逻辑 (与 run() 共享算子池)
    candidates = set()
    for _ in range(n_per_route):
        e1 = bank.random_individual(rng)[0]
        e2 = bank.random_individual(rng)[0]
        candidates.add(bank.crossover(e1, e2, rng))
        candidates.add(bank.mutate(e1, rng))
    # 补种子
    for s in seeds:
        candidates.add(s)
    return {"gene_splice": sorted(candidates)}


# ────────────────────────────────────────────────────────────────
# 论文驱动的组合层优化 (2026-09-03, 59 篇 RL×多因子精读)
# ────────────────────────────────────────────────────────────────
# 共识 → 实现:
#   2011.05381 Dirichlet 策略 → 浓度参数化, 权重非负且和为 1
#   2301.05300 Reward Clipping   → 温度缩放控制集中度
#   多篇 高相关规避             → 相关矩阵惩罚重复暴露
#   AlphaZeroBeta α-β-TC 复合   → 组合评估加 β 敞口惩罚
#   MAPS 多智能体               → 家族分组模块化合成
# ────────────────────────────────────────────────────────────────


def _corr_penalized_concentration(
    ic_scores: dict[str, float],
    icir_scores: dict[str, float],
    factor_panels: dict[str, pd.DataFrame],
    ids: list[str],
    corr_penalty: float = 1.0,
    kappa: float = 4.0,
) -> dict[str, float]:
    """Dirichlet 浓度参数: α_i = exp(κ · |IC_i| · ICIR_i), 受相关性惩罚调节。

    指数形式对 IC 差异更敏感 (线性形式在小 IC 区间几乎平坦)。
    相关性惩罚: 若因子 i 与池中其他因子平均相关度高, 其浓度被压低(避免重复暴露)。

    corr_penalty=0 时无惩罚(纯浓度); >0 时惩罚强度; kappa 控制浓度放大倍数。
    """
    # 1. 基础浓度 (指数形式)
    alphas = {}
    for fid in ids:
        ic = ic_scores.get(fid, 0.0)
        icir = max(0.0, icir_scores.get(fid, 0.0))
        # 浓度正比于 IC 强度 × ICIR 信噪比, 指数放大区分度
        ra = math.exp(kappa * abs(ic) * icir)
        alphas[fid] = max(1e-9, ra)

    # 2. 相关性惩罚
    if corr_penalty > 1e-9 and len(ids) > 1:
        corr_matrix = _compute_corr_matrix(factor_panels, ids)

        # 逐因子平均相关度(与其余因子的绝对相关)
        mean_corr = {}
        for i, fid in enumerate(ids):
            others = [ids[j] for j in range(len(ids)) if j != i]
            vals = [abs(corr_matrix.loc[fid, o]) for o in others]
            vals = [0.0 if (np.isnan(v) or np.isinf(v)) else v for v in vals]
            mean_corr[fid] = np.mean(vals) if vals else 0.0

        # 高相关 → 浓度折扣
        for fid in ids:
            discount = 1.0 / (1.0 + corr_penalty * mean_corr.get(fid, 0.0))
            alphas[fid] *= discount

    return alphas


def _compute_corr_matrix(factor_panels: dict[str, pd.DataFrame],
                         ids: list[str]) -> pd.DataFrame:
    """计算因子面板两两 Spearman 相关矩阵。

    每对因子用双方有效观测(∩非NaN)计算, 避免 fillna(0) 把缺失值当真实
    水平排名(否则相关被系统性拉低/扭曲)。样本量 ≤200 日时全用, 否则均匀采样。
    """
    from scipy.stats import rankdata

    common = None
    for fid in ids:
        idx = set(factor_panels[fid].dropna(how="all").index)
        common = idx if common is None else common & idx
    if not common:
        return pd.DataFrame(0.0, index=ids, columns=ids)
    common = sorted(common)
    # 采样 ≤200 日
    if len(common) > 200:
        step = len(common) // 200
        common = common[::step]

    n = len(ids)
    corr = np.full((n, n), np.nan)
    for i in range(n):
        corr[i, i] = 1.0
        for j in range(i + 1, n):
            a = factor_panels[ids[i]].loc[common].to_numpy(dtype=float).ravel()
            b = factor_panels[ids[j]].loc[common].to_numpy(dtype=float).ravel()
            valid = ~(np.isnan(a) | np.isnan(b))
            if valid.sum() < 20:  # 有效观测不足 → 视为不相关(无证据)
                c = 0.0
            else:
                ra = rankdata(a[valid])
                rb = rankdata(b[valid])
                if ra.std(ddof=0) < 1e-12 or rb.std(ddof=0) < 1e-12:
                    c = 0.0
                else:
                    c = float(np.corrcoef(ra, rb)[0, 1])
            corr[i, j] = corr[j, i] = c
    return pd.DataFrame(corr, index=ids, columns=ids)


FAMILY_KEYWORD_RULES: dict[str, tuple[str, ...]] = {
    "reversal": ("reversal", "反转", "拐点", "超跌", "mean_rev", "rsi", "boll"),
    "momentum": ("momentum", "动量", "趋势", "roc", "macd", "trix", "adx"),
    "volume": ("volume", "成交量", "量", "换手", "turnover", "vol", "amount"),
    "lowvol": ("lowvol", "低波", "波动", "volatility", "std", "atr", "beta"),
    "price_volume": ("price_volume", "量价", "价量", "corr", "vpt", "obv"),
    "liquidity": ("liquidity", "流动性", "amihud", "illiquidity"),
    "event": ("event", "事件", "涨停", "复牌", "limit"),
    "fundamental": ("fundamental", "基本面", "roe", "估值", "盈利", "成长", "现金流",
                    "ep", "bp", "margin", "负债", "quality", "value", "growth"),
    "composite": ("composite", "复合", "合成", "组合", "score"),
}


def infer_family_map(expressions: list[str]) -> dict[str, str]:
    """按表达式关键词推断因子家族 (确定性规则, 不依赖 LLM)。

    family_hierarchical_combine 的家族分层输入来源: 先表达式分类,
    再组内 Dirichlet + 组间 Dirichlet 合成。

    未命中任何家族 → "other" (独立一组, 避免混入语义相近家族)。
    """
    fam_map = {}
    for expr in expressions:
        e = (expr or "").lower()
        matched = None
        for fam, kws in FAMILY_KEYWORD_RULES.items():
            if any(k.lower() in e for k in kws):
                matched = fam
                break
        fam_map[expr] = matched or "other"
    return fam_map


def temperature_scale_weight(alphas: dict[str, float],
                             temperature: float = 1.0) -> dict[str, float]:
    """Softmax 温度缩放: α_i / T → softmax, T 控制权重集中度。

    T=1.0 标准 softmax; T→0 趋于 one-hot(最集中); T→∞ 趋于均匀。
    """
    if temperature < 1e-9:
        # 极端低温或非法负温度: one-hot (取最大浓度)
        best = max(alphas, key=lambda k: alphas[k])
        return {k: 1.0 if k == best else 0.0 for k in alphas}
    vals = np.array([alphas[k] for k in alphas], dtype=float)
    vals = vals / temperature
    # 防溢出
    vals = vals - vals.max()
    exp = np.exp(vals)
    soft = exp / exp.sum()
    return {k: float(soft[i]) for i, k in enumerate(alphas)}


def dirichlet_combine(factor_matrix: dict[str, pd.DataFrame],
                      ic_values: dict[str, float],
                      icir_values: dict[str, float] | None = None,
                      factor_panels: dict[str, pd.DataFrame] | None = None,
                      ids: list[str] | None = None,
                      temperature: float = 1.0,
                      corr_penalty: float = 1.0,
                      kappa: float = 2.0) -> tuple[pd.DataFrame, dict]:
    """Dirichlet 浓度参数化加权组合 (2011.05381 论文落地)。

    浓度参数 α_i ∝ (1+|IC|·ICIR)^κ, 受相关性惩罚折扣。
    通过 softmax 温度缩放控制集中度。

    返回 (合成因子面板, {weights: {fid: w}, alphas: {fid: α}, meta})。
    """
    if ids is None:
        ids = list(factor_matrix)
    requested = set(ids)
    ids = [i for i in ids if i in factor_matrix]
    missing = requested - set(ids)
    if missing:
        import warnings
        warnings.warn(
            f"dirichlet_combine: 因子 {sorted(missing)} 不在 factor_matrix 中, 已静默丢弃"
            f" (拼写错误或未加载?)"
        )
    if not ids:
        return pd.DataFrame(), {"weights": {}, "alphas": {}, "error": "空池"}

    # 兜底 ICIR
    if icir_values is None:
        icir_values = {fid: max(0.0, abs(ic_values.get(fid, 0.0)) * 2.0)
                       for fid in ids}
    if factor_panels is None:
        factor_panels = factor_matrix  # 用于相关矩阵计算

    # 1. 计算浓度参数
    alphas = _corr_penalized_concentration(
        ic_values, icir_values, factor_panels, ids,
        corr_penalty=corr_penalty, kappa=kappa)

    # 2. 温度缩放 → 权重
    weights = temperature_scale_weight(alphas, temperature=temperature)

    # 3. 加权合成
    tw = sum(weights.values())
    if tw <= 1e-12:
        # 退化为均匀
        weights = {fid: 1.0 / len(ids) for fid in ids}
        tw = 1.0
    out = None
    for fid, w in weights.items():
        f = factor_matrix[fid].fillna(0.0)
        out = f * (w / tw) if out is None else out + f * (w / tw)

    return out, {
        "weights": {k: round(v, 6) for k, v in weights.items()},
        "alphas": {k: round(v, 4) for k, v in alphas.items()},
        "temperature": temperature,
        "corr_penalty": corr_penalty,
        "kappa": kappa,
    }


def family_hierarchical_combine(
    factor_matrix: dict[str, pd.DataFrame],
    ic_values: dict[str, float],
    icir_values: dict[str, float] | None = None,
    factor_panels: dict[str, pd.DataFrame] | None = None,
    family_map: dict[str, str] | None = None,
    ids: list[str] | None = None,
    temperature: float = 1.0,
    corr_penalty: float = 1.0,
    kappa: float = 2.0,
) -> tuple[pd.DataFrame, dict]:
    """家族分层组合 (MAPS 多智能体启发): 组内 Dirichlet 合成 → 组间相关惩罚合成。

    family_map: {factor_id: family_name}, 如 {"expr1": "momentum", "expr2": "reversal"}。
    无 family_map 时退化为 dirichlet_combine。
    """
    if ids is None:
        ids = list(factor_matrix)
    requested = set(ids)
    ids = [i for i in ids if i in factor_matrix]
    missing = requested - set(ids)
    if missing:
        import warnings
        warnings.warn(
            f"family_hierarchical_combine: 因子 {sorted(missing)} 不在 factor_matrix 中, "
            f"已静默丢弃 (拼写错误或未加载?)"
        )
    if not ids:
        return pd.DataFrame(), {"families": {}, "error": "空池"}

    if family_map is None:
        # 退化
        return dirichlet_combine(factor_matrix, ic_values, icir_values,
                                 factor_panels, ids, temperature,
                                 corr_penalty, kappa)

    # 按家族分组
    families: dict[str, list[str]] = {}
    for fid in ids:
        fam = family_map.get(fid, "other")
        families.setdefault(fam, []).append(fid)

    if factor_panels is None:
        factor_panels = factor_matrix

    # 组内合成 (每个家族一个 Dirichlet 组合)
    family_combined = {}
    family_meta = {}
    for fam, fam_ids in families.items():
        if len(fam_ids) == 1:
            f = factor_matrix[fam_ids[0]].fillna(0.0)
            family_combined[fam] = f
            family_meta[fam] = {"weights": {fam_ids[0]: 1.0}, "method": "single"}
        else:
            combined, meta = dirichlet_combine(
                factor_matrix, ic_values, icir_values, factor_panels,
                fam_ids, temperature, corr_penalty, kappa)
            family_combined[fam] = combined
            family_meta[fam] = {"weights": meta["weights"], "method": "dirichlet"}

    # 组间合成: 用家族合并面板作为"因子", IC 取组内均值
    fam_ic = {}
    for fam in family_combined:
        s = sum(ic_values.get(fid, 0.0) for fid in families[fam])
        n = len(families[fam])
        fam_ic[fam] = s / n if n > 0 else 0.0

    # 组间 Dirichlet 组合 (用家族面板 + 家族 IC)
    out, cross_meta = dirichlet_combine(
        family_combined, fam_ic,
        {fam: max(0.0, abs(fam_ic.get(fam, 0.0)) * 2.0) for fam in family_combined},
        family_combined, list(family_combined.keys()),
        temperature, corr_penalty, kappa)

    return out, {
        "families": {fam: family_meta[fam] for fam in families},
        "cross_weights": cross_meta.get("weights", {}),
        "cross_alphas": cross_meta.get("alphas", {}),
    }


def rolling_ic_combine(
    factor_matrix: dict[str, pd.DataFrame],
    forward: pd.DataFrame,
    ids: list[str],
    label_horizon_days: int,
    n_folds: int = 4,
    min_train_days: int = 120,
) -> tuple[pd.DataFrame, dict]:
    """滚动 IC 加权组合: 将评价期分段, 每段使用该段开始前已到期标签的 IC 均值定权。

    与 ic_weighted_combine (全样本静态权重) 的区别:
      - 各段权重仅依赖该段开始前已到期的收益标签
      - 段内权重固定, 段间可能变化
      - 权重在 folds_used 段之间滚动更新

    Parameters
    ----------
    factor_matrix : {fid: date×code panel}
    forward       : date×code 前向收益面板
    ids           : 因子 ID 列表
    label_horizon_days : 标签到期所需交易日数
    n_folds       : 滚动分段数
    min_train_days: 每段最少训练历史天数

    Returns
    -------
    combined : pd.DataFrame (date×code) — 滚动加权组合因子
    meta     : dict — 各段权重/分段数等信息
    """
    if label_horizon_days < 1:
        raise ValueError("label_horizon_days 必须 >= 1 个交易日")
    idx = forward.index
    if idx.has_duplicates or not idx.is_monotonic_increasing:
        raise ValueError("forward 日期必须唯一且递增")

    # 预计算各因子逐日 IC
    ics: dict[str, pd.Series] = {}
    for fid in ids:
        panel = factor_matrix.get(fid)
        if panel is None:
            raise ValueError(f"因子 {fid} 不在 factor_matrix 中")
        ics[fid] = daily_rank_ic(panel, forward).reindex(idx)

    pieces: list[pd.DataFrame] = []
    fold_weights: list[dict[str, float]] = []

    for seg in np.array_split(np.arange(len(idx)), n_folds):
        if not len(seg):
            continue
        stop = max(0, int(seg[0]) - label_horizon_days)
        if stop < min_train_days:
            continue
        hist = {fid: ics[fid].iloc[:stop].dropna() for fid in ids}
        if any(len(hist[fid]) < min_train_days for fid in ids):
            continue
        means = {fid: float(hist[fid].mean()) for fid in ids}
        total_abs = sum(abs(means[fid]) for fid in ids)
        if total_abs > 1e-12:
            weights = {fid: abs(means[fid]) / total_abs for fid in ids}
        else:
            weights = {fid: 1.0 / len(ids) for fid in ids}
        segment = idx[seg[0]:seg[-1] + 1]
        pieces.append(ic_weighted_combine(factor_matrix, weights, ids).loc[segment])
        fold_weights.append(weights)

    if not pieces:
        # 退化: 滚动训练不足, 回退到全样本等权
        ew = {fid: 1.0 / len(ids) for fid in ids}
        return ic_weighted_combine(factor_matrix, ew, ids), {
            "method": "rolling_ic",
            "note": "滚动训练不足, 回退到全样本等权",
            "folds_used": 0, "folds_total": n_folds,
            "label_horizon_days": label_horizon_days,
            "fold_weights": [],
        }

    combined = pd.concat(pieces).sort_index()
    combined = combined[~combined.index.duplicated(keep="first")]
    return combined, {
        "method": "rolling_ic",
        "note": "每段使用该段开始前已到期标签的 IC 均值加权; 段内权重固定",
        "folds_used": len(pieces),
        "folds_total": n_folds,
        "label_horizon_days": label_horizon_days,
        "fold_weights": fold_weights,
    }


def load_market_benchmark(data_dir: str | None = None,
                          universe: str = "zz1000") -> pd.Series:
    """等权市场基准收益 (日频, 对数收益) — CSMAR 世界 (用户裁定 2026-09-13: 禁 akshare)。

    数据源: data_csmar/TRD_Dalyr 的 Dretwd (CSMAR 官方复权日收益率), 按中证1000
    真 PIT 成分逐日等权平均。data_csmar 缺失 → 空 Series (调用方降级处理)。
    保留 data_dir 参数仅为兼容旧调用签名, 不再读取旧 CSV 缓存。
    """
    try:
        from . import csmar_loader as wl
        if not wl.csmar_available():
            return pd.Series(dtype=float)
        w = wl._load_table("TRD_Dalyr")
        w["code"] = w["Stkcd"].astype(str).str.slice(0, 6)
        w["dt"] = pd.to_datetime(w["Trddt"])
        w["ret"] = pd.to_numeric(w["Dretwd"], errors="coerce")
        wide = w.pivot_table(index="dt", columns="code", values="ret",
                             aggfunc="last").sort_index()
        idx = wl.universe_mask_from_events(wide.index, list(wide.columns))
        aligned = idx.reindex(wide.index).fillna(False).values
        vals = wide.to_numpy()
        bench = pd.Series(
            np.nansum(np.where(aligned, vals, np.nan), axis=1)
            / np.maximum((aligned & ~np.isnan(vals)).sum(axis=1), 1),
            index=wide.index)
        bench = bench.dropna()
        return np.log1p(bench)
    except Exception:  # noqa: BLE001 — 数据缺失静默降级为无基准
        return pd.Series(dtype=float)


def tune_combine_params(
    factor_matrix: dict[str, pd.DataFrame],
    ic_values: dict[str, float],
    icir_values: dict[str, float] | None,
    forward_returns: pd.DataFrame,
    ids: list[str] | None = None,
    temperatures: list[float] | None = None,
    kappas: list[float] | None = None,
    corr_penalties: list[float] | None = None,
    metric: str = "icir",
) -> dict:
    """温度/κ/相关性惩罚小网格搜索, 选 ICIR(默认)最优参数。

    论文共识 (2301.05300 Reward Clipping, 多篇): 奖励/权重工程的参数
    比网络结构更重要。本函数在 {T × κ × corr_penalty} 网格上评估
    dirichlet_combine, 返回最优参数 + 全网格明细。

    返回:
        {"best": {temperature, kappa, corr_penalty, metric值},
         "grid": [{params..., metric值}...], "n": 网格数}
    """
    from scipy.stats import spearmanr

    if ids is None:
        ids = list(factor_matrix)
    ids = [i for i in ids if i in factor_matrix]
    if not ids:
        return {"best": None, "grid": [], "n": 0}

    temperatures = temperatures or [0.5, 1.0, 2.0]
    kappas = kappas or [2.0, 4.0, 8.0]
    corr_penalties = corr_penalties or [0.0, 1.0, 5.0]

    if icir_values is None:
        icir_values = {fid: max(0.0, abs(ic_values.get(fid, 0.0)) * 2.0) for fid in ids}

    grid_results = []
    best = None
    best_score = -float("inf")

    for T in temperatures:
        for k in kappas:
            for cp in corr_penalties:
                try:
                    combined, _ = dirichlet_combine(
                        factor_matrix, ic_values, icir_values, factor_matrix,
                        ids, temperature=T, corr_penalty=cp, kappa=k)
                    # 评估 ICIR
                    ics = []
                    for d in forward_returns.index:
                        x = combined.loc[d].to_numpy(dtype=float)
                        y = forward_returns.loc[d].to_numpy(dtype=float)
                        v = ~(np.isnan(x) | np.isnan(y))
                        if v.sum() >= 10:
                            rho = spearmanr(x[v], y[v]).statistic
                            if not np.isnan(rho):
                                ics.append(float(rho))
                    arr = np.asarray(ics)
                    score_icir = float(arr.mean() / arr.std(ddof=1)) if len(arr) > 20 and arr.std() > 1e-12 else 0.0
                    score_ic = float(arr.mean()) if len(arr) > 0 else 0.0
                    score = score_icir if metric == "icir" else score_ic
                except Exception as e:  # noqa: BLE001 — 网格单点失败跳过
                    score_icir, score_ic, score = 0.0, 0.0, -float("inf")

                entry = {"temperature": T, "kappa": k, "corr_penalty": cp,
                         "icir": round(score_icir, 4), "ic": round(score_ic, 5),
                         "score": round(score, 4)}
                grid_results.append(entry)
                if score > best_score:
                    best_score = score
                    best = entry

    return {"best": best, "grid": grid_results, "n": len(grid_results)}


def beta_penalized_eval(factor: pd.DataFrame,
                        forward_returns: pd.DataFrame,
                        benchmark: pd.Series | None = None,
                        beta_penalty: float = 0.5,
                        tc_penalty: float = 0.01) -> dict:
    """α-β-TC 复合评估 (AlphaZeroBeta 论文落地)。

    在标准分层回测基础上, 加入:
    - β 敞口惩罚: 组合收益对基准的回归系数绝对值
    - TC 换手惩罚: 组合换手率

    返回 {mean_rankic, icir, spread, spread_t, beta, tc, combined_score}。
    """
    from .pipeline import layer_backtest
    from scipy.stats import spearmanr

    # 基础评估
    lr = layer_backtest(factor, forward_returns, n_groups=5)
    ics = []
    for d in forward_returns.index:
        x = factor.loc[d].to_numpy(dtype=float)
        y = forward_returns.loc[d].to_numpy(dtype=float)
        v = ~(np.isnan(x) | np.isnan(y))
        if v.sum() >= 10:
            rho = spearmanr(x[v], y[v]).statistic
            if not np.isnan(rho):
                ics.append(float(rho))
    arr = np.asarray(ics)
    mean_rankic = round(float(arr.mean()), 5) if len(arr) > 0 else 0.0
    icir = round(float(arr.mean() / arr.std(ddof=1)), 4) if len(arr) > 20 and arr.std() > 1e-12 else 0.0

    # β 敞口 (组合收益对基准)
    beta = 0.0
    if benchmark is not None and len(lr.spread_series) > 20:
        # 用 forward_returns 日期对齐 spread 与基准
        valid_dates = [d for d in forward_returns.index[:len(lr.spread_series)]]
        spread_vals = lr.spread_series[:len(valid_dates)]
        bm = benchmark.reindex(valid_dates).dropna()
        sp_idx = [i for i, d in enumerate(valid_dates) if d in bm.index]
        sp = [spread_vals[i] for i in sp_idx]
        bm_v = bm.values[:len(sp)]
        if len(sp) > 20 and len(bm_v) == len(sp):
            from scipy import stats as _stats
            beta = abs(float(_stats.linregress(bm_v, np.array(sp)).slope))

    # 换手率 (近似: 合成因子的日间变化率)
    turnover = 0.0
    if factor.shape[0] > 1:
        delta = factor.diff().abs().sum(axis=1).mean()
        turnover = round(float(delta / (factor.shape[1] + 1)), 4)

    # 复合得分: ICIR × (1 - beta_penalty*|β|) × (1 - tc_penalty*turnover)
    beta_adj = 1.0 - beta_penalty * beta
    tc_adj = 1.0 - tc_penalty * turnover
    combined_score = round(icir * max(0.0, beta_adj) * max(0.0, tc_adj), 4)

    return {
        "mean_rankic": mean_rankic,
        "icir": icir,
        "spread": lr.top_bottom_spread,
        "spread_t": lr.spread_t,
        "beta": round(beta, 4),
        "turnover": turnover,
        "combined_score": combined_score,
    }
