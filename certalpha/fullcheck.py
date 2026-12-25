"""昂贵全检 (Full Check) — 过预筛后的因子才能进入这里.

三件套与口径:
1. walk_forward_ic : 开发区间分段 RankIC 稳健性，逐段 HAC 校正，不代表独立 OOS。
2. deflated_sharpe : 本模块 IC 输入仅作诊断；正式 DSR 必须使用已对账净收益。
3. cscv_pbo        : 条件闸门。仅当存在参数族(S>=2 配置的收益矩阵)时计算;
                     算法与 research_notes/exp_a_pbo_donchian.py(PBO=0.799实证)同源

范畴铁律(评审修正#1): 单因子无参数族时 pbo=None 是合法状态,
任何"给单因子硬算 PBO"的调用会被显式拒绝。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .prescreen import daily_rank_ic


# ---------------------------------------------------------------------------
# 1. Walk-forward 分段稳健性
# ---------------------------------------------------------------------------

@dataclass
class WalkForwardResult:
    seg_mean_rankic: list[float] = field(default_factory=list)
    wf_icir: float = 0.0            # 段间 IC均值/段间IC标准差
    worst_seg_rankic: float = 0.0   # 最差段(符号保留)
    worst_seg_z: float | None = None  # HAC statistic; missing is not a pass
    n_segments: int = 0
    segment_statistics: list[dict] = field(default_factory=list)
    status: str = "insufficient"


def walk_forward_ic(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    n_segments: int = 5,
    min_stocks: int = 10,
    horizon: int = 5,
    direction: int = 1,
) -> WalkForwardResult:
    """按时间等分 K 段, 逐段算 RankIC 均值——段间一致性即伪 OOS 稳健性。

    闸门语义(2026-08-27 精化): 原「worst_seg_positive: 最差段>0」对弱因子
    有 ~30% 的噪声误杀率(段均值波动 ≈ 段标准误, 真 IC≈0.017 的因子每段
    有 ~8% 概率为负, 5 段合计 ~34%)。改为 z 检验:
      最差段不得显著为负(worst_seg_z > -1.96)。
    f1 低波/f2 SLP 的 -0.04 段(z≈-3.3)仍会被拒——只放过噪声级微负段。

    注意: 这是分段稳健性检查, 不是真正的封存测试段;
    终评仍须以一次性封存的 holdout 为准(用户铁律)。
    """
    from .statistical_validation import InferencePolicy, hac_mean
    if type(n_segments) is not int or n_segments < 2:
        raise ValueError("n_segments must be >= 2")
    policy = InferencePolicy(horizon=horizon)
    res = WalkForwardResult(n_segments=n_segments)
    ics = daily_rank_ic(factor, forward_returns, min_stocks=min_stocks).reindex(factor.index)
    for positions in np.array_split(np.arange(len(ics)), n_segments):
        segment = ics.iloc[positions]
        stat = hac_mean(segment, direction=direction, policy=policy)
        stat.update(start=str(segment.index[0]) if len(segment) else None,
                    end=str(segment.index[-1]) if len(segment) else None)
        res.segment_statistics.append(stat)
    # Keep empty/constant/short segments in the denominator. Never replace a
    # zero variance estimate with a large, apparently significant sentinel.
    if any("z_hac" not in stat for stat in res.segment_statistics):
        return res
    arr = np.asarray([stat["mean"] for stat in res.segment_statistics])
    res.seg_mean_rankic = [round(float(m), 5) for m in arr]
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    res.wf_icir = round(float(arr.mean()) / sd, 4) if sd > 1e-12 else 0.0
    if len(arr):
        res.worst_seg_rankic = round(float(arr.min()), 5)
        w_idx = int(np.argmin(arr))
        res.worst_seg_z = res.segment_statistics[w_idx]["z_hac"]
        res.status = "computed"
    return res


# ---------------------------------------------------------------------------
# 2. Deflated Sharpe (主闸门) —— 施加在日度 IC 序列上
# ---------------------------------------------------------------------------

_EULER_GAMMA = 0.5772156649


@dataclass
class DSRResult:
    sr_annualized: float = 0.0      # IC 序列年化 "Sharpe"(=年化ICIR)
    sr0_threshold: float = 0.0      # N 次独立尝试下的期望最大 SR 零界
    dsr_probability: float = 0.0    # >=0.95 判显著
    n_trials_used: int = 0
    sr_std_source: str = "constant_default"   # E-11: 实测横截面 / 常数默认
    sr_std_estimated: bool = False            # E-11: trials_sr_std 是否来自实测分布


def deflated_sharpe(
    ic_series: pd.Series,
    n_trials: int,
    trials_sr_std: float = 0.5,
    min_obs: int = 60,
    trials_icir_series: Optional[list] = None,
    *, trials_sharpe_series: Optional[list] = None,
) -> DSRResult:
    """对 IC 序列计算 DSR 显著性概率。

    n_trials: 截至目前台账中已尝试的独立假设总数(含本因子)。
              这是多重检验修正的强度来源——试得越多, 单个 IC 越不值钱。
    trials_sr_std: 各次尝试 SR 的横截面标准差估计(LdP 建议用实测)。
    trials_icir_series (E-11): 同一 campaign 已评估候选的 ICIR 横截面列表。
              非空且 >=5 个 → 用 std(ICIR)*sqrt(252) 换算 trials_sr_std,
              sr_std_source="cross_sectional" 且 sr_std_estimated=True;
              缺失/样本不足 → 保守默认 0.5, sr_std_estimated=False,
              调用方应据此把 DSR 判定标为 inconclusive(不假装精确)。

    判定: dsr_probability >= 0.95 → 通过主闸门。
    """
    if trials_sharpe_series is not None and trials_icir_series is not None:
        raise ValueError("净策略 Sharpe 与 ICIR 横截面不得混用")
    if trials_sharpe_series is not None:
        arr = np.asarray(trials_sharpe_series, dtype=float)
        if arr.ndim != 1 or len(arr) != n_trials or not np.isfinite(arr).all():
            raise ValueError("Sharpe 横截面必须覆盖全部试验且为有限日频值")
        trials_icir_series = trials_sharpe_series
    x = ic_series.dropna().to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("DSR 输入含非有限值")
    out = DSRResult(n_trials_used=int(n_trials))
    if len(x) < min_obs or n_trials < 2:
        # n_trials<2 无法构成多重检验修正(旧实现在 n_trials=1 时 norm_ppf(0) 直接抛
        # ValueError), 现按 fail-closed 返回 prob=0.0: 不给通过证据, 也不冒充精确。
        return out
    sd = float(x.std(ddof=1))
    if sd < 1e-12:
        return out
    # E-11: 尝试从 campaign 候选 ICIR 横截面估计 trials_sr_std
    if trials_icir_series is not None and len(trials_icir_series) >= 5:
        arr = np.asarray(trials_icir_series, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) >= 5 and float(arr.std(ddof=1)) > 1e-12:
            trials_sr_std = float(arr.std(ddof=1)) * math.sqrt(252.0)
            out.sr_std_source = "cross_sectional"
            out.sr_std_estimated = True
    sr_ann = float(x.mean()) / sd * math.sqrt(252.0)   # 年化 SR(仅展示/对外比较口径)
    # P0-2 修复(2026-10-16 独立复验): 概率公式全程改用日频一致口径。
    # 旧实现把年化 SR 直接代入含日度样本量 sqrt(n-1) 与日度高阶矩的公式
    # (频率混用), z 被放大约 sqrt(252) 倍 → DSR 系统性虚高;
    # 复验反例: 同组输入旧实现 prob=1.0000, 日频一致口径 0.6245, 跨过 0.95 阈值。
    # LdP 2014 原文示例即在非年化口径下计算, 该差异不是数值近似误差。
    sr = float(x.mean()) / sd                        # 日频 SR(计算口径)
    # 零界: N 次独立尝试下期望的最大 SR (LdP 2014, expected-max 公式)。
    # trials_sr_std 以年化 SR 单位给出(E-11: std(ICIR)*sqrt(252) 或默认 0.5),
    # 先在年化单位算 sr0_ann, 再换算到日频参与概率计算; 展示回写仍用年化单位。
    z1 = _norm_ppf(1.0 - 1.0 / n_trials)
    z2 = _norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    sr0_ann = trials_sr_std * ((1.0 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2)
    sr0 = sr0_ann / math.sqrt(252.0)                 # 零界日频口径(计算用)
    # 高阶矩修正(经验偏度/峰度, 与 x 同为日频序列)
    centered = x - x.mean()
    skew = float((centered**3).mean() / sd**3)
    kurt = float((centered**4).mean() / sd**4)
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr))
    prob = _norm_cdf((sr - sr0) * math.sqrt(len(x) - 1) / denom)
    out.sr_annualized = round(sr_ann, 4)             # 展示口径不变(年化)
    out.sr0_threshold = round(sr0_ann, 4)            # 展示口径不变(年化)
    out.dsr_probability = round(float(prob), 4)      # 概率=日频一致口径(本次修复点)
    return out


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam 近似的逆正态(足够用于零界计算, 精度 ~1e-9)。"""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0,1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


# ---------------------------------------------------------------------------
# 3. CSCV/PBO (条件闸门) —— 移植自已实证的 exp_a_pbo_donchian.py
# ---------------------------------------------------------------------------

def cscv_pbo(
    strategy_returns: pd.DataFrame,
    n_blocks: int = 16,
    n_perms: int = 1000,
    seed: int = 42,
) -> dict:
    """组合对称交叉验证。输入 S×T 收益矩阵(行=配置, 由调用方保证同轴)。

    返回 {pbo, lambda_median, n_configs, n_perms}。
    """
    X = strategy_returns.to_numpy(dtype=float)
    if X.ndim != 2 or X.shape[1] < 2:
        raise ValueError(
            f"PBO 范畴错误: 输入须为 T×N 收益矩阵且 N>=2 个配置(实际 shape={strategy_returns.shape}); "
            "单因子无参数族时不应调用本函数")
    T, N = X.shape
    # 修复(P0-6): 旧实现 blk_len = T // (2*n_blocks) 使每个 block 仅半长,
    # 仅 n_blocks*blk_len = T/2 天进入 blocks, 约半数样本被弃用。
    # 正确做法: 把全部可用天等分为 n_blocks 块, 每块参与"一半训练/一半测试"轮换。
    blk_len = T // n_blocks
    usable = n_blocks * blk_len
    X = X[(T - usable):]

    def _sharpe(m, axis):
        mu = m.mean(axis=axis)
        sd = m.std(axis=axis, ddof=1)
        sd = np.where(sd == 0, np.nan, sd)
        return mu / sd * np.sqrt(252)

    rng = np.random.default_rng(seed)
    blocks = [np.arange(b * blk_len, (b + 1) * blk_len) for b in range(n_blocks)]
    logits = []
    for p in range(n_perms):
        perm = rng.permutation(n_blocks) if p > 0 else np.arange(n_blocks)
        tr = np.concatenate([blocks[b] for b in perm[:n_blocks // 2]])
        te = np.concatenate([blocks[b] for b in perm[n_blocks // 2:]])
        sr_tr, sr_te = _sharpe(X[tr], 0), _sharpe(X[te], 0)
        rank_tr = pd.Series(sr_tr).rank(ascending=False).to_numpy()
        rank_te = pd.Series(sr_te).rank(ascending=False).to_numpy()
        star = int(np.argmin(rank_tr))
        omega = (N - rank_te[star] + 1) / (N + 1)
        logits.append(math.log(omega / (1 - omega)))
    logits_arr = np.asarray(logits)
    return {
        "pbo": round(float((logits_arr <= 0).mean()), 4),
        "lambda_median": round(float(np.median(logits_arr)), 3),
        "n_configs": int(N),
        "n_perms": int(n_perms),
        # 修复(P0-6)后可观测性: 实际进入 blocks 的样本占比(应为≈1.0)
        "frac_used": round(float(usable) / T, 4),
    }


# ---------------------------------------------------------------------------
# 组装: 全检入口
# ---------------------------------------------------------------------------

def _tri_state_verdict(gates: dict) -> str:
    """F1 修复: 三态 verdict。

    - 任一闸门硬挂(False) → "rejected"
    - 任一关键闸门证据不足("inconclusive", 如 DSR 未实测 SR 分布) → "inconclusive"
      (绝不能当作 passed, 否则出现 "DSR≈0 但 verdict=passed" 的自相矛盾)
    - 全闸实过 → "passed"
    """
    if any(g is False for g in gates.values()):
        return "rejected"
    if any(g == "inconclusive" for g in gates.values()):
        return "inconclusive"
    return "passed"


def full_check(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    n_trials: int,
    param_family_returns: Optional[pd.DataFrame] = None,
    n_segments: int = 5,
    dsr_pass: float = 0.95,
    wf_icir_pass: float = 0.3,
    worst_seg_z_pass: float = -1.96,
    pbo_max: float = 0.5,
    trials_icir_series: Optional[list] = None,
    horizon: int = 5,
    direction: int = 1,
) -> dict:
    """跑完整昂贵全检并给出建议判定(最终判定权在审查 Agent/人工)。

    trials_icir_series 仅供 ic_dsr_diagnostic 历史诊断；无论是否提供，
    都不能成为净策略 DSR 通过证据。正式检验在 statistical_validation
    使用完整候选集合与可复核净收益账本，因此本入口的 DSR 闸门保留条件不足。
    """
    wf = walk_forward_ic(factor, forward_returns, n_segments=n_segments,
                         horizon=horizon, direction=direction)

    # The parameter family is stored as raw formula IC, as is the main input.
    # Walk-forward HAC above already applies direction internally.
    ics = daily_rank_ic(factor, forward_returns) * direction
    dsr = deflated_sharpe(ics, n_trials=n_trials,
                          trials_icir_series=trials_icir_series)

    pbo_block = None
    if param_family_returns is not None:
        pbo_block = cscv_pbo(param_family_returns * direction)

    # E-11: 未实测 SR 分布时 dsr 闸门为 inconclusive(字符串三态), 不假装精确
    # ICIR-DSR is retained only as a legacy diagnostic, never net-strategy evidence.
    dsr_ok = "inconclusive"
    gates = {
        "wf_icir_ok": bool(wf.wf_icir >= wf_icir_pass) if wf.status == "computed" else "inconclusive",
        "worst_seg_ok": bool(wf.worst_seg_z > worst_seg_z_pass) if wf.worst_seg_z is not None else "inconclusive",
        "dsr_ok": dsr_ok,
    }
    if pbo_block is not None:
        gates["pbo_ok"] = "inconclusive"  # matrix identity/completeness not bound here

    verdict = _tri_state_verdict(gates)

    return {
        "walk_forward": {
            "seg_mean_rankic": wf.seg_mean_rankic,
            "wf_icir": wf.wf_icir,
            "worst_seg_rankic": wf.worst_seg_rankic,
            "worst_seg_z": wf.worst_seg_z,
            "segments": wf.segment_statistics,
            "status": wf.status,
            "method": "Newey-West HAC; lag >= label horizon - 1",
            "scope": "development time segments, not independent OOS or purged CV",
        },
        "dsr": {"probability": None, "sr_std_estimated": False,
                "n_trials": n_trials, "status": "inconclusive",
                "note": "需要净策略交易账本与完整 Sharpe 横截面；IC 诊断不参与正式裁决"},
        "ic_dsr_diagnostic": {
            "sr_annualized": dsr.sr_annualized,
            "sr0_threshold": dsr.sr0_threshold,
            "probability": dsr.dsr_probability,
            "n_trials": dsr.n_trials_used,
            "sr_std_source": dsr.sr_std_source,
            "sr_std_estimated": dsr.sr_std_estimated,
            "note": (
                "trials_sr_std=实测横截面 std(ICIR)*sqrt(252)"
                if dsr.sr_std_estimated
                else "trials_sr_std=保守默认0.5(未实测各次尝试SR分布), DSR闸门=inconclusive"
            ),
        },
        "pbo": pbo_block,
        "gates": gates,
        "thresholds": {
            "wf_icir_pass": wf_icir_pass,
            "worst_seg_z_pass": worst_seg_z_pass,
            "dsr_pass": dsr_pass,
            "pbo_max": pbo_max,
        },
        "suggest_verdict": verdict,
    }
