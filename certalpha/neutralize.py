"""市值/流动性代理中性化 (P1-a) — 因子去规模暴露的评估协议预处理.

背景与诚实的边界
----------------
缓存只有**后复权(hfq)价**: hfq_close × 股本得到的"市值"会按每只股票的复权因子
扭曲, 跨截面不可比(茅台复权因子 ≈ 5×, 小盘股可能 20×)。因此**不用伪市值**,
改用**成交额流动性代理**: size_proxy = log(20日均成交额)。

理由:
  * 成交额是真实货币流(元), 不受复权影响, 跨源(EM/Sina)量级一致
  * 横截面上与规模高度相关(大盘股成交额大)——是规模的可用代理
  * 中性化的用途是**去除因子里的规模/流动性 beta**, 代理的秩相关足够

明确边界(写入证书):
  1. 这是规模/流动性代理, 不是真实市值——真实市值需未复权价或股本×现价
  2. **行业中性化未做**: 缓存无行业分类, 需外部行业映射(列为后续)
  3. ST 的 5% 涨跌停、首日无涨跌幅等微观结构均未建模
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_WINDOW = 20
MIN_VALID = 10                     # 单日有效股数下限(低于此日跳过)


def build_size_proxy(amount: pd.DataFrame, window: int = DEFAULT_WINDOW) -> pd.DataFrame:
    """size_proxy = log(20日均成交额)。返回 date×code 面板。

    amount 单位: 元(panel_loader 已归一)。0/负/NaN → NaN(取log前防护)。
    """
    amt = amount.replace(0, np.nan).clip(lower=1e-9)
    avg = amt.rolling(window).mean()
    proxy = np.log(avg)
    return proxy.replace([np.inf, -np.inf], np.nan)


def cross_sectional_neutralize(
    factor: pd.DataFrame,
    covariate: pd.DataFrame,
    min_valid: int = MIN_VALID,
) -> tuple[pd.DataFrame, dict]:
    """逐日截面 OLS 残差: factor ~ 1 + covariate。

    对每个交易日: 用当日有效截面拟合, 残差即"剔除规模/流动性暴露后的因子"。
    逐日独立(当日截面只用当日数据)→ 因果, 无前视, 可与 holdout 共存。

    Returns
    -------
    residual : 与 factor 同型的残差面板
    diag     : {n_days, mean_abs_beta, mean_r2, mean_n_valid}
    """
    if not factor.index.equals(covariate.index):
        raise ValueError("factor 与 covariate 日期轴未对齐")
    dates = factor.index
    cols = factor.columns
    X_full = factor.to_numpy(dtype=float)
    Z_full = covariate.reindex(index=dates, columns=cols).to_numpy(dtype=float)
    resid = np.full_like(X_full, np.nan)
    betas, r2s, n_valid = [], [], []
    for i in range(len(dates)):
        y = X_full[i]
        z = Z_full[i]
        m = ~(np.isnan(y) | np.isnan(z))
        if m.sum() < min_valid:
            continue
        X = np.column_stack([np.ones(int(m.sum())), z[m]])
        yy = y[m]
        beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
        r = yy - X @ beta
        resid[i, m] = r
        betas.append(float(abs(beta[1])))
        n_valid.append(int(m.sum()))
        ss_res = float(np.sum(r ** 2))
        ss_tot = float(np.sum((yy - yy.mean()) ** 2))
        r2s.append(1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0)
    diag = {
        "n_days": int(len(dates)),
        "days_neutralized": len(betas),
        "mean_abs_beta": round(float(np.mean(betas)), 4) if betas else 0.0,
        "mean_r2": round(float(np.mean(r2s)), 4) if r2s else 0.0,
        "mean_n_valid": round(float(np.mean(n_valid)), 1) if n_valid else 0,
        "covariate": "log_20d_amount(流动性代理, 非真实市值)",
        "note": "逐日OLS残差; 行业中性化未做(无行业映射数据)",
    }
    return pd.DataFrame(resid, index=dates, columns=cols), diag


# ---------------------------------------------------------------------------
# P1-b (字段语义 v1 用例9-12): 真实流通市值 + PIT 行业中性化
# 与上方 P1-a (成交额代理, orchestrator 现消费路径) 并存 — 代理路径保留兼容,
# 新路径为正式口径: size = log(float_mv) 真实流通市值 (不再用 20 日均额代理),
# 行业 = industry_pit 的 as-of ImplementDate 面板 (切换日 PIT 生效)。
# ---------------------------------------------------------------------------

MIN_INDUSTRY_N = 10        # 小行业内最少样本; 不足 → 当日不哑文化 (计入参考组)
COND_MAX = 1e8             # 设计矩阵条件数上限; 超限 fail-closed (用例12)


def build_size_mv(float_mv: pd.DataFrame) -> pd.DataFrame:
    """size = log(真实流通市值)。float_mv: date×code 面板, 单位元 (csmar TRD_Dalyr)。

    0/负/NaN → NaN (取 log 前防护)。这是**真实流通市值**, 不是成交额代理 —
    两者不可混名: 代理路径 diag.covariate 标注"流动性代理", 本路径标 float_mv。
    """
    mv = float_mv.astype("float64").where(float_mv > 0)
    out = np.log(mv)
    return out.replace([np.inf, -np.inf], np.nan)


def neutralize_with_industry(
    factor: pd.DataFrame,
    size_mv: pd.DataFrame,
    industry: pd.DataFrame,
    min_industry_n: int = MIN_INDUSTRY_N,
    cond_max: float = COND_MAX,
    min_valid: int = MIN_VALID,
) -> tuple[pd.DataFrame, dict]:
    """逐日截面 OLS: factor ~ 1 + log(float_mv) + 行业哑变量.

    冻结规则 (字段语义 v1 用例9-12 的实现口径, 变更须落台账):
      * 行业哑变量参考组 = 当日样本最多行业 (其余行业各一列, 共线列不加)。
      * 小行业 (n < min_industry_n): 当日不哑文化, 成员计入参考组,
        diag.small_industry_days 累计 (用例11, 显式诊断不静默)。
      * 缺市值: 该股当日剔出回归, 残差 NaN + diag.missing_mv_n 累计;
        当日全部缺市值 → 跳过该日并 degraded=True (用例10, 显式降级)。
      * 条件数 > cond_max → raise np.linalg.LinAlgError (用例12, fail-closed)。
      * 行业缺 (PIT 未覆盖): 该股当日只去规模 (无行业列), 计入 missing_industry_n。

    Returns (residual, diag)。diag 含 covariate="log(float_mv) 真实流通市值"、
    industry="PIT(asof ImplementDate)" 与 degraded 标记。
    """
    if not (factor.index.equals(size_mv.index) and factor.index.equals(industry.index)):
        raise ValueError("factor / size_mv / industry 日期轴未对齐")
    dates = factor.index
    cols = factor.columns
    X_f = factor.to_numpy(dtype=float)
    S = size_mv.reindex(index=dates, columns=cols).to_numpy(dtype=float)
    I = industry.reindex(index=dates, columns=cols).to_numpy(dtype=object)
    resid = np.full_like(X_f, np.nan)
    betas, r2s, n_valid = [], [], []
    small_ind_days = 0
    missing_mv = 0
    missing_ind = 0
    degraded_reasons: list[str] = []
    for i in range(len(dates)):
        y = X_f[i]
        s = S[i]
        ind = I[i]
        m = ~(np.isnan(y) | np.isnan(s))
        if m.sum() == 0:
            # 当日 size 全缺 → 显式降级跳过 (用例10)
            degraded_reasons.append(f"{dates[i].date()}:size_mv_all_missing")
            continue
        if m.sum() < min_valid:
            continue
        yv, sv = y[m], s[m]
        iv = np.array([x if x is not None and isinstance(x, str) else None
                       for x in ind[m]], dtype=object)
        has_ind = np.array([bool(x) for x in iv], dtype=bool)
        missing_ind += int((~has_ind).sum())
        # 行业计数 → 参考组与小行业过滤
        design_cols = [sv]                      # 第1协变量 = log(mv)
        if has_ind.any():
            uniq, counts = np.unique(iv[has_ind], return_counts=True)
            big = {u for u, c in zip(uniq, counts) if c >= min_industry_n}
            if len(uniq) > 1 and big:
                ref = max(big, key=lambda u: int((iv == u).sum()))
                others = sorted(big - {ref})
                if len(uniq) - len(big) > 0:
                    small_ind_days += 1         # 存在小行业 (用例11)
                for u in others:
                    design_cols.append((iv == u).astype(float))
            elif not big:
                small_ind_days += 1             # 全是小行业 → 只去规模
        else:
            missing_ind += 0
        Xd = np.column_stack([np.ones(int(m.sum()))] + design_cols)
        # 条件数检查 (用例12 fail-closed)
        svals = np.linalg.svd(Xd, compute_uv=False)
        cond = float(svals[0] / svals[-1]) if svals[-1] > 0 else np.inf
        if not np.isfinite(cond) or cond > cond_max:
            raise np.linalg.LinAlgError(
                f"设计矩阵条件数 {cond:.3e} > {cond_max:.0e} @ {dates[i].date()} — "
                f"共线 fail-closed (用例12): 检查行业哑变量与规模共线/重复列")
        beta, *_ = np.linalg.lstsq(Xd, yv, rcond=None)
        r = yv - Xd @ beta
        resid[i, m] = r
        betas.append(float(abs(beta[1])))
        n_valid.append(int(m.sum()))
        ss_res = float(np.sum(r ** 2))
        ss_tot = float(np.sum((yv - yv.mean()) ** 2))
        r2s.append(1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0)
        # 被剔出回归 = 因子有效但缺市值 (统计口径与残差 NaN 对齐)
        missing_mv += int((~np.isnan(y) & np.isnan(s)).sum())
    # 显式降级 (用例10): 任何缺市值剔除或整天跳过 → degraded 标记, 绝不静默
    degraded = bool(degraded_reasons) or missing_mv > 0
    diag = {
        "n_days": int(len(dates)),
        "days_neutralized": len(betas),
        "mean_abs_beta": round(float(np.mean(betas)), 4) if betas else 0.0,
        "mean_r2": round(float(np.mean(r2s)), 4) if r2s else 0.0,
        "mean_n_valid": round(float(np.mean(n_valid)), 1) if n_valid else 0,
        "covariate": "log(float_mv) 真实流通市值",
        "industry": "PIT(asof ImplementDate)",
        "small_industry_days": small_ind_days,
        "missing_mv_n": missing_mv,
        "missing_industry_n": missing_ind,
        "degraded": degraded,
        "degraded_reasons": degraded_reasons[:20],
        "note": "逐日OLS残差; 小行业并入参考组; 条件数超限 fail-closed",
    }
    return pd.DataFrame(resid, index=dates, columns=cols), diag


def winsorize(factor: pd.DataFrame, lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    """截面分位缩尾(去极值) — 修补: 显式 winsorize 步骤。

    对每个交易日的截面, 把低于 lower 分位、高于 upper 分位的值夹到分位边界。
    说明: 本项目因子表达式普遍 rank() 化(rank 天然抗极值), 故 winsorize 是
    可选显式步骤; 对未 rank 的原始量(如换手率、成交额比)仍有意义。
    """
    out = factor.copy()
    for d in factor.index:
        row = factor.loc[d].to_numpy(dtype=float)
        finite = row[~np.isnan(row)]
        if len(finite) < 5:
            continue
        lo, hi = np.quantile(finite, lower), np.quantile(finite, upper)
        out.loc[d] = np.clip(row, lo, hi)
    return out
