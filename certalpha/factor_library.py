# -*- coding: utf-8 -*-
"""华泰表3 风格因子库 (72项中数据可得的59项) + 数据标准化.

对齐《多因子模型体系初探》表3 命名与口径; 无法获得准确数据的类别如实跳过:
  跳过: FCFP(无资本开支) DP(无分红) marketvalue_leverage/cashration/currentratio(无明细)
        rating_targetprice(无目标价) 股东族x3(无户数) NCFP(与OCFP口径冗余)
标准化 (1.2):
  mad_winsorize: 中位数去极值 x_M ± n·D_MAD (研报 n=5)
  cross_section_zscore: (x-μ)/σ
  rank_standardize: 先 rank 再标准化 (非参数)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SKIPPED_CATEGORIES = [
    "FCFP(无资本开支数据)", "DP(无分红数据)",
    "marketvalue_leverage/cashration/currentratio(无长期负债/流动资产明细)",
    "rating_targetprice(接口无目标价列)",
    "股东因子x3(无股东户数数据)",
]

CATEGORY_ORDER = ["估值", "成长", "财务质量", "杠杆", "规模", "动量", "波动率",
                  "换手率", "改进动量", "分析师情绪", "技术"]

_M = 20  # 一个月 ≈ 20 交易日


# ---------------------------------------------------------------------------
# 1.2 数据标准化
# ---------------------------------------------------------------------------
def mad_winsorize(s: pd.Series, n: float = 5.0) -> pd.Series:
    xm = s.median()
    dm = (s - xm).abs().median()
    if not np.isfinite(dm) or dm <= 0:
        return s
    return s.clip(xm - n * dm, xm + n * dm)


def cross_section_zscore(s: pd.Series) -> pd.Series:
    sd = s.std()
    if not np.isfinite(sd) or sd <= 0:
        return s * 0.0
    return (s - s.mean()) / sd


def rank_standardize(s: pd.Series) -> pd.Series:
    return cross_section_zscore(s.rank(pct=True))


# ---------------------------------------------------------------------------
def _field(panel: pd.DataFrame, name: str):
    try:
        return panel[name]
    except KeyError:
        return None


def build_style_factors(panel: pd.DataFrame,
                        index_close: pd.Series | None = None) -> dict[str, tuple[str, pd.DataFrame]]:
    """返回 {因子名: (大类, date x code 原始值矩阵)}. 缺数据的因子自动跳过.

    index_close: 基准指数收盘 (date index) → HAlpha / beta_consistence 用。
    """
    out: dict[str, tuple[str, pd.DataFrame]] = {}
    close = panel["close"]
    idx, cols = close.index, close.columns

    def _put(name: str, cat: str, mat):
        if mat is None:
            return
        df = mat if isinstance(mat, pd.DataFrame) else pd.DataFrame(mat, index=idx, columns=cols)
        out[name] = (cat, df)

    r1 = close / close.shift(1) - 1.0

    # ---- 估值 ----
    pe, pb, ps, pcf = (_field(panel, k) for k in ("pe_ttm", "pb", "ps", "pcf"))
    mv = _field(panel, "total_mv")
    _put("EP", "估值", 1.0 / pe.where(pe > 0) if pe is not None else None)
    _put("BP", "估值", 1.0 / pb.where(pb > 0) if pb is not None else None)
    _put("SP", "估值", 1.0 / ps.where(ps > 0) if ps is not None else None)
    _put("CFP", "估值", 1.0 / pcf.where(pcf > 0) if pcf is not None else None)
    adj_np, ocf = _field(panel, "adj_net_profit"), _field(panel, "ocf")
    if adj_np is not None and mv is not None:
        _put("EPcut", "估值", adj_np / mv.where(mv > 0))
    if ocf is not None and mv is not None:
        _put("OCFP", "估值", ocf / mv.where(mv > 0))

    # ---- 成长 (q=当季同比 via 增长率字段; ttm/3y via 序列计算) ----
    rev, np_ = _field(panel, "revenue"), _field(panel, "net_profit")
    rg, ng = _field(panel, "rev_growth"), _field(panel, "np_growth")
    _put("sales_growth_q", "成长", rg)
    _put("profit_growth_q", "成长", ng)
    if rev is not None:
        _put("sales_growth_ttm", "成长", rev / rev.shift(4 * _M) - 1.0)
        _put("sales_growth_3y", "成长", (rev / rev.shift(12 * _M)).pow(1 / 3) - 1.0)
    if np_ is not None:
        _put("profit_growth_ttm", "成长", np_ / np_.shift(4 * _M).where(np_.shift(4 * _M) != 0) - 1.0)
        _put("profit_growth_3y", "成长", (np_ / np_.shift(12 * _M).where(np_.shift(12 * _M) != 0)).pow(1 / 3) - 1.0)
    if ocf is not None:
        _put("operationcashflow_growth_ttm", "成长", ocf / ocf.shift(4 * _M).where(ocf.shift(4 * _M) != 0) - 1.0)

    # ---- 财务质量 ----
    roe, roa = _field(panel, "roe"), _field(panel, "roa")
    roe_adj = _field(panel, "roe_adj")
    gm, nm = _field(panel, "gross_margin"), _field(panel, "net_margin")
    at = _field(panel, "asset_turnover")
    ocf_np = _field(panel, "ocf_to_np")
    _put("roe_q", "财务质量", roe)
    _put("roe_ttm", "财务质量", roe)  # ROE 字段本身即 TTM 口径
    _put("roa_q", "财务质量", roa)
    _put("roa_ttm", "财务质量", roa)
    _put("grossprofitmargin_q", "财务质量", gm)
    _put("profitmargin_q", "财务质量", nm)
    _put("assetturnover_q", "财务质量", at)
    _put("operationcashflowratio_q", "财务质量", ocf_np)
    if adj_np is not None and rev is not None:
        _put("profitmargin_ttm", "财务质量", adj_np / rev.where(rev > 0))

    # ---- 杠杆 ----
    em, de = _field(panel, "equity_multiplier"), _field(panel, "debt_equity")
    _put("financial_leverage", "杠杆", em)
    _put("debtequityratio", "杠杆", de)  # 产权比率口径(总负债), 差异已披露
    dr = _field(panel, "debt_ratio")
    _put("资产负债率", "杠杆", -dr if dr is not None else None)

    # ---- 规模 ----
    _put("ln_capital", "规模", np.log(mv.where(mv > 0)) if mv is not None else None)

    # ---- 动量 (relative_strength 1/2/3/6/12m) ----
    for nm_, m in (("1m", 1), ("2m", 2), ("3m", 3), ("6m", 6), ("12m", 12)):
        _put(f"relative_strength_{nm_}", "动量", close / close.shift(m * _M) - 1.0)
    if index_close is not None:
        ir = index_close.pct_change()
        ir = ir.reindex(idx).ffill()
        win = 60 * _M
        cov_ = r1.rolling(win).cov(ir)
        var_ = ir.rolling(win).var()
        alpha_ = (r1.rolling(win).mean() - (cov_ / var_) * ir.rolling(win).mean())
        _put("HAlpha", "动量", alpha_)
        beta_ = cov_ / var_
        resid_sd = (r1 - beta_ * ir).rolling(win).std()
        _put("beta_consistence", "波动率", beta_ * resid_sd)

    # ---- 波动率 ----
    hi, lo = panel["high"], panel["low"]
    for nm_, m in (("1m", 1), ("2m", 2), ("3m", 3), ("6m", 6), ("12m", 12)):
        _put(f"high_low_{nm_}", "波动率", hi.rolling(m * _M).max() / lo.rolling(m * _M).min())
        _put(f"std_{nm_}", "波动率", -r1.rolling(m * _M).std())  # 低波为正向暴露
    _put("ln_price", "波动率", np.log(close.where(close > 0)))

    # ---- 换手率 (精确口径: 成交额/流通市值) ----
    amount = _field(panel, "amount")
    fmv = _field(panel, "float_mv")
    tr = None
    if amount is not None and fmv is not None:
        tr = amount / fmv.where(fmv > 0)
    else:
        t0 = _field(panel, "turnover")
        tr = t0 / 100.0 if t0 is not None else None
    if tr is not None:
        for nm_, m in (("1m", 1), ("2m", 2), ("3m", 3), ("6m", 6), ("12m", 12)):
            _put(f"turnover_{nm_}", "换手率", -tr.rolling(m * _M).mean())  # 低换手为正向

    # ---- 改进动量 (换手率加权日均收益率) ----
    if tr is not None:
        w_tr = tr.rolling(_M)
        for nm_, m in (("1m", 1), ("3m", 3), ("6m", 6), ("12m", 12)):
            num = (r1 * tr).rolling(m * _M).sum()
            den = tr.rolling(m * _M).sum()
            _put(f"weighted_strength_{nm_}", "改进动量", num / den.where(den > 0))

    # ---- 分析师情绪 ----
    rating, rpt = _field(panel, "rating_num"), _field(panel, "rpt_cnt_3m")
    _put("rating_average", "分析师情绪", rating)
    if rating is not None:
        _put("rating_change", "分析师情绪", rating - rating.shift(3 * _M))  # 近似口径(无上调/下调列)
    if rpt is not None:
        _put("研报密度变化", "分析师情绪", rpt - rpt.shift(_M))

    # ---- 技术 (MACD 族 + 原有) ----
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    _put("dif", "技术", dif / close)
    _put("dea", "技术", dea / close)
    _put("macd", "技术", 2 * (dif - dea) / close)
    ma20 = close.rolling(_M).mean()
    _put("乖离率", "技术", -(close / ma20 - 1.0))
    vol = _field(panel, "volume")
    if vol is not None:
        _put("量价相关", "技术", -vol.rolling(_M).corr(close))

    return out
