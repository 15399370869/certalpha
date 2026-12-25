"""字段语义 v1 — TTM / 单季还原 / 分类 TTL / PIT 规则的唯一实现口径.

地位
----
口径冻结源 = docs/field_semantics_v1.md (2026-10-06 用户裁定, 任何变更须版本化落台账).
本模块只做**纯计算与语义声明**, 不做 IO; 字段挂载/可生成事实源仍是 factor_contract
(DATA_SOURCE_FIELDS / generatable_fields), 本模块只回答"每个字段是什么、怎么算、
多久算旧、PIT 怎么取".

设计决策
--------
1. 纯函数: 单季还原/TTM/ROE_TTM 只依赖输入序列, 无全局状态、无文件读取 → 可被
   csmar_loader(接入)、测试(合成数据)、前端(展示) 三方共用同一实现。
2. 缺失显式: 净资产不足 4Q → 返回缺失 (冻结稿 §2), 禁止静默降级; 若未来需要
   期末净资产口径, 必须走显式标注的降级指标 (roettm_lying 结果带 degradated 标记)。
3. TTL 分类: 季报财务值 TTL = 法定披露截止日 + 15 天 (Q1/FY=4-30, H1=8-31,
   Q3=10-31, 各 +15); 分析师/评级类 90 自然日; 价量当日; 行业到正式切换日。
   evidence 层 (知识卡片/来源/字段映射) 90 天、文献豁免 = 台账 §5.1 裁定, 见
   evidence_ttl.CATEGORY_TTL, 与本模块的**数据字段 TTL** 分属两层, 不混用。

坑 (冻结稿 §7, 实现逐条防)
--------------------------
1. 年化近似不是 TTM (季节性偏误) — 本模块提供正式 TTM, 不提供年化近似。
2. 更正记录不能永久丢弃 — 修订取值由 csmar_loader 的版本链 as-of 实现 (本模块不筛)。
3. 比率禁止对历史比率滚动平均 — roe_ttm 只接受分子分母底层量。
4. as-of 键用披露日, 不用报告期末日 (本模块函数的时序输入即披露日维度)。
5. 缺失降级必须显式标注。
6. 单位/币种随字段携带, 跨单位混算拒绝 — FIELD_SEMANTICS 带 unit/currency。
7. held_back 字段"可读不可生成"是合同语义, 不是数据缺失。
"""
from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd

SEMANTICS_VERSION = "field-semantics-v1"

# ---------------------------------------------------------------------------
# 语义三分类 (冻结稿 §1)
#   stock: 时点存量, 不滚动求和, 取截至当日最近已披露值
#   flow : 区间流量, 单季还原后 4 季滚动 = TTM
#   ratio: 比率, 优先由底层 TTM 分子分母重算, 禁止对历史比率滚动平均
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 字段语义清单 (冻结稿 §5; 与能力合同实测清单一致)
# ttl_class: price_volume(当日) / mv(每日) / financial(法定截止+15) /
#            estimate(90d) / industry(至切换日) / none
# ---------------------------------------------------------------------------

FLOW = "flow"
STOCK = "stock"
RATIO = "ratio"
PRICE_VOLUME = "price_volume"
MV = "mv"
EVENT = "event"
INDUSTRY = "industry"

_TTL_PRICE = "price_volume"
_TTL_MV = "mv"
_TTL_FIN = "financial_statutory_15d"
_TTL_EST = "estimate_90d"
_TTL_IND = "industry_to_switch"
_TTL_NONE = "none"


def _f(sem: str, agg: str, ttl: str, note: str = "", unit: str = "CNY",
      currency: str = "CNY") -> dict:
    return {"value_semantics": sem, "aggregation": agg, "ttl_class": ttl,
            "note": note, "unit": unit, "currency": currency}


FIELD_SEMANTICS: dict[str, dict] = {
    # ---- csmar / static 共用价量 (当日) ----
    **{k: _f(PRICE_VOLUME, "point_in_time_daily", _TTL_PRICE, unit="raw")
       for k in ("open", "high", "low", "close", "volume", "amount")},
    # volume 单位=股, amount=元
    "volume": _f(PRICE_VOLUME, "point_in_time_daily", _TTL_PRICE, unit="share"),
    # ---- 市值 (每日) ----
    "total_mv": _f(MV, "point_in_time_daily", _TTL_MV, "总市值, 元"),
    "float_mv": _f(MV, "point_in_time_daily", _TTL_MV, "流通市值, 元"),
    # ---- flow 流量 (TTM) ----
    **{k: _f(FLOW, "single_quarter_then_ttm", _TTL_FIN, "单季还原后4季滚动=TTM")
       for k in ("revenue", "net_profit", "ocf", "op_cost", "income_tax",
                 "rd_exp", "capex")},
    # ---- stock 存量 (点值, as-of 最近已披露) ----
    **{k: _f(STOCK, "latest_disclosed", _TTL_FIN, "资产负债表时点存量, 不滚动")
       for k in ("total_assets", "total_liab", "equity", "equity_parent",
                 "minority_eq", "cash", "receiv", "inventory", "goodwill",
                 "intangible", "defer_tax_ast", "lease_liab", "long_loan",
                 "short_loan", "right_assets", "shares", "contract_liab")},
    # ---- ratio 派生 (分子分母各自 TTM/点值后相除) ----
    "roe": _f(RATIO, "net_profit_ttm / mean(equity_t, equity_t-4q)", _TTL_FIN,
              "冻结公式: NetProfit_TTM/((Equity_t+Equity_{t-4Q})/2); 任一缺失→缺失"),
    "roa": _f(RATIO, "consolidated_net_profit_ttm / mean(total_assets_t, total_assets_t-4q)",
              _TTL_FIN, "CSMAR按匹配报告期和披露版本计算；static/demo读取供应商原字段",
              unit="ratio", currency="none"),
    "adj_net_profit": _f(FLOW, "provider_reported", _TTL_FIN, "static/demo 供应商扣非净利润"),
    **{k: _f(RATIO, "provider_reported", _TTL_FIN, "static/demo 供应商原字段",
             unit="ratio", currency="none")
       for k in ("asset_turnover", "debt_equity", "equity_multiplier", "net_margin",
                 "np_growth", "ocf_to_np", "rev_growth", "roe_adj")},
    "cfps": _f(RATIO, "provider_reported", _TTL_FIN, "static/demo 供应商每股经营现金流",
               unit="CNY/share"),
    "debt_ratio": _f(RATIO, "total_liab / total_assets", _TTL_FIN),
    "gross_margin": _f(RATIO, "(revenue_ttm - op_cost_ttm) / revenue_ttm", _TTL_FIN),
    "bps": _f(RATIO, "equity_parent / shares", _TTL_FIN),
    "pb": _f(RATIO, "total_mv / equity_parent", _TTL_FIN, "市值端每日, 分母端财务TTL"),
    "pcf": _f(RATIO, "total_mv / ocf_ttm", _TTL_FIN),
    "pe_ttm": _f(RATIO, "total_mv / net_profit_ttm", _TTL_FIN),
    "pe_static": _f(RATIO, "total_mv / (上年EPS×股本)", _TTL_FIN,
                    "显式标注口径: 静态 PE 用上年 EPS"),
    "ps": _f(RATIO, "total_mv / revenue_ttm", _TTL_FIN),
    "peg": _f(RATIO, "pe_ttm / (growth×100)", _TTL_FIN),
    # ---- 事件类 (90 天档) ----
    "rating_num": _f(EVENT, "point_in_time", _TTL_EST, "评级家数, 90自然日档"),
    "rpt_cnt_3m": _f(EVENT, "rolling_3m_count", _TTL_EST, "研报计数, 90自然日档"),
    # ---- 行业 ----
    "industry": _f(INDUSTRY, "asof_implement_date", _TTL_IND,
                   "PIT: 按 ImplementDate as-of, 切换日之前用旧行业"),
}

# 合同保留此状态字段，当前没有已挂载但禁止编译的财务字段。
HELD_BACK_FIELDS: tuple[str, ...] = ()


def classify_field(field: str) -> str:
    """返回 value_semantics (stock/flow/ratio/price_volume/mv/event/industry);
    未登记字段 → KeyError (未登记=不允许静默入链, 坑5 同源)。"""
    if field not in FIELD_SEMANTICS:
        raise KeyError(
            f"字段 {field} 未在 field_semantics v1 登记 — 口径未冻结, 拒绝入链 "
            f"(先在 docs/field_semantics_v1.md 落口径再登记)")
    return FIELD_SEMANTICS[field]["value_semantics"]


# ---------------------------------------------------------------------------
# 单季还原 + TTM (冻结稿 §2 原式)
#   X_single(Q1)=YTD(Q1); Q2=YTD(H1)-YTD(Q1); Q3=YTD(9M)-YTD(H1); Q4=YTD(FY)-YTD(9M)
#   X_TTM(t) = Σ_{j=0..3} X_single(t-j)
# 输入约定: Series 以"报告期末日"为索引 (DatetimeIndex), 值为累计型 YTD。
# A 股报告期月份固定 3/6/9/12, 由 _quarter_of 推导季度。
# ---------------------------------------------------------------------------

_Q_OF_MONTH = {3: 1, 6: 2, 9: 3, 12: 4}


def _quarter_of(rp: pd.DatetimeIndex) -> "np.ndarray":
    """报告期 → 季度号 1..4 (np.ndarray, 避免 pandas Index .iloc 兼容问题)。"""
    q = np.array([_Q_OF_MONTH.get(int(m), 0) for m in rp.month], dtype=int)
    if (q == 0).any():
        bad = sorted(set(rp[q == 0].strftime("%Y-%m-%d")))
        raise ValueError(
            f"报告期月份必须为 3/6/9/12 (A股固定), 非法报告期: {bad[:5]}")
    return q


def single_quarter_from_ytd(ytd: pd.Series) -> pd.Series:
    """累计型 YTD → 单季值 (按报告期季度差分)。

    跨年安全: 每个财年内独立差分 (Q1 属新财年, 直接取 YTD(Q1))。
    缺季 (如缺 Q3 直接 FY) → 该年 Q4 无法还原 → NaN (显式缺失, 不猜)。
    """
    if ytd.empty:
        return ytd.astype("float64")
    s = ytd.sort_index()
    rp = pd.DatetimeIndex(s.index)
    q = _quarter_of(rp)
    yr = rp.year
    prev_yr, prev_q, prev_val = None, None, np.nan
    out = np.full(len(s), np.nan, dtype="float64")
    vals = s.to_numpy(dtype="float64")
    for i in range(len(s)):
        y, qi, v = int(yr[i]), int(q[i]), vals[i]
        if qi == 1 or y != prev_yr or (prev_q is not None and qi != prev_q + 1):
            # 财年首季 / 上年尾季之后 / 断季: Q1 直接取; 断季则本季不可差分 (除 Q1)
            out[i] = v if qi == 1 else np.nan
        else:
            out[i] = v - prev_val if np.isfinite(v) and np.isfinite(prev_val) \
                else np.nan
        prev_yr, prev_q, prev_val = y, qi, v
    return pd.Series(out, index=s.index, name=ytd.name)


def rolling_ttm(single: pd.Series, window: int = 4) -> pd.Series:
    """单季值 → TTM (window=4 季滚动和); 任一季缺失 → NaN (不满 4 季不冒充)。"""
    if single.empty:
        return single.astype("float64")
    s = single.sort_index()
    return s.rolling(window, min_periods=window).sum()


def ttm_from_ytd(ytd: pd.Series) -> pd.Series:
    """累计 YTD → TTM 一步到位 (单季还原 + 4 季滚动)。"""
    return rolling_ttm(single_quarter_from_ytd(ytd))


def roe_ttm(
    net_profit_ttm: pd.DataFrame,
    equity: pd.DataFrame,
    equity_annual_lag: pd.DataFrame,
    min_history: int = 0,
) -> pd.DataFrame:
    """ROE_TTM = NetProfit_TTM / ((Equity_t + Equity_{t-4Q}) / 2)  [冻结公式].

    三参均为 date×code 面板, 已是 as-of 披露日口径 (调用方保证不前视)。
    任一分母缺失或为 0 → NaN (显式缺失, 禁止静默换期末净资产, 坑5)。
    equity_annual_lag 由调用方按**报告期**回看 4 个季度构造 (非日历 shift),
    保证跨节假日不漂移。
    """
    den = (equity.astype("float64") + equity_annual_lag.astype("float64")) / 2.0
    num = net_profit_ttm.astype("float64")
    out = num.div(den.where(den != 0))
    if min_history:
        pass  # 预留: 历史长度诊断由调用方在 meta 记录
    return out.astype("float32")


# ---------------------------------------------------------------------------
# 分类 TTL (冻结稿 §4)
#   季报财务值: 持续到下一份财报法定披露截止日 + 15 天
#     Q1/FY 截止 4-30, H1 截止 8-31, Q3 截止 10-31 (各 +15 自然日)
#   分析师/评级/研报: 90 自然日 (89 valid / 90 warn / 91 expired)
#   价量: 当日; 市值: 每日; 行业: 至正式切换日
# ---------------------------------------------------------------------------

TTL_WARN_AT = 90            # estimate_90d: 90 天 → warn, 91 → expired
FIN_EXTRA_DAYS = 15         # 法定截止 + 15 天
_STATUTORY_DEADLINE = {1: (4, 30), 2: (8, 31), 3: (10, 31), 4: (4, 30)}


def financial_disclosure_deadline(report_period: pd.Timestamp) -> pd.Timestamp:
    """下一份财报法定披露截止日: 报告期季度 → 截止日 (Q4/FY 用次年 4-30)。"""
    q = int(_quarter_of(pd.DatetimeIndex([report_period]))[0])
    m, d = _STATUTORY_DEADLINE[q]
    year = int(report_period.year)
    if q == 4:
        year += 1
    return pd.Timestamp(year=year, month=m, day=d)


def financial_ttl(report_period: pd.Timestamp, as_of: pd.Timestamp) -> dict:
    """季报财务值在 as_of 日的新鲜度。返回:
    {"staleness_days", "expire_at", "state": valid|warn|expired}。"""
    deadline = financial_disclosure_deadline(report_period)
    expire_at = deadline + pd.Timedelta(days=FIN_EXTRA_DAYS)
    age = (pd.Timestamp(as_of) - pd.Timestamp(report_period)).days
    if as_of < deadline:
        state = "valid"          # 尚在法定披露窗内, 本份即最新
    elif as_of < expire_at:
        state = "warn"           # 过法定截止但未超 +15 → 可能未更新
    else:
        state = "expired"        # 超截止+15 → 过期 (提示, 不删数据)
    return {"staleness_days": int(age), "expire_at": expire_at.date().isoformat(),
            "state": state, "deadline": deadline.date().isoformat()}


def estimate_ttl(announced_at: pd.Timestamp, as_of: pd.Timestamp) -> dict:
    """分析师预测/评级/研报计数 90 自然日档: 89 valid / 90 warn / 91 expired。"""
    age = (pd.Timestamp(as_of) - pd.Timestamp(announced_at)).days
    state = "valid" if age < TTL_WARN_AT else (
        "warn" if age == TTL_WARN_AT else "expired")
    return {"staleness_days": int(age), "state": state}


def ttl_for(field: str, as_of: pd.Timestamp,
            *, report_period: pd.Timestamp | None = None,
            announced_at: pd.Timestamp | None = None) -> dict:
    """统一 TTL 入口: 按字段 ttl_class 分派。未登记字段 KeyError。"""
    cls = FIELD_SEMANTICS[field]["ttl_class"]
    if cls == _TTL_FIN:
        if report_period is None:
            raise ValueError(f"{field} 属财务字段, TTL 判定须传 report_period")
        return financial_ttl(report_period, as_of)
    if cls == _TTL_EST:
        if announced_at is None:
            raise ValueError(f"{field} 属分析师类, TTL 判定须传 announced_at")
        return estimate_ttl(announced_at, as_of)
    if cls in (_TTL_PRICE, _TTL_MV):
        age = (pd.Timestamp(as_of) - pd.Timestamp(as_of.normalize())).days
        return {"staleness_days": age, "state": "valid" if age == 0 else "expired"}
    if cls == _TTL_IND:
        return {"staleness_days": None, "state": "valid",
                "note": "行业持续到正式切换日, 切换日 PIT 生效"}
    return {"staleness_days": None, "state": "valid", "note": f"ttl_class={cls}"}


def semantics_export() -> dict:
    """给 factor_contract / 前端的展示导出 (带版本号, 结构可 JSON 序列化)。"""
    return {"version": SEMANTICS_VERSION,
            "fields": {k: dict(v) for k, v in sorted(FIELD_SEMANTICS.items())},
            "held_back_fields": list(HELD_BACK_FIELDS),
            "ttl_rules": {
                "financial_statutory_15d": "法定截止(Q1/FY=4-30,H1=8-31,Q3=10-31)+15天",
                "estimate_90d": "89 valid / 90 warn / 91 expired",
                "price_volume": "当日", "mv": "每日", "industry_to_switch": "至切换日",
                "evidence_layer": "证据对象90天/文献豁免 → evidence_ttl.CATEGORY_TTL (台账§5.1)",
            }}
