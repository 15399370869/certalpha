# -*- coding: utf-8 -*-
"""多因子合成回测引擎 — PIT per-rebalance 信号合成与 Forward OOS 检测。

设计原则
--------
- PIT 铁律: 每个调仓日期独立装载 PIT 面板并重新计算因子值，绝不用全样本
  预计算面板。
- T+1 结算: T 日收盘后 (after_close) 形成信号，T+1 开盘填单，收益从 T+1
  开盘起算 (next_open)。
- 因子值缓存: Parquet 列式存储，key=(factor_id, rebalance_date, stock_code);
  可任意重放幂等续算。
- 仅等权 Z-score 加权与用户自定义权重，第一版不做优化器。
- 不修改现有 prescreen / process / forward pipeline 文件。

接口
----
- MultifactorSpec: 多因子组合参数
- per_rebalance_pit_loader(rebalance_date, fields, universe, horizon) → panel
- factor_values_cache_manage(root) → 缓存读写上下文
- synth_backtest(spec, pit_loader, cache_mgr) → Dict (训练段绩效)
- oos_replay(spec, pit_loader, cache_mgr, oos_start) → Dict (OOS 段绩效)
"""

from __future__ import annotations

import hashlib
import json
import os
from uuid import uuid4
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from .multifactor_contract import FlatSignal, direction_of, require_spread, validate_factors
from .panel_loader import build_fwd_returns


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------

PIT_ASOF_RULE = "after_close"  # 信号日收盘后确定状态
PIT_ADJUSTMENT = "csmar_total_return"
LABEL_TIMING = "next_open"       # T+1 开盘成交 → T+h 收盘平仓
UNIVERSE = "zz1000"
PIT_FIELDS = frozenset({
    "close", "open", "high", "low", "volume", "amount",
    "adjustment_factor", "universe_member", "is_listed", "is_delisted",
    "listing_date", "is_suspended", "is_st", "has_market_row",
    "is_one_price_limit_up", "is_one_price_limit_down", "limit_status_known",
    "is_tradable", "total_mv", "float_mv",
})


@dataclass
class MultifactorSpec:
    """多因子组合规格。"""
    factors: list[dict]  # [{"factor_id":str, "expression":str, "direction":±1, "weight":float}]
    universe: str = UNIVERSE
    asof_rule: str = PIT_ASOF_RULE
    adjustment: str = PIT_ADJUSTMENT
    label_horizon: int = 5     # 持有期交易日数
    label_timing: str = LABEL_TIMING
    top_n: int = 30            # 选股数量
    capital_cny: float = 1_000_000  # 初始资本
    cost_model: bool = True
    cost_base_bps: float = 1.5
    cost_spread_bps: float = 3.0
    cost_commission_bps: float = 2.5
    cost_stamp_bps: float = 5.0
    tradability_filter: bool = True   # 信号日剔除涨停/停牌
    liquidity_filter: bool = False
    min_amount: float = 0.0
    holdout_start: Optional[str] = None  # 封存起点，None=不使用 holdout 分裂
    min_eval_dates: int = 20
    warmup_dates: int = 5                # 每个因子跳过前 N 个 rebalance 日期
    # 月频合同绑定 (Codex 2026-11-10)
    allow_empty_periods: bool = False    # 是否允许空仓期 (默认不允许)
    turnover_cap: Optional[float] = None # 换手率上限, None=不检查
    # ── 无 cost_contract_bound 布尔开关 ──
    # Codex 2026-11-10 裁决: 任何布尔开关都不能绕过合同守卫。
    # 正式/OOS 结果必须无条件 BLOCKED, 直到存在可独立验证的
    # 执行/成本/时点合同与来源映射并校验身份。
    # 隔离 synthetic 计算可在非 OOS 测试路径运行, 但必须标注 SYNTHETIC
    # 且禁止冒充 OOS/正式委托。

    def __post_init__(self):
        if not self.factors:
            raise ValueError("factors 不能为空")
        if type(self.label_horizon) is not int or self.label_horizon < 1:
            raise ValueError("label_horizon 必须为正整数")
        validate_factors(self.factors, require_id=True)
        self.factors = [dict(f, direction=direction_of(f), weight=float(f.get("weight", 1)))
                        for f in self.factors]


# ---------------------------------------------------------------------------
# PIT per-rebalance 数据装载
# ---------------------------------------------------------------------------

def per_rebalance_pit_loader(
    rebalance_date: str,
    universe: str = UNIVERSE,
    fields: Iterable[str] = PIT_FIELDS,
    horizon: int = 5,
    asof_rule: str = PIT_ASOF_RULE,
    adjustment: str = PIT_ADJUSTMENT,
) -> dict:
    """按 rebalance_date 调用 PIT get_panel，返回单日信号面板。

    窗口为 [rebalance_date - (max_lookback, horizon*2), rebalance_date+horizon]，
    以保证因子滚动窗够用且标签可到期。

    重要:
        - "panel" 已截断至 <= rebalance_date，不含任何未来行 → 因子计算时零未来污染。
        - "close" / "open_" 为完整（含尾部）DataFrame，供标签构造独立使用，不参与因子编译。

    返回:
        dict {
            "panel": pd.DataFrame(MultiIndex field, code),  # ≤ rebalance_date 截断
            "close": pd.DataFrame,  # 含尾部（标签用）
            "open_": pd.DataFrame,  # 含尾部（标签用）
            "universe_mask": pd.Series (index=code),
            "n_dates": int,
            "codes": list[str],
            "rebalance_date": str,
            "pit_query_hash": str,
            "signal_date_exists": bool,  # rebalance_date 在 panel 中是否精确存在
        }
    """
    from .pit_data import get_panel

    rb = pd.Timestamp(rebalance_date)
    lookback = 380  # 覆盖 ~18 个月行情，足够大部分因子滚动窗
    start = rb - pd.Timedelta(days=lookback)
    end = rb + pd.Timedelta(days=horizon * 2) + pd.Timedelta(days=5)

    # 本日 asof 前 PIT 快照
    pit = get_panel(
        fields=fields,
        universe=universe,
        start=str(start.date()),
        end=str(end.date()),
        asof_rule=asof_rule,
        adjustment=adjustment,
    )

    panel = pit.data
    close = pit.field("close")
    open_ = pit.field("open")
    universe_mask = pit.field("universe_member")

    # 校验: rebalance_date 必须在 panel 日期内
    if rb not in close.index:
        # 尝试附近匹配（仅回退到 <= rb）
        nearest = close.index[close.index <= rb]
        if len(nearest):
            rb_in_panel = str(nearest[-1].date())
            signal_date_exists = False
        else:
            raise ValueError(f"rebalance_date {rebalance_date} 不在 panel 日期范围内")
    else:
        rb_in_panel = rebalance_date
        signal_date_exists = True

    # 以 rb 为 asof 的最新日 universe
    universe_mask_t: pd.Series
    if rb_in_panel in universe_mask.index:
        universe_mask_t = universe_mask.loc[rb_in_panel]
    else:
        universe_mask_t = universe_mask.iloc[-1]

    # --- 未来污染守卫: 因子面板截断至 <= rb ---
    rb_ts = pd.Timestamp(rb_in_panel)
    signal_panel = panel[panel.index <= rb_ts]

    # 证据绑定: 含尾部的 tradability 字段 (不截断)
    codes_out = [str(c).zfill(6) for c in close.columns]
    tradability_evidence = _extract_tradability_evidence(
        panel, close.index.tolist(), codes_out,
    )

    return {
        "panel": signal_panel,           # 仅含 ≤rb 行 — 因子编译零未来污染
        "close": close,                   # 完整尾部 — 标签构造
        "open_": open_,                   # 完整尾部 — 标签构造
        "universe_mask": universe_mask_t,
        "n_dates": len(signal_panel.index),
        "full_n_dates": len(panel.index),
        "codes": codes_out,
        "rebalance_date": rb_in_panel,
        "signal_date_exists": signal_date_exists,
        "pit_query_hash": pit.metadata.get("query_hash", ""),
        "tradability_evidence": tradability_evidence,
    }


def _load_rebalance_dates(rebalance_csv: str | Path) -> list[str]:
    """从 CSV 读取调仓日期序列。"""
    df = pd.read_csv(rebalance_csv)
    col = [c for c in df.columns if c.lower() in ("date", "rebalance_date")][0]
    return [str(d).strip() for d in df[col]]


# ---------------------------------------------------------------------------
# 因子值缓存管理 (Parquet 列式存储)
# ---------------------------------------------------------------------------

def _input_fingerprint(panel, query=""):
    """A data revision can leave the supplier manifest and PIT query ID unchanged."""
    from . import orchestrator
    key = hashlib.sha256(str(query).encode())
    for file in (__file__, orchestrator.__file__):
        key.update(Path(file).read_bytes())
    key.update(pd.__version__.encode())
    key.update(str(list(zip(panel.columns, panel.dtypes))).encode())
    key.update(pd.util.hash_pandas_object(panel, index=True).values.tobytes())
    return key.hexdigest()


class FactorValueCache:
    """Parquet 列式缓存: key=(factor_id, rebalance_date, expr_fingerprint), value=stock-score Series。

    目录结构:
        multifactor_cache/
            factor_id_1/
                2024-01-31__exprSHA1.parquet   # index=stock_code, col=value
                2024-02-29__exprSHA1.parquet
            factor_id_2/
                ...

    指纹校验:
        - 缓存路径包含表达式 SHA1 摘要，确保同一 factor_id 表达式修改后不会命中旧缓存。
        - 调用方可传入 pit_query_hash 作为额外域；传入时也编码到文件名。
        - 幂等特性: compute_if_missing 核验磁盘已存在项，不重复计算。
    """

    def __init__(self, root: str | Path):
        self.root = Path(root) / 'raw-v2'
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _expr_fingerprint(expression: str) -> str:
        return hashlib.sha1(expression.encode("utf-8")).hexdigest()[:12]

    def _factor_dir(self, factor_id: str) -> Path:
        if Path(factor_id).name != factor_id or factor_id in ("", ".", ".."):
            raise ValueError("因子编号不能是路径")
        d = self.root / factor_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _parquet_path(self, factor_id: str, date_str: str,
                      expression: str = "",
                      pit_query_hash: str = "") -> Path:
        """带指纹的缓存路径。"""
        fingerprint = self._expr_fingerprint(expression) if expression else ""
        suffix = ""
        if fingerprint:
            suffix = f"__{fingerprint}"
        if pit_query_hash:
            suffix += f"__q{hashlib.sha256(pit_query_hash.encode()).hexdigest()}"
        return self._factor_dir(factor_id) / f"{date_str}{suffix}.parquet"

    def exists(self, factor_id: str, date_str: str,
               expression: str = "",
               pit_query_hash: str = "") -> bool:
        return self._parquet_path(factor_id, date_str, expression, pit_query_hash).is_file()

    def load(self, factor_id: str, date_str: str,
             expression: str = "",
             pit_query_hash: str = "") -> pd.Series:
        path = self._parquet_path(factor_id, date_str, expression, pit_query_hash)
        if not path.is_file():
            raise FileNotFoundError(f"缓存无因子 {factor_id} @ {date_str}: {path}")
        df = pd.read_parquet(path)
        return df.iloc[:, 0].rename(factor_id)

    def save(self, factor_id: str, date_str: str, values: pd.Series,
             expression: str = "",
             pit_query_hash: str = ""):
        path = self._parquet_path(factor_id, date_str, expression, pit_query_hash)
        # 写临时文件后原子替换
        tmp = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            values.to_frame("value").to_parquet(tmp, compression="zstd")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def list_cached(self, factor_id: str) -> list[str]:
        d = self._factor_dir(factor_id)
        dates = []
        for f in sorted(d.glob("*.parquet")):
            if f.stem != f.name:   # 排除 .tmp 残留
                dates.append(f.stem)
        return dates


# ---------------------------------------------------------------------------
# 单日因子计算
# ---------------------------------------------------------------------------

def compute_factor_on_panel(
    panel: pd.DataFrame,
    expression: str,
    asof_date: str,
) -> pd.Series:
    """在面板上编译并计算因子，返回 asof_date 日截面 Series(index=stock_code)。

    使用 orchestrator.compile_expression 在给定 panel 上做完整 AST 编译计算。
    调用方必须确保 panel 只包含 <= asof_date 的行（已截断未来数据），
    本函数不再做 any <=rb 回退，因未来行已不可见。
    如果 asof_date 严格不在截断后 panel 中，视为数据不完整 → 返回空 Series。
    """
    from .orchestrator import compile_expression
    from .spec import FactorSpec

    spec = FactorSpec(
        factor_id="_multifactor_tmp_",
        hypothesis="Multifactor synthetic",
        economic_rationale="Multi-factor signal composition",
        expression=expression,
    )
    factor_fn = compile_expression(spec, panel)

    # 编译结果可能包含 NaN 填充的尾部 — 调用 fn 基于截断 panel 计算
    result = factor_fn(panel)

    # 严格定位 asof_date: 不存在时不回退（未来污染守卫）
    rb = pd.Timestamp(asof_date)
    try:
        row = result.loc[rb]
    except KeyError:
        return pd.Series(dtype=float, name=None)

    return row.rename(None)


def compute_single_factor(
    cache: FactorValueCache,
    panel: pd.DataFrame,
    factor_id: str,
    expression: str,
    direction: int,
    rebalance_date: str,
) -> pd.Series:
    """计算单因子在 rebalance_date 日的值，优先从缓存读取。"""
    version = _input_fingerprint(panel)
    if cache.exists(factor_id, rebalance_date, expression=expression, pit_query_hash=version):
        raw = cache.load(factor_id, rebalance_date, expression=expression, pit_query_hash=version)
    else:
        raw = compute_factor_on_panel(panel, expression, rebalance_date)
        raw = raw.replace([np.inf, -np.inf], np.nan)
        cache.save(factor_id, rebalance_date, raw, expression=expression, pit_query_hash=version)
    return raw * direction_of({"direction": direction})


# ---------------------------------------------------------------------------
# 信号合成 (per-rebalance)
# ---------------------------------------------------------------------------

def _zscore_normalize(values: pd.Series) -> pd.Series:
    """截面 z-score (rank→pct→z, NaNs 保持不变)。"""
    finite = values.dropna()
    if len(finite) < 3:
        return values.copy()
    ranks = finite.rank(method="average", pct=True)
    std = ranks.std(ddof=0)
    if std < 1e-10:
        return values.copy()
    z = (ranks - ranks.mean()) / std
    # 截尾到 [-3, 3]
    z = z.clip(-3.0, 3.0)
    result = values.copy()
    result.loc[finite.index] = z
    return result


def _eligible_mask(
    universe_mask: pd.Series,
    close_t: pd.Series,
    **kwargs,
) -> pd.Series:
    """构建 rebalance_date 的可交易池掩码。

    默认条件是:
      - universe_member=True
      - close > 0 (有行情)
      - is_tradable=True (包含停牌/涨跌停/退市/ST 过滤)
      - is_listed=True, is_delisted=False

    返回 mask Series[bool] (index=code)。
    """
    mask = pd.Series(True, index=universe_mask.index)

    # 基础条件: universe 成分
    mask &= universe_mask.fillna(False)

    # 如果存有面板中的 is_tradable 等字段，从 kwargs 读入
    # kwargs 预期从 panel 获取
    for field, default in [
        ("is_listed", True),
        ("is_delisted", False),
        ("is_suspended", False),
        ("is_st", False),
    ]:
        if field in kwargs:
            col = kwargs[field]
            if isinstance(col, pd.Series):
                if default:
                    mask &= col.fillna(False)
                else:
                    mask &= ~col.fillna(False)

    # 停牌 (close 为 NaN)
    mask &= close_t.fillna(0) > 0

    return mask


def ranked_composite(values, weights, member):
    """Weighted percent ranks among members. Require every component."""
    weights = np.asarray(weights, dtype=float)
    if len(values) != len(weights) or not len(weights) or not np.isfinite(weights).all() or (weights <= 0).any() or not np.isfinite(weights.sum()):
        raise ValueError("invalid factor weights")
    ranks = [v.reindex(member.index).where(member).replace([np.inf, -np.inf], np.nan).rank(pct=True) * 2 - 1 for v in values]
    return sum(r * w for r, w in zip(ranks, weights / weights.sum()))


def _filter_stocks(
    z_scores: pd.Series,
    mask: pd.Series,
    top_n: int,
    direction: int = 1,
) -> pd.Series:
    """按 z-score 排序选 top N 信号。

    Args:
        z_scores: 综合 z-score Series (index=code)
        mask: 可交易池 boolean Series
        top_n: 选股数
        direction: 1=做多 (取最大 z), -1=做空 (取最小 z) —— 暂时只支持做多

    Returns:
        weight Series (仅含入选股)
    """
    eligible = z_scores[mask].dropna()
    if len(eligible) == 0:
        return pd.Series(dtype=float)

    require_spread(eligible)
    # 等权
    sorted_idx = eligible.sort_index().sort_values(ascending=False, kind="stable").index[:top_n]
    weights = pd.Series(1.0 / len(sorted_idx), index=sorted_idx)
    return weights


# ---------------------------------------------------------------------------
# Forward 收益标签构造 (per-rebalance)
# ---------------------------------------------------------------------------

def build_forward_returns(
    close: pd.DataFrame,  # 含足够尾部日期的 close 面板
    open_: pd.DataFrame,
    horizon: int = 5,
    asof_date: str = "",
) -> pd.Series:
    """信号日 T 收盘后决策，T+1 开盘进入，T+h 收盘退出。"""
    rb = pd.Timestamp(asof_date)
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("label_horizon 必须为正整数")
    if rb not in close.index or close.index.get_loc(rb) + horizon >= len(close):
        return pd.Series(dtype=float)
    fwd = build_fwd_returns(close, horizon, open_=open_.replace(0, np.nan), timing=LABEL_TIMING)
    return fwd.loc[rb].replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# Cost 模型
# ---------------------------------------------------------------------------

def build_cost(
    amount_t: pd.Series,
    horizon: int = 5,
    base_bps: float = 1.5,
    spread_bps: float = 3.0,
    commission_bps: float = 2.5,
    stamp_bps: float = 5.0,
) -> pd.Series:
    """构建 rebalance_date 的 round-trip 成本 Series。

    沿用 certalpha.cost 逻辑，单次 round-trip 后持有 horizon 日，期间不再调仓。

    Note: amount_t 中缺失（NaN）的值在调用侧必须视为不可交易，
    调用侧 _period_return 不会 fillna(0)，而会标记 data_error。
    """
    if not len(amount_t):
        return pd.Series(dtype=float)

    base = base_bps / 1e4
    spread = spread_bps / 1e4
    commission = commission_bps / 1e4
    stamp = stamp_bps / 1e4

    lo = amount_t.min()
    hi = amount_t.max()
    rng = hi - lo if hi > lo else np.nan
    if np.isnan(rng) or rng == 0:
        spread_side = pd.Series(base, index=amount_t.index)
    else:
        norm = (amount_t - lo) / rng
        spread_side = base + spread * (1.0 - norm)

    round_trip = 2.0 * (spread_side + commission) + stamp
    # amount_t 原始 NaN 会传播到 round_trip — 调用侧使用前不能 fillna
    return round_trip


# ---------------------------------------------------------------------------
# T+1 入场 / T+h 退出可交易性验证
# ---------------------------------------------------------------------------

def _extract_tradability_evidence(
    full_panel: pd.DataFrame,
    target_dates: list[pd.Timestamp],
    codes: list[str],
) -> dict:
    """从完整 (未截断) panel 中提取证据绑定的 tradability 字段.

    返回每个证据字段在指定日期上的截面 Series (index=codes).

    Returns:
        dict: {"is_tradable": pd.DataFrame, ...}  date × code
             字段在 full_panel 中不存在 → 值为 None.
    """
    fields_present = set(full_panel.columns.get_level_values(0))
    out = {}
    for fld in ("is_tradable", "is_one_price_limit_down", "is_one_price_limit_up", "limit_status_known"):
        if fld not in fields_present:
            out[fld] = None
            continue
        col = full_panel[fld]  # date × code
        # 过滤只保留 target_dates 范围内的行
        keep_dates = [d for d in target_dates if d in col.index]
        if keep_dates:
            out[fld] = col.loc[keep_dates].reindex(columns=codes)
        else:
            out[fld] = None
    return out

def _validate_entry_exit_tradability(
    codes: list[str],
    close: pd.DataFrame,
    open_: pd.DataFrame,
    rb_ts: pd.Timestamp,
    horizon: int,
    *,
    entry_tradable: pd.Series | None = None,
    exit_tradable: pd.Series | None = None,
    entry_limit_down: pd.Series | None = None,
    exit_limit_up: pd.Series | None = None,
    exit_limit_down: pd.Series | None = None,
    entry_limit_status_known: pd.Series | None = None,
    exit_limit_status_known: pd.Series | None = None,
) -> dict:
    """验证 T+1 入场日和 T+h 退出日的可交易性。

    T 日 after_close 出信号 → T+1 开盘填单 → T+h 收盘平仓。

    证据绑定铁律（2026-11-10 Codex 裁决）:
        - 入场/退出可交易性必须来自**独立于截断面板**的、证据绑定的成交时点输入.
        - 缺字段 → BLOCKED (不静默默认为 True).
        - 缺日期 → BLOCKED.
        - UNKNOWN (NaN) → BLOCKED (等价于缺字段).
        - limit_status_known=False → BLOCKED (涨跌停状态未知, 无法验证可交易性).
        - 入场以开盘价可成交: 区分"买入涨停不可填单" (entry_limit_down) 与停牌冻结;
        - 退出以收盘价成交: 区分"卖出跌停不可平仓" (exit_limit_up; exit_limit_down).
        - 整日不可交易状态 (is_tradable=False) 不得冒充 T+1 开盘可成交.

    参数:
        entries_*: 对应 **T+1 入场日** 的截面 Series, index=codes, dtype=bool.
        exits_*:   对应 **T+h 退出日** 的截面 Series.
        传入 None → 该证据缺失 → BLOCKED.

    Returns:
        dict {"ok": bool, "entry_blocked": list[str], "exit_blocked": list[str],
              "entry_idx": int|None, "exit_idx": int|None, "error": str|None}
    """
    codes_arr = np.array(codes)
    try:
        idx = close.index.get_loc(rb_ts)
    except KeyError:
        return {"ok": False, "error": f"rebalance_date {rb_ts.date()} not in close index"}

    # T+1 入场日索引
    entry_idx = idx + 1
    if entry_idx >= len(close):
        return {"ok": False, "error": f"no T+1 entry day data (idx={entry_idx} >= {len(close)})"}

    # T+h 退出日索引
    exit_idx = idx + horizon
    if exit_idx >= len(close):
        return {"ok": False, "error": f"no T+{horizon} exit day data (idx={exit_idx} >= {len(close)})"}

    entry_date = close.index[entry_idx]
    exit_date = close.index[exit_idx]

    # --- 入场检查: 开盘有效 + 证据绑定 tradability ---

    # 开盘价检查
    entry_open_s = open_.iloc[entry_idx].reindex(codes_arr).fillna(0)
    entry_bad_open = set(codes_arr[entry_open_s <= 0].tolist())

    # 证据绑定: entry_tradable 必须提供且有效
    if entry_tradable is None:
        return {
            "ok": False, "error":
            f"TRADABILITY_EVIDENCE_MISSING: entry_tradable not provided for {str(entry_date.date())}. "
            f"ALL codes BLOCKED because tradability evidence is required per Codex ruling.",
            "entry_idx": int(entry_idx), "exit_idx": int(exit_idx),
        }
    entry_et = entry_tradable.reindex(codes_arr)
    if entry_et.isna().any():
        # NaN codes → 证据不足, 整期 BLOCKED
        na_codes = entry_et.index[entry_et.isna()].tolist()[:5]
        return {
            "ok": False, "error":
            f"TRADABILITY_EVIDENCE_UNKNOWN: entry_tradable has NaN for {len(na_codes)} stocks "
            f"(e.g. {na_codes}) at {str(entry_date.date())}. UNKNOWN tradability = BLOCKED.",
            "entry_idx": int(entry_idx), "exit_idx": int(exit_idx),
        }
    entry_bad_tradable = codes_arr[~entry_et.values].tolist()

    # limit_status_known: 入场日涨跌停状态必须已知
    # None → 证据完全缺失 (字段未提取到或日期不存在) → BLOCKED
    if entry_limit_status_known is None:
        return {
            "ok": False, "error":
            f"LIMIT_STATUS_UNKNOWN: entry_limit_status_known evidence MISSING "
            f"for {str(entry_date.date())}. "
            f"Limit status is unknown so tradability cannot be verified. "
            f"BLOCKED per Codex ruling.",
            "entry_idx": int(entry_idx), "exit_idx": int(exit_idx),
        }
    e_lsk = entry_limit_status_known.reindex(codes_arr).fillna(False)
    if e_lsk.isna().any():
        return {
            "ok": False, "error":
            f"LIMIT_STATUS_UNKNOWN: entry_limit_status_known has NaN at {str(entry_date.date())}. "
            f"UNKNOWN = BLOCKED.",
            "entry_idx": int(entry_idx), "exit_idx": int(exit_idx),
        }
    entry_bad_lsk = set(codes_arr[~e_lsk.values].tolist())
    if entry_bad_lsk:
            return {
                "ok": False, "error":
                f"LIMIT_STATUS_UNKNOWN: {len(entry_bad_lsk)} codes have limit_status_known=False "
                f"at entry {str(entry_date.date())}. Cannot verify tradability without limit status. "
                f"BLOCKED per Codex ruling.",
                "entry_idx": int(entry_idx), "exit_idx": int(exit_idx),
            }

    # 买入涨停 (entry_limit_down): T+1 开盘封涨停 → 不可买入填单
    entry_bad_limits: set = set()
    if entry_limit_down is not None:
        eld = entry_limit_down.reindex(codes_arr).fillna(False)
        if eld.isna().any():
            na_codes = eld.index[eld.isna()].tolist()[:5]
            return {
                "ok": False, "error":
                f"TRADABILITY_EVIDENCE_UNKNOWN: entry_limit_down has NaN at {str(entry_date.date())} "
                f"for {len(na_codes)} codes (e.g. {na_codes}). UNKNOWN = BLOCKED.",
                "entry_idx": int(entry_idx), "exit_idx": int(exit_idx),
            }
        entry_bad_limits = set(codes_arr[eld.values].tolist())

    entry_bad = entry_bad_open | set(entry_bad_tradable) | entry_bad_limits

    # --- 退出检查: close 有效 + 证据绑定 tradability ---

    exit_close_s = close.iloc[exit_idx].reindex(codes_arr).fillna(0)
    exit_bad_close = set(codes_arr[exit_close_s <= 0].tolist())

    if exit_tradable is None:
        return {
            "ok": False, "error":
            f"TRADABILITY_EVIDENCE_MISSING: exit_tradable not provided for {str(exit_date.date())}. "
            f"ALL codes BLOCKED (Codex ruling).",
            "entry_idx": int(entry_idx), "exit_idx": int(exit_idx),
        }
    exit_et = exit_tradable.reindex(codes_arr)
    if exit_et.isna().any():
        na_codes = exit_et.index[exit_et.isna()].tolist()[:5]
        return {
            "ok": False, "error":
            f"TRADABILITY_EVIDENCE_UNKNOWN: exit_tradable has NaN for {len(na_codes)} stocks "
            f"(e.g. {na_codes}) at {str(exit_date.date())}. UNKNOWN = BLOCKED.",
            "entry_idx": int(entry_idx), "exit_idx": int(exit_idx),
        }
    exit_bad_tradable = codes_arr[~exit_et.values].tolist()

    # limit_status_known: 退出日涨跌停状态必须已知
    # None → 证据完全缺失 → BLOCKED
    if exit_limit_status_known is None:
        return {
            "ok": False, "error":
            f"LIMIT_STATUS_UNKNOWN: exit_limit_status_known evidence MISSING "
            f"for {str(exit_date.date())}. "
            f"Limit status is unknown so tradability cannot be verified. "
            f"BLOCKED per Codex ruling.",
            "entry_idx": int(entry_idx), "exit_idx": int(exit_idx),
        }
    x_lsk = exit_limit_status_known.reindex(codes_arr).fillna(False)
    if x_lsk.isna().any():
        return {
            "ok": False, "error":
            f"LIMIT_STATUS_UNKNOWN: exit_limit_status_known has NaN at {str(exit_date.date())}. "
            f"UNKNOWN = BLOCKED.",
            "entry_idx": int(entry_idx), "exit_idx": int(exit_idx),
        }
    exit_bad_lsk = set(codes_arr[~x_lsk.values].tolist())
    if exit_bad_lsk:
            return {
                "ok": False, "error":
                f"LIMIT_STATUS_UNKNOWN: {len(exit_bad_lsk)} codes have limit_status_known=False "
                f"at exit {str(exit_date.date())}. Cannot verify tradability without limit status. "
                f"BLOCKED per Codex ruling.",
                "entry_idx": int(entry_idx), "exit_idx": int(exit_idx),
            }

    exit_bad_limits: set = set()
    # 退出卖出: 涨停可卖, 跌停不可卖 (封跌停无法平仓)
    if exit_limit_up is not None:
        elu = exit_limit_up.reindex(codes_arr).fillna(False)
        if elu.isna().any():
            return {
                "ok": False, "error":
                f"TRADABILITY_EVIDENCE_UNKNOWN: exit_limit_up has NaN at {str(exit_date.date())}. "
                f"UNKNOWN = BLOCKED.",
                "entry_idx": int(entry_idx), "exit_idx": int(exit_idx),
            }
        # 涨停 → 可卖 (不影响退出), 仅记录
    if exit_limit_down is not None:
        eld_exit = exit_limit_down.reindex(codes_arr).fillna(False)
        if eld_exit.isna().any():
            return {
                "ok": False, "error":
                f"TRADABILITY_EVIDENCE_UNKNOWN: exit_limit_down has NaN at {str(exit_date.date())}. "
                f"UNKNOWN = BLOCKED.",
                "entry_idx": int(entry_idx), "exit_idx": int(exit_idx),
            }
        exit_bad_limits = set(codes_arr[eld_exit.values].tolist())

    exit_bad = exit_bad_close | set(exit_bad_tradable) | exit_bad_limits

    if entry_bad or exit_bad:
        err_parts = []
        if entry_bad:
            err_parts.append(f"{len(entry_bad)} stocks not fillable at T+1 ({str(entry_date.date())})")
        if exit_bad:
            err_parts.append(f"{len(exit_bad)} stocks not tradeable at T+h ({str(exit_date.date())})")
        return {
            "ok": False,
            "error": "; ".join(err_parts),
            "entry_blocked": sorted(entry_bad)[:5],
            "exit_blocked": sorted(exit_bad)[:5],
            "entry_idx": int(entry_idx), "exit_idx": int(exit_idx),
        }

    return {
        "ok": True,
        "entry_idx": int(entry_idx),
        "exit_idx": int(exit_idx),
        "entry_blocked": [],
        "exit_blocked": [],
        "error": None,
    }


# ---------------------------------------------------------------------------
# 单期绩效计算
# ---------------------------------------------------------------------------

def _period_return(
    weights: pd.Series,
    forward_return: pd.Series,
    cost: pd.Series | None = None,
) -> dict:
    """计算一期调仓的组合收益。

    Returns:
        dict {gross_return, net_return, n_selected}

    Integrity:
        - cost 传入后，若任一入选股 cost 缺失/非有限 → 返回 net_return=np.nan + status=data_error
        - forward_return 入选股全 NaN → return 为 NaN, n_selected=0 (调用者跳过)
    """
    codes = weights.index.intersection(forward_return.index)
    if len(codes) == 0:
        return {"gross_return": np.nan, "net_return": np.nan, "n_selected": 0,
                "status": "data_error", "error": "no selected stocks in forward_return index"}

    w = weights.loc[codes]
    fwd = forward_return.loc[codes]

    # 验证 forward_return 有限性: 入选股必须有有限值
    fwd_valid = fwd.dropna()
    if len(fwd_valid) < len(codes):
        # 部分入选股标签缺失 → 该期不可靠，标记 data_error
        missing = codes[~fwd.index.isin(fwd_valid.index) | fwd.isna()]
        return {"gross_return": np.nan, "net_return": np.nan, "n_selected": 0,
                "status": "data_error",
                "error": f"{len(missing)}/{len(codes)} selected stocks have NaN forward_return"
                f" (e.g. {', '.join(missing[:3].astype(str))})"}

    gross = (w * fwd).sum() / w.sum()

    if cost is not None:
        c = cost.reindex(codes)
        # --- 关键完整性守卫: 成本缺失不能 fillna(0) ---
        c_valid = c.dropna()
        if len(c_valid) < len(codes):
            missing_cost = codes[c.isna()]
            return {"gross_return": float(gross), "net_return": np.nan, "n_selected": 0,
                    "status": "data_error",
                    "error": f"{len(missing_cost)}/{len(codes)} selected stocks have NaN cost"
                    f" (e.g. {', '.join(missing_cost[:3].astype(str))})"}
        net = gross - (w * c).sum() / w.sum()
    else:
        net = gross

    return {
        "gross_return": float(gross),
        "net_return": float(net),
        "n_selected": int(len(codes)),
        "status": "ok",
    }


# ---------------------------------------------------------------------------
# 多期绩效汇总
# ---------------------------------------------------------------------------

def _summarize_periods(records: list[dict]) -> dict:
    """汇总多期绩效 — strict contiguous 守卫。

    如果 records 中任一期的 status 不是 "ok"（含 data_error / factor_error
    / no_eligible_stocks / no_forward_labels / PIT load failed），则整体
    标记为 BLOCKED，不发布任何累积收益或年化指标。

    仅当所有期都 status="ok" 时，才按连续序列计算年化指标。
    """
    if not records:
        return {"n_periods": 0, "status": "BLOCKED",
                "error": "No records to summarize. Empty-period summary is blocked.",
                "total_gross_return": np.nan, "total_net_return": np.nan,
                "ann_return": np.nan, "ann_vol": np.nan,
                "sharpe": np.nan, "max_drawdown": np.nan, "win_rate": np.nan}

    # --- 序列完整性守卫：任一失败则整体 BLOCKED ---
    ok_statuses = {"ok"}
    non_ok = [(i, r) for i, r in enumerate(records)
              if r.get("status") not in ok_statuses]
    if non_ok:
        first_fail = non_ok[0]
        error_msg = f"[BLOCKED] period[{first_fail[0]}] status={first_fail[1].get('status')}: {first_fail[1].get('error', 'no error detail')}"
        return {
            "n_periods": len(records),
            "n_ok": sum(1 for r in records if r.get("status") == "ok"),
            "status": "BLOCKED",
            "error": error_msg,
            "total_gross_return": np.nan,
            "total_net_return": np.nan,
            "ann_return": np.nan,
            "ann_vol": np.nan,
            "sharpe": np.nan,
            "max_drawdown": np.nan,
            "win_rate": np.nan,
        }

    # --- 全部 ok — 计算连续序列绩效 ---
    net_rets = [r["net_return"] for r in records
                if not np.isnan(r.get("net_return", np.nan))]
    gross_rets = [r["gross_return"] for r in records
                  if not np.isnan(r.get("gross_return", np.nan))]

    n = len(net_rets)
    if n < 3:
        return {
            "n_periods": n,
            "status": "ok",
            "total_gross_return": float(np.prod(1 + np.array(gross_rets)) - 1) if gross_rets else np.nan,
            "total_net_return": float(np.prod(1 + np.array(net_rets)) - 1) if net_rets else np.nan,
            "ann_return": np.nan,
            "ann_vol": np.nan,
            "sharpe": np.nan,
            "max_drawdown": np.nan,
            "win_rate": np.nan,
            "note": "periods < 3, insufficient for annualized metrics",
        }

    gross_total = float(np.prod(1 + np.array(gross_rets)) - 1)
    net_total = float(np.prod(1 + np.array(net_rets)) - 1)
    periods_per_year = 12  # 月频
    ann_ret = (1 + net_total) ** (periods_per_year / n) - 1
    ann_vol = float(np.std(net_rets, ddof=1) * np.sqrt(periods_per_year))
    sharpe = round(ann_ret / ann_vol, 4) if ann_vol > 1e-10 else 0.0

    # 最大回撤 (net)
    cum = np.cumprod(1 + np.array(net_rets))
    running_max = np.maximum.accumulate(cum)
    dd = (cum - running_max) / running_max
    max_dd = float(-np.min(dd))

    win_rate = float(sum(1 for r in net_rets if r > 0)) / n

    return {
        "n_periods": n,
        "status": "ok",
        "total_gross_return": gross_total,
        "total_net_return": net_total,
        "ann_return": round(ann_ret, 6),
        "ann_vol": round(ann_vol, 6),
        "sharpe": sharpe,
        "max_drawdown": round(max_dd, 6),
        "win_rate": round(win_rate, 4),
    }


# ---------------------------------------------------------------------------
# 主回测入口: 在 rebalance 序列上滚动执行
# ---------------------------------------------------------------------------

def _extract_panel_fields(panel: pd.DataFrame, date_str: str, codes: list[str]) -> dict:
    """从多日面板中提取 rebalance_date 对应跨度的单日各字段。"""
    rb = pd.Timestamp(date_str)
    dates_in = panel.index
    if rb in dates_in:
        idx = panel.index.get_loc(rb)
    else:
        candidates = dates_in[dates_in <= rb]
        idx = panel.index.get_loc(candidates[-1]) if len(candidates) else 0

    rb_actual = panel.index[idx]

    out = {}
    for field in panel.columns.get_level_values(0).unique():
        col = panel[field]
        try:
            out[field] = col.loc[rb_actual].reindex(codes)
        except (KeyError, ValueError):
            pass
    out["rebalance_date"] = str(rb_actual.date())
    return out


def _clear_record_metrics(records: list[dict]) -> None:
    """就地清除 records 中所有可误读的收益/指标字段.

    保留: status, rebalance_date, n_selected, n_codes, factor_id, error, turnover 等
    清除: gross_return, net_return, entry_date, exit_date — 这些在 BLOCKED/SYNTHETIC
          上下文中不可被当正式结果引用.
    """
    for r in records:
        for field in ("gross_return", "net_return", "entry_date", "exit_date"):
            if field in r:
                r[field] = np.nan if field in ("gross_return", "net_return") else ""


def synth_backtest(
    spec: MultifactorSpec,
    rebalance_dates: list[str],
    pit_loader_func: Callable = per_rebalance_pit_loader,
    cache: Optional[FactorValueCache] = None,
) -> dict:
    """多因子合成回测 — 在 rebalance_dates 序列上滚动。

    对于每个 rebalance date:
    1. 装载 PIT 面板 (with window), 截断 <= signal date 以保证零未来污染
    2. 计算每个因子值 (使用缓存)
    3. 等权 z-score 合成
    4. T+1 入场 / T+h 退出可交易性验证
    5. 构建 forward_returns 标签
    6. 计算成本
    7. 记录一期绩效

    完整性守卫:
        - 任一因子计算失败 → 整期 BLOCKED (不继续剩余因子)
        - T+1 或 T+h 任一股票不可交易 → 该期 BLOCKED
        - 成本缺失, forward 标签缺失 → data_error
        - holdout 边界标签成熟度验证
    """

    from .research_cache import FACTORS, digest

    factor_ids = [f["factor_id"] for f in spec.factors]
    records: list[dict] = []
    cached_hits = 0
    computed_miss = 0
    n_total = len(rebalance_dates)

    for skips, date_str in enumerate(rebalance_dates):
        # Warmup: 每个因子跳过前 N 个日期 (因子滚动窗需预热)
        if skips < spec.warmup_dates:
            continue

        # --- 1. 装载 PIT ---
        try:
            pit_bag = pit_loader_func(
                rebalance_date=date_str,
                universe=spec.universe,
                horizon=spec.label_horizon,
                asof_rule=spec.asof_rule,
                adjustment=spec.adjustment,
            )
        except (ValueError, KeyError, FileNotFoundError) as exc:
            records.append({
                "rebalance_date": date_str,
                "status": "data_error",
                "error": f"PIT load failed: {exc}",
                "gross_return": np.nan, "net_return": np.nan, "n_selected": 0,
            })
            continue

        panel = pit_bag["panel"]          # ≤ signal_date 截断
        close = pit_bag["close"]          # 完整尾部（标签用）
        open_ = pit_bag["open_"]          # 完整尾部（标签用）
        codes = pit_bag["codes"]
        rb_actual = pit_bag["rebalance_date"]
        signal_exists = pit_bag["signal_date_exists"]

        # 守卫: 因子面板中含 signal_date?
        if not signal_exists or rb_actual not in panel.index:
            records.append({
                "rebalance_date": date_str,
                "status": "data_error",
                "error": f"rebalance_date {date_str} not in truncated signal panel (exact match required)",
                "gross_return": np.nan, "net_return": np.nan, "n_selected": 0,
            })
            continue

        # --- 2. 提取 asof 日各字段 (从截断面板) ---
        fields_t = _extract_panel_fields(panel, rb_actual, codes)
        rb_used = fields_t["rebalance_date"]

        is_tradable = fields_t.get("is_tradable", pd.Series(index=codes, dtype=bool))
        is_listed = fields_t.get("is_listed", pd.Series(True, index=codes))
        is_suspended = fields_t.get("is_suspended", pd.Series(False, index=codes))
        is_st = fields_t.get("is_st", pd.Series(False, index=codes))
        amount_t = fields_t.get("amount", pd.Series(index=codes, dtype=float))
        close_t = fields_t.get("close", pd.Series(index=codes, dtype=float))

        # --- 3. 计算每个因子值 (单因子失败 → 整期 BLOCKED) ---
        factor_values: dict[str, pd.Series] = {}
        pit_query_hash = _input_fingerprint(panel, pit_bag.get("pit_query_hash", ""))
        factor_error_occurred = False
        for f in spec.factors:
            fid = f["factor_id"]
            expr = f["expression"]
            direction = f["direction"]

            memory_key = digest(["synthesis", fid, rb_used, expr, pit_query_hash])
            found = FACTORS.get(memory_key) if cache is None else None
            if found is not None:
                val = found[0].iloc[:, 0]
                cached_hits += 1
            elif cache is not None and cache.exists(fid, rb_used, expression=expr, pit_query_hash=pit_query_hash):
                val = cache.load(fid, rb_used, expression=expr, pit_query_hash=pit_query_hash)
                cached_hits += 1
            else:
                try:
                    raw = compute_factor_on_panel(panel, expr, rb_used)
                    if len(raw.dropna()) == 0:
                        records.append({
                            "rebalance_date": rb_used,
                            "factor_id": fid,
                            "status": "factor_error",
                            "error": f"factor {fid} returned all NaN at {rb_used}",
                            "gross_return": np.nan, "net_return": np.nan, "n_selected": 0,
                        })
                        factor_error_occurred = True
                        break
                    val = raw.replace([np.inf, -np.inf], np.nan)
                    if cache is None:
                        FACTORS.put(memory_key, val.to_frame("value"))
                    else:
                        cache.save(fid, rb_used, val, expression=expr, pit_query_hash=pit_query_hash)
                except Exception as exc:
                    records.append({
                        "rebalance_date": rb_used,
                        "factor_id": fid,
                        "status": "factor_error",
                        "error": f"factor compute failed: {type(exc).__name__}: {exc}",
                        "gross_return": np.nan, "net_return": np.nan, "n_selected": 0,
                    })
                    factor_error_occurred = True
                    break
                computed_miss += 1
            factor_values[fid] = val * direction

        if factor_error_occurred:
            continue  # 整期标记为 factor_error (已在 records 中)

        # 守卫: 所有因子都应为有限值 (fillna(0) 不可接受)
        for fid, vals in factor_values.items():
            if vals.dropna().empty:
                records.append({
                    "rebalance_date": rb_used,
                    "factor_id": fid,
                    "status": "factor_error",
                    "error": f"factor {fid}: all values NaN at {rb_used}",
                    "gross_return": np.nan, "net_return": np.nan, "n_selected": 0,
                })
                factor_error_occurred = True
                break
        if factor_error_occurred:
            continue

        # --- 4. T+1 入场 / T+h 退出可交易性验证 ---
        # 从 tradability_evidence (来自完整 panel) 提取 entry/exit 日证据
        evidence = pit_bag.get("tradability_evidence", {})

        # 计算 rb 在 close 中的位置
        rb_ts = pd.Timestamp(rb_used)
        try:
            rb_id = close.index.get_loc(rb_ts)
        except KeyError:
            candidates = close.index[close.index <= rb_ts]
            rb_id = close.index.get_loc(candidates[-1]) if len(candidates) else -1

        def _series_at(df, offset) -> pd.Series | None:
            if df is None:
                return None
            idx = rb_id + offset
            if idx < 0 or idx >= len(close):
                return None
            dt = close.index[idx]
            if dt in df.index:
                return df.loc[dt]
            return None

        entry_tradable_s = _series_at(evidence.get("is_tradable"), 1)
        entry_limit_down_s = _series_at(evidence.get("is_one_price_limit_down"), 1)
        entry_limit_known_s = _series_at(evidence.get("limit_status_known"), 1)
        exit_tradable_s = _series_at(evidence.get("is_tradable"), spec.label_horizon)
        exit_limit_up_s = _series_at(evidence.get("is_one_price_limit_up"), spec.label_horizon)
        exit_limit_down_s = _series_at(evidence.get("is_one_price_limit_down"), spec.label_horizon)
        exit_limit_known_s = _series_at(evidence.get("limit_status_known"), spec.label_horizon)

        tradability_check = _validate_entry_exit_tradability(
            codes, close, open_, rb_ts, spec.label_horizon,
            entry_tradable=entry_tradable_s,
            exit_tradable=exit_tradable_s,
            entry_limit_down=entry_limit_down_s,
            exit_limit_up=exit_limit_up_s,
            exit_limit_down=exit_limit_down_s,
            entry_limit_status_known=entry_limit_known_s,
            exit_limit_status_known=exit_limit_known_s,
        )
        if not tradability_check["ok"]:
            records.append({
                "rebalance_date": rb_used,
                "status": "data_error",
                "error": f"T+1/T+h tradability: {tradability_check['error']}",
                "gross_return": np.nan, "net_return": np.nan, "n_selected": 0,
            })
            continue

        # --- 5. 成员截面秩加权；缺任一因子则不参与选股 ---
        z_scores = ranked_composite(
            [factor_values[f["factor_id"]] for f in spec.factors],
            [f["weight"] for f in spec.factors], pit_bag["universe_mask"].fillna(False).astype(bool))
        
        # --- 6. 构建可交易池 ---
        mask = _eligible_mask(
            pit_bag["universe_mask"],
            close_t,
            is_listed=is_listed,
            is_suspended=is_suspended,
            is_st=is_st,
        )
        if spec.tradability_filter and "is_tradable" in fields_t:
            mask &= is_tradable.fillna(False)

        # --- 7. 选股 ---
        try:
            weights = _filter_stocks(z_scores, mask, spec.top_n)
        except FlatSignal as exc:
            records.append({"rebalance_date": rb_used, "status": "factor_error",
                            "error": str(exc), "gross_return": np.nan,
                            "net_return": np.nan, "n_selected": 0})
            continue

        if len(weights) == 0:
            records.append({
                "rebalance_date": rb_used,
                "status": "no_eligible_stocks",
                "gross_return": np.nan, "net_return": np.nan, "n_selected": 0,
            })
            continue

        # --- 8. 构建标签收益 ---
        fwd = build_forward_returns(close, open_, spec.label_horizon, rb_used)

        if len(fwd.dropna()) == 0:
            records.append({
                "rebalance_date": rb_used,
                "status": "no_forward_labels",
                "gross_return": np.nan, "net_return": np.nan, "n_selected": 0,
            })
            continue

        # --- 9. 成本 ---
        cost_series = None
        if spec.cost_model:
            cost_series = build_cost(
                amount_t,
                horizon=spec.label_horizon,
                base_bps=spec.cost_base_bps,
                spread_bps=spec.cost_spread_bps,
                commission_bps=spec.cost_commission_bps,
                stamp_bps=spec.cost_stamp_bps,
            )

        # --- 10. 计算本期收益 ---
        pr = _period_return(weights, fwd, cost_series)
        pr["rebalance_date"] = rb_used
        pr["entry_date"] = str(close.index[rb_id + 1].date()) if rb_id + 1 < len(close) else ""
        pr["exit_date"] = str(close.index[rb_id + spec.label_horizon].date()) if rb_id + spec.label_horizon < len(close) else ""
        if "status" not in pr:
            pr["status"] = "ok"
        pr["n_codes"] = len(codes)
        pr["n_factors_computed"] = len(factor_values)
        records.append(pr)

    # ─────────────────────────────────────────────────────────────────────
    # 汇总前: 月频合同绑定守卫 (Codex 2026-11-10 v2)
    # ─────────────────────────────────────────────────────────────────────
    # 裁决: 现无真实可核验执行/成本/时点合同与来源映射并校验身份,
    #       任何布尔开关均不能解除阻断。正式/OOS 结果无条件 BLOCKED。
    #       隔离开发测试可在完全隔离测试路径返回 SYNTHETIC 诊断,
    #       但不得泄露正式收益指标且不可被 CLI/OOS 冒认。
    ok_records = [r for r in records if r.get("status") == "ok"]
    has_any_ok = len(ok_records) > 0

    # 1) 成本合同无条件阻断: 无真实可核验合同证据 → 所有正式结果 BLOCKED
    #    任何外部 flag (cost_model, cost_contract_bound 等) 均不能解除。
    #    即使 cost_model=False 也阻断: 净收益/年化发布需要受审合同。
    #    隔离 synthetic 计算 (非 OOS/CLI) 可用, 但不得泄露收益指标。
    if has_any_ok:
        resp = {
            "n_periods": len(records), "n_ok": len(ok_records),
            "n_evaluated": 0, "n_errors": len(records) - len(ok_records),
            "n_skipped": min(n_total, spec.warmup_dates),
            "cached_hits": cached_hits, "computed_miss": computed_miss,
            "status": "BLOCKED",
            "execution_state": "static_check_failed",
            "error_class": "CONTRACT_GUARD_BLOCKED",
            "error": "No audited execution/cost/timing contract evidence. "
                     "Formal return metrics (net_return, gross_return, ann_return, "
                     "sharpe, max_drawdown, win_rate) require independently verifiable "
                     "execution/cost/schedule contracts with source mapping and identity "
                     "verification, which are not present. Unconditionally BLOCKED per Codex ruling.",
            "total_gross_return": np.nan, "total_net_return": np.nan,
            "ann_return": np.nan, "ann_vol": np.nan, "sharpe": np.nan,
            "max_drawdown": np.nan, "win_rate": np.nan,
        }
        # 同时清除 records 中的单期收益, 不留可误读的指标
        _clear_record_metrics(records)
        return resp

    # 无 ok-records 时的补充守卫
    # 2) 空仓期未授权 → BLOCKED
    non_failed = [r for r in records if r.get("status") in ("ok", "no_eligible_stocks", "no_forward_labels")]
    if non_failed:
        empty_periods = [r for r in non_failed if r.get("n_selected", 0) == 0]
        if empty_periods and len(empty_periods) < len(non_failed):
            if not getattr(spec, "allow_empty_periods", False):
                resp = {
                    "n_periods": len(records), "n_ok": 0,
                    "status": "BLOCKED",
                    "error": f"Contract violation: {len(empty_periods)} periods have "
                             f"n_selected=0 (zero positions). Empty position periods not bound.",
                    "total_gross_return": np.nan, "total_net_return": np.nan,
                    "ann_return": np.nan, "ann_vol": np.nan, "sharpe": np.nan,
                    "max_drawdown": np.nan, "win_rate": np.nan,
                }
                _clear_record_metrics(records)
                return resp

    summary = _summarize_periods(records)

    # 按 train/holdout 分裂 (如果配置了) — 全局 holdout 跨界守卫
    if spec.holdout_start:
        # ── Holdout 边界成熟卫士: 每个训练信号成熟时间 < holdout_start ──
        holdout_ts = pd.Timestamp(spec.holdout_start)
        train_any_records = [r for r in records
                             if r.get("rebalance_date", "") < spec.holdout_start
                             and r.get("status") == "ok"]
        for tr in train_any_records:
            exit_date_str = tr.get("exit_date", tr.get("rebalance_date", ""))
            if not exit_date_str:
                continue
            exit_ts = pd.Timestamp(exit_date_str)
            if exit_ts >= holdout_ts:
                _clear_record_metrics(records)
                return {
                    "n_periods": len(records), "n_ok": len(ok_records),
                    "status": "BLOCKED",
                    "error": (f"Holdout boundary: train signal at {tr['rebalance_date']} "
                              f"has exit {exit_date_str} >= holdout_start {spec.holdout_start}. "
                              f"Train labels must mature strictly before holdout decision boundary. "
                              f"Entire report BLOCKED. All return metrics cleared."),
                    "total_gross_return": np.nan, "total_net_return": np.nan,
                    "ann_return": np.nan, "ann_vol": np.nan, "sharpe": np.nan,
                    "max_drawdown": np.nan, "win_rate": np.nan,
                    "holdout_start": spec.holdout_start,
                    "train": None, "holdout": None,
                    "records": None,
                }

        train_records = [r for r in records
                         if r.get("rebalance_date", "") < spec.holdout_start]
        holdout_records = [r for r in records
                           if r.get("rebalance_date", "") >= spec.holdout_start]
        summary["holdout_start"] = spec.holdout_start
        summary["train"] = _summarize_periods(train_records)
        summary["holdout"] = _summarize_periods(holdout_records)
    else:
        summary["holdout_start"] = None

    summary["factor_ids"] = factor_ids
    summary["n_rebalance_dates"] = n_total
    summary["n_evaluated"] = len([r for r in records if r.get("status") == "ok"])
    summary["n_skipped"] = min(n_total, spec.warmup_dates)
    summary["n_errors"] = len([r for r in records if r.get("status") != "ok"])
    summary["cached_hits"] = cached_hits
    summary["computed_miss"] = computed_miss
    summary["cache_root"] = str(cache.root) if cache is not None else "memory"
    summary["records"] = records

    return summary


# ---------------------------------------------------------------------------
# Forward OOS 回放 (逐期推进 asof)
# ---------------------------------------------------------------------------

def oos_replay(
    spec: MultifactorSpec,
    rebalance_dates: list[str],
    oos_start: str,
    pit_loader_func: Callable = per_rebalance_pit_loader,
    cache: Optional[FactorValueCache] = None,
) -> dict:
    """Forward OOS replay -- from oos_start, simulate rolling period-by-period.

    与 synth_backtest 不同之处:
    - 仅处理 >= oos_start 的日期
    - 每期装载的 PIT 窗口向后看 horizon 天, 但因子计算只用 asof 前数据
    - 不重新计算已有缓存因子值

    OOS label 成熟度守卫:
        - 最后重新平衡日期的 forward 标签必须已完全到期，否则 OOS 段
          尾部包含未成熟期 → BLOCKED。

    Returns:
        dict (格式同 synth_backtest 但仅含 OOS 段)
    """
    oos_dates = [d for d in rebalance_dates if d >= oos_start]
    if not oos_dates:
        return {"status": "no_oos_dates", "oos_start": oos_start,
                "rebalance_dates": rebalance_dates}

    # --- OOS label 成熟度守卫: 最后重平衡日必须留有足够尾部标签 ---
    last_rb = pd.Timestamp(oos_dates[-1])
    try:
        from .pit_data import get_panel
        maturity_check = get_panel(
            fields=["close"],
            universe=spec.universe,
            start=str(last_rb.date()),
            end=(last_rb + pd.Timedelta(days=spec.label_horizon * 5)).strftime("%Y-%m-%d"),
            asof_rule="after_close",
        )
        close_idx = maturity_check.field("close").index
        # 需要至少 horizon 个交易日在 last_rb 之后
        if last_rb not in close_idx:
            raise ValueError(f"missing signal date: {last_rb.date()}")
        pos = close_idx.get_loc(last_rb)
        remain = len(close_idx) - 1 - pos
        min_required = spec.label_horizon
        if remain < min_required:
            return {"status": "BLOCKED",
                    "oos_start": oos_start,
                    "oos_n_dates": len(oos_dates),
                    "error": f"OOS label maturity: last rb {last_rb.date()} has only {remain} "
                             f"trading days remaining, need {min_required} for {spec.label_horizon}-day hold",
                    "last_rebalance_date": str(last_rb.date()),
                    "available_days_after": remain,
                    "required_days": min_required}
    except (ValueError, KeyError, FileNotFoundError) as exc:
        return {"status": "BLOCKED",
                "oos_start": oos_start,
                "error": f"OOS maturity check failed (cannot fetch close panel): {exc}"}

    result = synth_backtest(
        spec=spec,
        rebalance_dates=oos_dates,
        pit_loader_func=pit_loader_func,
        cache=cache,
    )
    result["oos_start"] = oos_start
    result["oos_n_dates"] = len(oos_dates)
    return result


__all__ = [
    "MultifactorSpec",
    "FactorValueCache",
    "per_rebalance_pit_loader",
    "synth_backtest",
    "oos_replay",
    "compute_factor_on_panel",
    "compute_single_factor",
    "build_forward_returns",
    "build_cost",
    "PIT_FIELDS",
]