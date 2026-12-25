# -*- coding: utf-8 -*-
"""C1 执行仿真冻结数据契约 (docs/execution_protocol_v1.2.json → §4/§6).

纯声明+校验: 零文件IO、零标签读取、零生产数据返回。全部金额=整数分,
价格=整数分, 余额与守恒恒等式在构造期 fail-closed。

错误码 (G2 稳定语义, 禁静默填零):
  E001_DUP_KEY        表内唯一键重复 (date, instrument)
  E002_MISSING_FIELD  from_record 缺列/缺字段
  E003_NON_FINITE     NaN/Inf/不可解析数值
  E004_UNIT           单位/格式错 (价格非分、amount 未乘价格、币种非CNY、日期不可解析)
  E005_DATE_ORDER     时间不严格单调
  E006_NEG_PRICE      价格 <= 0
  E007_NEG_VOLUME     成交量 < 0
  E008_UNKNOWN_STATE  枚举外状态 (board/side/status/reason/policy键值)
  E009_RATE_GAP       费率日历无覆盖 (空洞/越界)
  E010_NEG_FEE        费用 < 0
  E011_CONSERVATION   intent != fill + cancelled + outstanding
  E012_LOT            手数违例 (非清仓卖单非100股整数倍)
  E013_CASH_NEGATIVE  无解释负现金
  E014_SHORT          卖空/负持仓
  E015_WEIGHT_SUM     目标权重和 > 1
  E016_MISSING_KEY    查找键不存在 (bar/state/liquidity 缺当日行)
  E018_IDENTITY       现金/持仓勾稽恒等式不成立
  E020_OUTER_ADAPTER_NOT_READY 生产 outer adapter 未就绪 (S2 技术阻断;
                                与授权门相互独立, 授权到位也不放行)
  E021_PATH_ESCAPE    输入路径逃出 allowed_roots (含符号链接/junction 归一化后)
  E022_HASH_MISMATCH  现场逐字节 sha256 ≠ 清单声明 (输入被换/被改)
  E023_FUTURE_DATA    行日期 > asof cutoff (未来渗入/末日渗入)

src 标注约定: source=规格/法规原文 | scenario=情景假设(非实测) | derived=由冻结值推导。
本模块全部规则可追溯至协议 JSON; 禁在此新增未冻结参数。
"""
from __future__ import annotations

import json
from dataclasses import MISSING, dataclass, fields
from datetime import date as _Date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from enum import Enum
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "execution-schema-v1"


# --------------------------------------------------------------------------- #
# 错误与工具
# --------------------------------------------------------------------------- #
class ErrorCode(str, Enum):
    E001_DUP_KEY = "E001_DUP_KEY"
    E002_MISSING_FIELD = "E002_MISSING_FIELD"
    E003_NON_FINITE = "E003_NON_FINITE"
    E004_UNIT = "E004_UNIT"
    E005_DATE_ORDER = "E005_DATE_ORDER"
    E006_NEG_PRICE = "E006_NEG_PRICE"
    E007_NEG_VOLUME = "E007_NEG_VOLUME"
    E008_UNKNOWN_STATE = "E008_UNKNOWN_STATE"
    E009_RATE_GAP = "E009_RATE_GAP"
    E010_NEG_FEE = "E010_NEG_FEE"
    E011_CONSERVATION = "E011_CONSERVATION"
    E012_LOT = "E012_LOT"
    E013_CASH_NEGATIVE = "E013_CASH_NEGATIVE"
    E014_SHORT = "E014_SHORT"
    E015_WEIGHT_SUM = "E015_WEIGHT_SUM"
    E016_MISSING_KEY = "E016_MISSING_KEY"
    E018_IDENTITY = "E018_IDENTITY"
    E020_OUTER_ADAPTER_NOT_READY = "E020_OUTER_ADAPTER_NOT_READY"
    E021_PATH_ESCAPE = "E021_PATH_ESCAPE"
    E022_HASH_MISMATCH = "E022_HASH_MISMATCH"
    E023_FUTURE_DATA = "E023_FUTURE_DATA"
    # --- E2 生产世界组装期 (execution_world_builder; 注册处=本枚举+本docstring, 非冻结协议) ---
    E024_CALENDAR_GAP = "E024_CALENDAR_GAP"          # signal_date 非交易日 / 日历无 T+1 下一交易日
    E025_UNIVERSE_VIOLATION = "E025_UNIVERSE_VIOLATION"  # 信号票不在当日 universe_snapshot
    E026_FOLD_WINDOW = "E026_FOLD_WINDOW"            # fold 窗口: 声明不符/窗重叠/预测落窗外
    E027_MISSING_ASOF = "E027_MISSING_ASOF"          # as-of 缺当日行 (universe/liquidity/state 只有未来行)
    E028_SUSPENSION_CONFLICT = "E028_SUSPENSION_CONFLICT"  # raw bar 与 instrument_state 的停牌标记冲突


class ExecutionInputError(ValueError):
    """fail-closed 输入错误; code 为稳定字符串 (G2 断言目标)。"""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code
        self.message = message


def _require_fields(record: Mapping[str, Any], cls: type, source: str,
                    keys: set[str] | None = None) -> None:
    """缺列 fail-closed (E002)。keys=显式记录键集 (输入别名≠dataclass 字段名时, 如 MarketBar);
    未给 keys 时按字段名, 且带默认值的字段视为可选 (record 缺省走默认)。"""
    if not isinstance(record, Mapping):
        raise ExecutionInputError(ErrorCode.E004_UNIT,
                                  f"{source}: 记录必须是 mapping, 得到 {type(record).__name__}")
    if keys is None:
        want = {f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING}
    else:
        want = set(keys)
    missing = sorted(want - set(record))
    if missing:
        raise ExecutionInputError(ErrorCode.E002_MISSING_FIELD,
                                  f"{source}: 缺列 {missing} (需 {sorted(want)})")


def _finite(value: Any, source: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ExecutionInputError(ErrorCode.E003_NON_FINITE, f"{source}: 非数值类型 {type(value).__name__}")
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise ExecutionInputError(ErrorCode.E003_NON_FINITE, f"{source}: 不可解析为数值 {value!r}") from None
    if f != f or f in (float("inf"), float("-inf")):
        raise ExecutionInputError(ErrorCode.E003_NON_FINITE, f"{source}: NaN/Inf {value!r}")
    return f


def _date(value: Any, source: str) -> _Date:
    if isinstance(value, _Date) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        try:
            return _Date.fromisoformat(value)
        except ValueError:
            raise ExecutionInputError(ErrorCode.E004_UNIT,
                                      f"{source}: 日期须 ISO YYYY-MM-DD, 得到 {value!r}") from None
    raise ExecutionInputError(ErrorCode.E004_UNIT, f"{source}: 日期类型错 {type(value).__name__}")


def price_to_cents(value: Any, source: str) -> int:
    """价格(元)→整数分。非2位小数=单位错 (E004), 负价= E006。"""
    f = _finite(value, source)
    try:
        dec = Decimal(str(value)) if not isinstance(value, Decimal) else value
    except InvalidOperation:
        raise ExecutionInputError(ErrorCode.E003_NON_FINITE, f"{source}: Decimal 解析失败 {value!r}") from None
    cents = (dec * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    if abs(dec * 100 - cents) > Decimal("0.000001"):
        raise ExecutionInputError(ErrorCode.E004_UNIT,
                                  f"{source}: 价格非分精度(<=2位小数) {value!r}")
    ci = int(cents)
    if ci <= 0:
        raise ExecutionInputError(ErrorCode.E006_NEG_PRICE, f"{source}: 价格必须>0分, 得到 {ci}")
    return ci


def round_half_up_to_cent(value: Decimal | int | float) -> int:
    """协议 commission_rounding/rounding: 四舍五入到分。"""
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    return int(dec.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def bps_cents(notional_cents: int, bps: float) -> int:
    """名义金额×bps(万分比)→分, round_half_up。bps<0 = E010。"""
    if bps < 0:
        raise ExecutionInputError(ErrorCode.E010_NEG_FEE, f"bps 不得为负: {bps}")
    return round_half_up_to_cent(Decimal(notional_cents) * Decimal(str(bps)) / Decimal(10000))


def ensure_chronology(rows: Sequence[_Date], source: str) -> None:
    """日期序列必须严格递增 (E005)。"""
    prev: _Date | None = None
    for d in rows:
        if prev is not None and d <= prev:
            raise ExecutionInputError(ErrorCode.E005_DATE_ORDER,
                                      f"{source}: 日期须严格递增, {prev.isoformat()} 之后出现 {d.isoformat()}")
        prev = d


def ensure_unique_keys(keys: Sequence[tuple], source: str) -> None:
    seen: set[tuple] = set()
    for k in keys:
        if k in seen:
            raise ExecutionInputError(ErrorCode.E001_DUP_KEY, f"{source}: 唯一键重复 {k}")
        seen.add(k)


def require_key(mapping: Mapping, key: Any, source: str) -> Any:
    if key not in mapping:
        raise ExecutionInputError(ErrorCode.E016_MISSING_KEY, f"{source}: 缺键 {key!r}")
    return mapping[key]


# --------------------------------------------------------------------------- #
# 枚举
# --------------------------------------------------------------------------- #
class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class Board(str, Enum):
    MAIN = "MAIN"
    GEM = "GEM"
    STAR = "STAR"
    BSE = "BSE"


class OrderStatus(str, Enum):
    FILLED = "FILLED"           # fill == intent
    PARTIAL = "PARTIAL"         # 0 < fill < intent
    CANCELLED = "CANCELLED"     # cancelled > 0 (horizon 到期)
    OUTSTANDING = "OUTSTANDING" # outstanding > 0 且未到期 (跨日遗留)


class LedgerReason(str, Enum):
    NONE = "NONE"
    SUSPENDED = "SUSPENDED"
    LIMIT_UP = "LIMIT_UP"
    LIMIT_DOWN = "LIMIT_DOWN"
    NEW_LISTING = "NEW_LISTING"
    ST = "ST"
    DELISTED = "DELISTED"
    BUY_FORBIDDEN = "BUY_FORBIDDEN"
    SELL_FORBIDDEN = "SELL_FORBIDDEN"
    CASH_CAPPED = "CASH_CAPPED"
    PARTICIPATION_CAPPED = "PARTICIPATION_CAPPED"
    HORIZON_EXPIRED = "HORIZON_EXPIRED"
    TARGET_REPLACED = "TARGET_REPLACED"


_ELIGIBILITY_ORDER: tuple[LedgerReason, ...] = (
    # 协议 orders.eligibility 数组序 (source): 拒单标签优先级 = 此序
    LedgerReason.SUSPENDED, LedgerReason.DELISTED,
    LedgerReason.BUY_FORBIDDEN, LedgerReason.SELL_FORBIDDEN,
    LedgerReason.LIMIT_UP, LedgerReason.LIMIT_DOWN,
    LedgerReason.NEW_LISTING, LedgerReason.ST, LedgerReason.CASH_CAPPED,
    LedgerReason.PARTICIPATION_CAPPED,
)


# --------------------------------------------------------------------------- #
# 输入表
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SignalRow:
    date: _Date
    instrument: str
    score: float
    model_id: str
    fold_id: str
    prediction_hash: str

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "SignalRow":
        _require_fields(record, cls, "SignalRow")
        d = _date(record["date"], "SignalRow.date")
        inst = record["instrument"]
        if not isinstance(inst, str) or not inst:
            raise ExecutionInputError(ErrorCode.E004_UNIT, f"SignalRow.instrument 须非空 str: {inst!r}")
        score = _finite(record["score"], "SignalRow.score")
        for name in ("model_id", "fold_id", "prediction_hash"):
            v = record[name]
            if not isinstance(v, str) or not v:
                raise ExecutionInputError(ErrorCode.E004_UNIT, f"SignalRow.{name} 须非空 str: {v!r}")
        return cls(date=d, instrument=inst, score=score, model_id=record["model_id"],
                   fold_id=record["fold_id"], prediction_hash=record["prediction_hash"])

    @property
    def key(self) -> tuple[_Date, str]:
        return (self.date, self.instrument)


@dataclass(frozen=True, slots=True)
class MarketBar:
    date: _Date
    instrument: str
    open_c: int
    high_c: int
    low_c: int
    close_c: int
    volume: int          # 股
    amount_c: int        # 分 (成交额, 必须已乘价格)
    limit_up_c: int | None = None
    limit_down_c: int | None = None
    # P1-10: raw bar 自带停牌标记(与 instrument_state.is_suspended 必须一致; 冲突 fail-closed)
    is_suspended: bool | None = None

    @classmethod
    def from_record(cls, record: Mapping[str, Any], *,
                    research_amount_checks: dict | None = None) -> "MarketBar":
        _require_fields(record, cls, "MarketBar",
                        keys={"date", "instrument", "open", "high", "low", "close",
                              "volume", "amount"})
        d = _date(record["date"], "MarketBar.date")
        inst = record["instrument"]
        if not isinstance(inst, str) or not inst:
            raise ExecutionInputError(ErrorCode.E004_UNIT, f"MarketBar.instrument 须非空 str: {inst!r}")
        o = price_to_cents(record["open"], "MarketBar.open")
        h = price_to_cents(record["high"], "MarketBar.high")
        l = price_to_cents(record["low"], "MarketBar.low")
        c = price_to_cents(record["close"], "MarketBar.close")
        if not (l <= min(o, c) and max(o, c) <= h):
            raise ExecutionInputError(ErrorCode.E004_UNIT,
                                      f"MarketBar OHLC 关系错: o={o} h={h} l={l} c={c}")
        vol = record["volume"]
        if isinstance(vol, bool) or not isinstance(vol, (int, float)) or float(vol) != int(vol):
            raise ExecutionInputError(ErrorCode.E004_UNIT, f"MarketBar.volume 须整数股: {vol!r}")
        vi = int(vol)
        if vi < 0:
            raise ExecutionInputError(ErrorCode.E007_NEG_VOLUME, f"MarketBar.volume 不得为负: {vi}")
        # amount: 允许 0 (volume=0 时); 单位校验=与 close×volume 比对 (§7.4 先校验是否已乘价格)
        amt = _finite(record["amount"], "MarketBar.amount")
        if amt < 0:
            raise ExecutionInputError(ErrorCode.E010_NEG_FEE, f"MarketBar.amount 不得为负: {amt}")
        amt_c = round_half_up_to_cent(Decimal(str(amt)) * 100)
        if vi == 0:
            if amt_c != 0:
                raise ExecutionInputError(ErrorCode.E004_UNIT,
                                          f"MarketBar.amount: volume=0 但 amount={amt_c}分 非零")
        else:
            expect = c * vi  # 分·股 = 分单位一致
            if expect > 0:
                ratio = Decimal(amt_c) / Decimal(expect)
                # 容差±20%: 抓'是否乘价格'类单位错 (漏乘≈1/价格, 双乘≈价格); src=scenario
                if ratio < Decimal("0.8") or ratio > Decimal("1.2"):
                    # A volatile day can close far from the volume-weighted mean.
                    # Keep the reported turnover only if the actual mean is inside
                    # the daily range and the exploratory caller records the test.
                    if research_amount_checks is None or not (l * vi <= amt_c <= h * vi):
                        raise ExecutionInputError(ErrorCode.E004_UNIT,
                                                  f"MarketBar.amount 单位疑错: amount={amt_c} vs close*volume={expect} ratio={ratio:.3f}")
                    research_amount_checks[(d, inst)] = {
                        "date": d.isoformat(), "instrument": inst, "volume": vi,
                        "amount_cents": amt_c, "low_cents": l, "high_cents": h,
                        "close_cents": c, "vwap": amt_c / (100 * vi), "ratio": float(ratio)
                    }
        lim_up = None if record.get("limit_up") in (None, "") else price_to_cents(record["limit_up"], "MarketBar.limit_up")
        lim_dn = None if record.get("limit_down") in (None, "") else price_to_cents(record["limit_down"], "MarketBar.limit_down")
        # P1-10: raw bar 的停牌标记必须随 bar 落地(此前被验证后丢弃), 供双源一致性闸使用
        susp = record.get("is_suspended")
        if susp in (None, "") or isinstance(susp, bool):
            susp_b: bool | None = susp if isinstance(susp, bool) else None
        elif isinstance(susp, int) and susp in (0, 1):
            susp_b = bool(susp)
        else:
            raise ExecutionInputError(ErrorCode.E004_UNIT,
                                      f"MarketBar.is_suspended 须 bool/0/1/None: {susp!r}")
        return cls(date=d, instrument=inst, open_c=o, high_c=h, low_c=l, close_c=c,
                   volume=vi, amount_c=amt_c, limit_up_c=lim_up, limit_down_c=lim_dn,
                   is_suspended=susp_b)

    @property
    def key(self) -> tuple[_Date, str]:
        return (self.date, self.instrument)

    def one_word_up(self) -> bool:
        """§6: open==high==low==close==limit_up 判一字涨停。"""
        if self.limit_up_c is None or self.volume < 0:
            return False
        return (self.open_c == self.high_c == self.low_c == self.close_c == self.limit_up_c)

    def one_word_down(self) -> bool:
        if self.limit_down_c is None:
            return False
        return (self.open_c == self.high_c == self.low_c == self.close_c == self.limit_down_c)


@dataclass(frozen=True, slots=True)
class InstrumentState:
    date: _Date
    instrument: str
    listed: bool
    st: bool
    suspended: bool
    board: Board
    lot_size: int
    currency: str
    listing_date: _Date
    buy_allowed: bool = True
    sell_allowed: bool = True

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "InstrumentState":
        _require_fields(record, cls, "InstrumentState")
        d = _date(record["date"], "InstrumentState.date")
        inst = record["instrument"]
        if not isinstance(inst, str) or not inst:
            raise ExecutionInputError(ErrorCode.E004_UNIT, f"InstrumentState.instrument 须非空 str: {inst!r}")
        for name in ("listed", "st", "suspended", "buy_allowed", "sell_allowed"):
            v = record.get(name, True) if name in ("buy_allowed", "sell_allowed") else record[name]
            if not isinstance(v, bool):
                raise ExecutionInputError(ErrorCode.E004_UNIT, f"InstrumentState.{name} 须 bool: {v!r}")
        try:
            board = Board(record["board"])
        except ValueError:
            raise ExecutionInputError(ErrorCode.E008_UNKNOWN_STATE,
                                      f"InstrumentState.board 枚举外: {record['board']!r}") from None
        lot = record["lot_size"]
        if isinstance(lot, bool) or not isinstance(lot, int) or lot <= 0:
            raise ExecutionInputError(ErrorCode.E004_UNIT, f"InstrumentState.lot_size 须正整数: {lot!r}")
        cur = record["currency"]
        if cur != "CNY":
            raise ExecutionInputError(ErrorCode.E004_UNIT, f"InstrumentState.currency 仅允许 CNY: {cur!r}")
        ld = _date(record["listing_date"], "InstrumentState.listing_date")
        if ld > d:
            raise ExecutionInputError(ErrorCode.E005_DATE_ORDER,
                                      f"InstrumentState.listing_date {ld} 晚于状态日 {d}")
        return cls(date=d, instrument=inst, listed=bool(record["listed"]), st=bool(record["st"]),
                   suspended=bool(record["suspended"]), board=board, lot_size=lot,
                   currency=cur, listing_date=ld,
                   buy_allowed=bool(record.get("buy_allowed", True)),
                   sell_allowed=bool(record.get("sell_allowed", True)))

    @property
    def key(self) -> tuple[_Date, str]:
        return (self.date, self.instrument)

    def listed_days(self, asof: _Date) -> int:
        return (asof - self.listing_date).days


@dataclass(frozen=True, slots=True)
class LiquiditySnapshot:
    """ADV20/σ20 — §7.4; asof=t日收盘 (协议 impact_data_asof)。"""
    instrument: str
    asof_date: _Date
    adv20_cny: float
    sigma20: float
    history_days: int

    def __post_init__(self) -> None:
        _finite(self.adv20_cny, "LiquiditySnapshot.adv20_cny")
        _finite(self.sigma20, "LiquiditySnapshot.sigma20")
        if self.adv20_cny <= 0:
            raise ExecutionInputError(ErrorCode.E006_NEG_PRICE,
                                      f"adv20 必须>0: {self.adv20_cny}")
        if self.sigma20 < 0:
            raise ExecutionInputError(ErrorCode.E003_NON_FINITE, f"sigma20 不得为负: {self.sigma20}")
        if not isinstance(self.history_days, int) or self.history_days < 0:
            raise ExecutionInputError(ErrorCode.E004_UNIT,
                                      f"history_days 须非负整数: {self.history_days!r}")
        if not isinstance(self.instrument, str) or not self.instrument:
            raise ExecutionInputError(ErrorCode.E004_UNIT, "instrument 须非空 str")


@dataclass(frozen=True, slots=True)
class PortfolioState:
    asof_date: _Date
    cash_cents: int
    positions: Mapping[str, int]          # instrument -> 股 (>=0)
    cost_basis_cents: Mapping[str, int]   # instrument -> 持仓成本分 (avg)

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "PortfolioState":
        _require_fields(record, cls, "PortfolioState")
        d = _date(record["asof_date"], "PortfolioState.asof_date")
        cash = record["cash_cents"]
        if isinstance(cash, bool) or not isinstance(cash, int):
            raise ExecutionInputError(ErrorCode.E004_UNIT, f"cash_cents 须整数分: {cash!r}")
        if cash < 0:
            raise ExecutionInputError(ErrorCode.E013_CASH_NEGATIVE, f"期初现金不得为负: {cash}")
        pos: dict[str, int] = {}
        for k, v in dict(record["positions"]).items():
            if not isinstance(v, int) or isinstance(v, bool):
                raise ExecutionInputError(ErrorCode.E004_UNIT, f"positions[{k}] 须整数股: {v!r}")
            if v < 0:
                raise ExecutionInputError(ErrorCode.E014_SHORT, f"positions[{k}] 负持仓(卖空): {v}")
            pos[str(k)] = v
        basis: dict[str, int] = {}
        for k, v in dict(record["cost_basis_cents"]).items():
            if not isinstance(v, int) or isinstance(v, bool):
                raise ExecutionInputError(ErrorCode.E004_UNIT, f"cost_basis[{k}] 须整数分: {v!r}")
            if v < 0:
                raise ExecutionInputError(ErrorCode.E010_NEG_FEE, f"cost_basis[{k}] 不得为负: {v}")
            basis[str(k)] = v
        return cls(asof_date=d, cash_cents=cash, positions=pos, cost_basis_cents=basis)

    @property
    def key(self) -> tuple[_Date, str]:
        return (self.asof_date, "*")


@dataclass(frozen=True, slots=True)
class CorporateAction:
    """§8.2 ± corporate_actions；执行日盘前先于撮合。

    ``DELISTING_WRITEOFF`` 是组合层的保守退市处置：当 PIT 状态已确认终止
    上市、但没有可验证的现金补偿价格时，持仓按零回收核销。它不是对真实
    清算价的猜测；实际清算价缺失时宁可保守计损，也不把最后可见收盘价无限
    期当成可兑现资产。
    """
    ex_date: _Date
    instrument: str
    kind: str                      # CASH_DIVIDEND | SPLIT | DELISTING_WRITEOFF
    per_share_cents: int | None = None   # 分/股 (CASH_DIVIDEND)
    split_num: int | None = None         # qty*num/den (SPLIT)
    split_den: int | None = None
    fractional_policy: str = "require_exact"
    cash_in_lieu_price_cents: int | None = None
    source_ref: str | None = None
    source_url: str | None = None
    source_sha256: str | None = None
    cash_amount_cents: int | None = None
    share_credit_qty: int | None = None
    subscription_basis_cents: int = 0

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "CorporateAction":
        _require_fields(record, cls, "CorporateAction")
        d = _date(record["ex_date"], "CorporateAction.ex_date")
        inst = record["instrument"]
        if not isinstance(inst, str) or not inst:
            raise ExecutionInputError(ErrorCode.E004_UNIT, "CorporateAction.instrument 须非空 str")
        kind = record["kind"]
        if kind == "RIGHTS_CREDIT":
            qty, cost = record.get('share_credit_qty'), record.get('subscription_basis_cents')
            if type(qty) is not int or qty < 0 or type(cost) is not int or cost < 0 or not record.get('source_ref'):
                raise ValueError('invalid rights share release')
            return cls(ex_date=d, instrument=inst, kind=kind, share_credit_qty=qty,
                       subscription_basis_cents=cost, source_ref=record['source_ref'])
        if kind in {"CASH_PAYMENT", "SHARE_CREDIT", "TAX_DEBIT", "RIGHTS_DEBIT"}:
            field = "cash_amount_cents" if kind in {"CASH_PAYMENT", "TAX_DEBIT", "RIGHTS_DEBIT"} else "share_credit_qty"
            amount = record.get(field)
            if type(amount) is not int or amount < 0 or not record.get("source_ref"):
                raise ExecutionInputError(ErrorCode.E004_UNIT, f"invalid dated entitlement {field}")
            return cls(ex_date=d, instrument=inst, kind=kind, source_ref=record["source_ref"], **{field: amount})
        if kind == "CASH_DIVIDEND":
            psc = record["per_share_cents"]
            if isinstance(psc, bool) or not isinstance(psc, int) or psc < 0:
                raise ExecutionInputError(ErrorCode.E010_NEG_FEE,
                                          f"CASH_DIVIDEND.per_share_cents 须非负整数: {psc!r}")
            return cls(ex_date=d, instrument=inst, kind=kind, per_share_cents=psc,
                       split_num=None, split_den=None)
        if kind == "SPLIT":
            num, den = record["split_num"], record["split_den"]
            for v in (num, den):
                if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                    raise ExecutionInputError(ErrorCode.E004_UNIT,
                                              f"SPLIT 比例须正整数: num={num!r} den={den!r}")
            policy = str(record.get("fractional_policy", "require_exact"))
            allowed = {"require_exact", "market_tail_floor_lower_bound", "cash_in_lieu"}
            if policy not in allowed:
                raise ExecutionInputError(ErrorCode.E008_UNKNOWN_STATE,
                                          f"SPLIT.fractional_policy 枚举外: {policy!r}")
            price = record.get("cash_in_lieu_price_cents")
            if price is not None and (isinstance(price, bool) or not isinstance(price, int)
                                      or price <= 0):
                raise ExecutionInputError(ErrorCode.E004_UNIT,
                                          f"cash_in_lieu_price_cents 须正整数分: {price!r}")
            source_ref = record.get("source_ref")
            if policy != "require_exact" and (not isinstance(source_ref, str) or not source_ref):
                raise ExecutionInputError(ErrorCode.E002_MISSING_FIELD,
                                          "非整股处置须绑定事件或规则证据 source_ref")
            if policy == "cash_in_lieu" and price is None:
                raise ExecutionInputError(ErrorCode.E002_MISSING_FIELD,
                                          "cash_in_lieu 须提供可核验计价 cash_in_lieu_price_cents")
            return cls(
                ex_date=d, instrument=inst, kind=kind, per_share_cents=None,
                split_num=num, split_den=den, fractional_policy=policy,
                cash_in_lieu_price_cents=price, source_ref=source_ref,
                source_url=record.get("source_url"),
                source_sha256=record.get("source_sha256"),
            )
        if kind == "DELISTING_WRITEOFF":
            return cls(ex_date=d, instrument=inst, kind=kind, per_share_cents=None,
                       split_num=None, split_den=None)
        raise ExecutionInputError(ErrorCode.E008_UNKNOWN_STATE,
                                  f"CorporateAction.kind 枚举外: {kind!r}")

    @property
    def key(self) -> tuple[_Date, str]:
        return (self.ex_date, self.instrument)


# --------------------------------------------------------------------------- #
# 策略 (全部参数来自协议 JSON; 值域校验 + 冻结键一致性)
# --------------------------------------------------------------------------- #
DEFAULT_POLICY_VALUES: dict[str, Any] = {
    # 逐项对应 docs/execution_protocol_v1.2.json 冻结值 (source/scenario 见协议)
    "policy_id": "protocol_v1_top10pct",
    "top_percentile": 0.10,
    "capital_cents": 10_000_000,          # 10万元(测试基准) — 实跑用 capital_grid_cny 情景
    "participation_rate": 0.05,
    "slippage_bps": 5.0,
    "impact_k": 0.5,
    "impact_cap_bps": 100.0,
    "commission_rate_bps": 2.5,
    "minimum_commission_cents": 500,      # 5元
    "lot_size": 100,
    "new_listing_min_days": 20,
    "order_horizon_days": 5,
    "cash_priority": "delta_w_desc_instrument_asc",
}


@dataclass(frozen=True, slots=True)
class ExecutionPolicy:
    policy_id: str
    top_percentile: float
    capital_cents: int
    participation_rate: float
    slippage_bps: float
    impact_k: float
    impact_cap_bps: float
    commission_rate_bps: float
    minimum_commission_cents: int
    lot_size: int
    new_listing_min_days: int
    order_horizon_days: int
    cash_priority: str                   # 必须等于冻结键值 (E008 否则)
    top_n: int | None = None             # v1.2 absolute_top_n (Top1 压力): 非 None 时
                                         # k=min(top_n, N), top_percentile 不生效

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "ExecutionPolicy":
        _require_fields(record, cls, "ExecutionPolicy")
        pol_id = record["policy_id"]
        if not isinstance(pol_id, str) or not pol_id:
            raise ExecutionInputError(ErrorCode.E004_UNIT, "policy_id 须非空 str")
        pct = _finite(record["top_percentile"], "ExecutionPolicy.top_percentile")
        if not (0 < pct <= 1):
            raise ExecutionInputError(ErrorCode.E004_UNIT, f"top_percentile 须∈(0,1]: {pct}")
        cap = record["capital_cents"]
        if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
            raise ExecutionInputError(ErrorCode.E004_UNIT, f"capital_cents 须正整数: {cap!r}")
        part = _finite(record["participation_rate"], "ExecutionPolicy.participation_rate")
        if not (0 < part <= 1):
            raise ExecutionInputError(ErrorCode.E004_UNIT, f"participation_rate 须∈(0,1]: {part}")
        slip = _finite(record["slippage_bps"], "ExecutionPolicy.slippage_bps")
        if slip < 0:
            raise ExecutionInputError(ErrorCode.E010_NEG_FEE, f"slippage_bps 不得为负: {slip}")
        k = _finite(record["impact_k"], "ExecutionPolicy.impact_k")
        if k < 0:
            raise ExecutionInputError(ErrorCode.E010_NEG_FEE, f"impact_k 不得为负: {k}")
        cap_bps = _finite(record["impact_cap_bps"], "ExecutionPolicy.impact_cap_bps")
        if cap_bps < 0:
            raise ExecutionInputError(ErrorCode.E010_NEG_FEE, f"impact_cap_bps 不得为负: {cap_bps}")
        comm = _finite(record["commission_rate_bps"], "ExecutionPolicy.commission_rate_bps")
        if comm < 0:
            raise ExecutionInputError(ErrorCode.E010_NEG_FEE, f"commission_rate_bps 不得为负: {comm}")
        minc = record["minimum_commission_cents"]
        if isinstance(minc, bool) or not isinstance(minc, int) or minc < 0:
            raise ExecutionInputError(ErrorCode.E010_NEG_FEE, f"minimum_commission_cents 须非负整数: {minc!r}")
        lot = record["lot_size"]
        if isinstance(lot, bool) or not isinstance(lot, int) or lot <= 0:
            raise ExecutionInputError(ErrorCode.E004_UNIT, f"lot_size 须正整数: {lot!r}")
        nld = record["new_listing_min_days"]
        if isinstance(nld, bool) or not isinstance(nld, int) or nld < 0:
            raise ExecutionInputError(ErrorCode.E004_UNIT, f"new_listing_min_days 须非负整数: {nld!r}")
        hor = record["order_horizon_days"]
        if isinstance(hor, bool) or not isinstance(hor, int) or hor <= 0:
            raise ExecutionInputError(ErrorCode.E004_UNIT, f"order_horizon_days 须正整数: {hor!r}")
        prio = record["cash_priority"]
        if prio != DEFAULT_POLICY_VALUES["cash_priority"]:
            raise ExecutionInputError(ErrorCode.E008_UNKNOWN_STATE,
                                      f"cash_priority 非协议冻结键: {prio!r}")
        raw_tn = record.get("top_n")     # 可选 (带默认值, _require_fields 视为可缺)
        if raw_tn is not None:
            if isinstance(raw_tn, bool) or not isinstance(raw_tn, int) or raw_tn < 1:
                raise ExecutionInputError(ErrorCode.E004_UNIT,
                                          f"top_n 须正整数或 None: {raw_tn!r}")
        return cls(policy_id=pol_id, top_percentile=pct, capital_cents=cap,
                   participation_rate=part, slippage_bps=slip, impact_k=k,
                   impact_cap_bps=cap_bps, commission_rate_bps=comm,
                   minimum_commission_cents=minc, lot_size=lot,
                   new_listing_min_days=nld, order_horizon_days=hor,
                   cash_priority=prio, top_n=raw_tn)

    @classmethod
    def default(cls) -> "ExecutionPolicy":
        return cls.from_record(DEFAULT_POLICY_VALUES)


# --------------------------------------------------------------------------- #
# 输出记录
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Target:
    signal_date: _Date
    instrument: str
    weight: float
    rank: int

    @property
    def key(self) -> tuple[_Date, str]:
        return (self.signal_date, self.instrument)


@dataclass(frozen=True, slots=True)
class Order:
    """状态机记录: 构造期强制守恒 intent = fill + cancelled + outstanding (E011)。"""
    order_id: str
    signal_date: _Date
    exec_date: _Date
    instrument: str
    side: Side
    delta_w: float
    ref_price_cents: int
    intent_qty: int
    fill_qty: int
    cancelled_qty: int
    outstanding_qty: int
    status: OrderStatus
    reason: LedgerReason
    attempts: int = 0        # 执行尝试次数: 建单日=1, 每结转+1; 达 order_horizon_days 未尽→HORIZON_EXPIRED (修订③)

    def __post_init__(self) -> None:
        if not isinstance(self.order_id, str) or not self.order_id:
            raise ExecutionInputError(ErrorCode.E004_UNIT, "order_id 须非空 str")
        if isinstance(self.attempts, bool) or not isinstance(self.attempts, int) or self.attempts < 0:
            raise ExecutionInputError(ErrorCode.E004_UNIT, f"attempts 须非负整数: {self.attempts!r}")
        if self.intent_qty <= 0:
            raise ExecutionInputError(ErrorCode.E004_UNIT, f"intent_qty 须>0: {self.intent_qty}")
        for name in ("fill_qty", "cancelled_qty", "outstanding_qty"):
            v = getattr(self, name)
            if not isinstance(v, int) or v < 0:
                raise ExecutionInputError(ErrorCode.E011_CONSERVATION,
                                          f"{name} 须非负整数: {v!r}")
        if self.intent_qty != self.fill_qty + self.cancelled_qty + self.outstanding_qty:
            raise ExecutionInputError(
                ErrorCode.E011_CONSERVATION,
                f"守恒违例: intent={self.intent_qty} != fill={self.fill_qty} "
                f"+ cancelled={self.cancelled_qty} + outstanding={self.outstanding_qty}")
        if self.ref_price_cents <= 0:
            raise ExecutionInputError(ErrorCode.E006_NEG_PRICE, f"ref_price 须>0: {self.ref_price_cents}")
        # 状态与计数一致性
        if self.status is OrderStatus.FILLED and self.fill_qty != self.intent_qty:
            raise ExecutionInputError(ErrorCode.E011_CONSERVATION, "FILLED 但 fill != intent")
        if self.status is OrderStatus.PARTIAL and not (0 < self.fill_qty < self.intent_qty
                                                        and self.outstanding_qty > 0):
            raise ExecutionInputError(ErrorCode.E011_CONSERVATION, "PARTIAL 需 0<fill<intent 且 outstanding>0")
        if self.status is OrderStatus.CANCELLED and self.cancelled_qty <= 0:
            raise ExecutionInputError(ErrorCode.E011_CONSERVATION, "CANCELLED 需 cancelled>0")
        if self.status is OrderStatus.OUTSTANDING and self.outstanding_qty <= 0:
            raise ExecutionInputError(ErrorCode.E011_CONSERVATION, "OUTSTANDING 需 outstanding>0")

    @property
    def key(self) -> tuple:
        return (self.signal_date, self.instrument, self.side.value)


@dataclass(frozen=True, slots=True)
class Fill:
    order_id: str
    exec_date: _Date
    instrument: str
    side: Side
    fill_qty: int
    fill_price_cents: int
    ref_price_cents: int
    slippage_cents: int       # 归因(非现金另计): 价格效应中滑点份额, 恒>=0
    impact_cents: int         # 归因: 价格效应中冲击份额, 恒>=0
    unfilled_reason: LedgerReason   # 本日封顶/拒单标签 (全额成交=NONE)

    def __post_init__(self) -> None:
        if self.fill_qty <= 0:
            raise ExecutionInputError(ErrorCode.E004_UNIT, f"fill_qty 须>0: {self.fill_qty}")
        if self.fill_price_cents <= 0 or self.ref_price_cents <= 0:
            raise ExecutionInputError(ErrorCode.E006_NEG_PRICE, "fill/ref 价格须>0分")
        if self.slippage_cents < 0 or self.impact_cents < 0:
            raise ExecutionInputError(ErrorCode.E010_NEG_FEE,
                                      f"归因分摊不得为负: slip={self.slippage_cents} impact={self.impact_cents}")


@dataclass(frozen=True, slots=True)
class FeeRecord:
    """§7.1/§7.2: 仅对实际成交计提; stamp 仅卖出; 按订单不合单(预注册)。"""
    order_id: str
    exec_date: _Date
    instrument: str
    side: Side
    notional_cents: int
    commission_cents: int
    stamp_tax_cents: int

    def __post_init__(self) -> None:
        if self.notional_cents < 0 or self.commission_cents < 0 or self.stamp_tax_cents < 0:
            raise ExecutionInputError(ErrorCode.E010_NEG_FEE,
                                      f"费用不得为负: notional={self.notional_cents} "
                                      f"comm={self.commission_cents} stamp={self.stamp_tax_cents}")
        if self.side is Side.BUY and self.stamp_tax_cents != 0:
            raise ExecutionInputError(ErrorCode.E010_NEG_FEE,
                                      f"买入印花税必须为0, 得到 {self.stamp_tax_cents}")
        if self.notional_cents == 0 and (self.commission_cents or self.stamp_tax_cents):
            raise ExecutionInputError(ErrorCode.E010_NEG_FEE, "无成交却计费")

    @property
    def total_cents(self) -> int:
        return self.commission_cents + self.stamp_tax_cents


@dataclass(frozen=True, slots=True)
class CashRow:
    """§8.2: cash_end = begin + sell_proceeds - buy_cost - commission - stamp + corp_actions (+rounding_diff=0)。"""
    date: _Date
    begin_cents: int
    sell_proceeds_cents: int
    buy_cost_cents: int
    commission_cents: int
    stamp_tax_cents: int
    corp_actions_cents: int
    end_cents: int
    rounding_diff_cents: int   # 显式舍入差字段, 必须为 0 (整数分恒等)

    def assert_identity(self) -> None:
        expect = (self.begin_cents + self.sell_proceeds_cents - self.buy_cost_cents
                  - self.commission_cents - self.stamp_tax_cents + self.corp_actions_cents
                  + self.rounding_diff_cents)
        if expect != self.end_cents:
            raise ExecutionInputError(ErrorCode.E018_IDENTITY,
                                      f"现金勾稽失败: expect={expect} != end={self.end_cents}")
        if self.rounding_diff_cents != 0:
            raise ExecutionInputError(ErrorCode.E018_IDENTITY,
                                      f"整数分下舍入差必须为0: {self.rounding_diff_cents}")
        if self.end_cents < 0:
            raise ExecutionInputError(ErrorCode.E013_CASH_NEGATIVE,
                                      f"期末现金为负: {self.end_cents}")


# --------------------------------------------------------------------------- #
# 序列化 (G1: 键序固定 → bytewise)
# --------------------------------------------------------------------------- #
def _encode(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, _Date):
        return obj.isoformat()
    if isinstance(obj, Decimal):
        return str(obj)
    if hasattr(obj, "__dataclass_fields__"):
        return {f.name: _encode(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): _encode(obj[k]) for k in sorted(obj, key=str)}
    if isinstance(obj, (list, tuple)):
        return [_encode(x) for x in obj]
    return obj


def canonical_json(obj: Any) -> str:
    """键序固定/ASCII安全/无浮点漂移: 协议 determinism (G1)。"""
    return json.dumps(_encode(obj), sort_keys=True, ensure_ascii=True,
                      separators=(",", ":"), allow_nan=False)


def canonical_bytes(obj: Any) -> bytes:
    return canonical_json(obj).encode("utf-8")
