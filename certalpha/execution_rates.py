# -*- coding: utf-8 -*-
"""C1 版本化费率日历 (协议 §6/§7.1-7.2).

按交易日查历史区间税率; 区间必须覆盖查询日 (空洞/越界 → E009 fail-closed),
禁止用今天税率回填历史。单/双边口径以 src 标注, 仅含协议预注册参数。

M5/M8 外部禁令: 本模块零IO、零网络、零绝对路径。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from certalpha.execution_schema import (
    ErrorCode,
    ExecutionInputError,
    round_half_up_to_cent,
)
from certalpha.execution_schema import _date as parse_date

SCHEMA_VERSION = "execution-rates-v1"
PROTOCOL_ID = "certalpha_execution_cost_v1_2"


@dataclass(frozen=True, slots=True)
class RateInterval:
    """一个连续税率区间 [start, end] (end=None 表示开区间到未来)。"""

    start: date
    end: date | None
    rate_bps: float
    src: str

    def covers(self, d: date) -> bool:
        return self.start <= d and (self.end is None or d <= self.end)


# 印花税历史区间 (协议 stamp_tax_variant; 卖出单边; 买入恒 0)
STAMP_TAX_INTERVALS: tuple[RateInterval, ...] = (
    RateInterval(
        start=date(1990, 1, 1),
        end=date(2023, 8, 27),
        rate_bps=10.0,  # P0修正: 千分之一=0.1%=10bps (规格§7.2; v1误写100→见erratum)
        src="卖出单边10bps: 协议 v1.1 stamp_tax rate_decimal=0.001; 历史原始税率, 区间端点按协议断日 2023-08-27",
    ),
    RateInterval(
        start=date(2023, 8, 28),
        end=None,
        rate_bps=5.0,  # P0修正: 万分之五=0.05%=5bps
        src="5bps: 协议 v1.1 rate_decimal=0.0005; 2023-08-28 起减半 (协议断日)",
    ),
)


class RateCalendar:
    """版本化费率日历: 查历史区间, 空洞/越界 fail-closed。

    validate 期检查 (构造即 fail-closed):
      - 区间按 start 升序、两两之间恰好空 1 天 (有界) 或零重叠
      - rate_bps >= 0 (负税率 -> E010_NEG_FEE)
      - end < start -> E004
      - 重叠或开区间后仍有区间 -> E009
    """

    __slots__ = ("_ivs", "_schema_version", "_protocol_id")

    def __init__(
        self,
        intervals: tuple[RateInterval, ...],
        *,
        schema_version: str = SCHEMA_VERSION,
        protocol_id: str = PROTOCOL_ID,
    ) -> None:
        if not intervals:
            raise ExecutionInputError(ErrorCode.E009_RATE_GAP, "空费率日历")
        self._ivs = tuple(intervals)
        self._schema_version = schema_version
        self._protocol_id = protocol_id
        self._validate()

    def _validate(self) -> None:
        ivs = self._ivs
        for iv in ivs:
            if iv.rate_bps < 0:
                raise ExecutionInputError(
                    ErrorCode.E010_NEG_FEE, f"负税率 {iv.rate_bps}"
                )
            if iv.end is not None and iv.end < iv.start:
                raise ExecutionInputError(
                    ErrorCode.E004_UNIT,
                    f"区间 end < start: {iv.start}~{iv.end}",
                )
        for i in range(1, len(ivs)):
            prev, cur = ivs[i - 1], ivs[i]
            if prev.end is None:
                raise ExecutionInputError(
                    ErrorCode.E009_RATE_GAP,
                    f"开区间后仍有区间 @{cur.start} (覆盖矛盾)",
                )
            if cur.start <= prev.end:
                raise ExecutionInputError(
                    ErrorCode.E009_RATE_GAP,
                    f"区间重叠: {prev.start}~{prev.end} 与 {cur.start} 起",
                )
            if (cur.start - prev.end).days != 1:
                raise ExecutionInputError(
                    ErrorCode.E009_RATE_GAP,
                    f"区间空洞: {prev.end} -> {cur.start}",
                )

    @property
    def intervals(self) -> tuple[RateInterval, ...]:
        return self._ivs

    @property
    def schema_version(self) -> str:
        return self._schema_version

    @property
    def protocol_id(self) -> str:
        return self._protocol_id

    def rate_bps(self, d: date | str, side: str) -> float:
        """某交易日某方向费率 (bps)。方向非 buy/sell -> E008; 覆盖不到 -> E009。"""
        if side not in ("buy", "sell"):
            raise ExecutionInputError(
                ErrorCode.E008_UNKNOWN_STATE, f"未知方向 {side!r}"
            )
        day = parse_date(d, "rate_date")
        if side == "buy":
            return 0.0
        for iv in self._ivs:
            if iv.covers(day):
                return iv.rate_bps
        raise ExecutionInputError(
            ErrorCode.E009_RATE_GAP,
            f"费率日历无 {day} 的区间 (历史区间必须覆盖查询日)",
        )

    def stamp_tax_cents(self, sell_notional_cents: int, d: date | str) -> int:
        """卖出印花税 = round_half_up(notional * rate_bps / 1e4)。"""
        if sell_notional_cents < 0:
            raise ExecutionInputError(
                ErrorCode.E010_NEG_FEE, "卖出金额为负"
            )
        rb = self.rate_bps(d, "sell")
        return round_half_up_to_cent(sell_notional_cents * rb / 1e4)


def commission_cents(notional_cents: int, rate_bps: float, minimum_cents: int) -> int:
    """§7.1 佣金 = max(round_half_up(|notional| * rate_bps / 1e4), minimum) — 仅对实际成交部分计提, 按订单不合单(预注册)。"""
    if notional_cents < 0:
        raise ExecutionInputError(ErrorCode.E010_NEG_FEE, f"成交金额为负: {notional_cents}")
    if rate_bps < 0 or minimum_cents < 0:
        raise ExecutionInputError(ErrorCode.E010_NEG_FEE, f"负费率/负最低佣金: {rate_bps}, {minimum_cents}")
    if notional_cents == 0:
        return 0  # 无成交不计提 (零成交不触发最低佣金)
    base = round_half_up_to_cent(notional_cents * rate_bps / 1e4)
    return max(base, minimum_cents)


def default_stamp_calendar() -> RateCalendar:
    """协议默认印花税日历 (卖 10bps → 2023-08-28 起 5bps; v1.1 P0单位修正)。"""
    return RateCalendar(STAMP_TAX_INTERVALS)
