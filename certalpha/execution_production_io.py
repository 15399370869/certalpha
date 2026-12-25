"""E2.1 生产九类输入装载 (READ-ONLY, fail-closed) — 执行产线工程阶段 E2。

职责与边界
    * 路径/哈希/字节/根包含闸全走 execution_adapter._resolve_entry (单源,
      与五数据 loader 同闸); 本模块不复制闸逻辑。
    * 三类新装载 (P0-1 补口):
        - universe_snapshot           逐日宇宙 (signal_date, instrument), 重复键 E001;
        - trading_calendar            交易所交易日节奏元数据 — 仅日序/T+1 映射用,
                                       禁止派生任何其他语义 (模板 asof_rule);
        - expected_execution_state    JSON **对象** 语义 (四键增量检测), 不走 _read_rows
                                       的对象数组契约 — P0-1 指出的 schema 冲突在此消解:
                                       专用对象读器, 非法形态直接 E002。
    * 五数据 loader (predictions/bars×2/state/liquidity/actions) 复用 adapter 既有
      函数: 失败语义与 AD-1..AD-10 测试单源。
    * cutoff: data 类逐行闸 (行日期 > cutoff → E023_FUTURE_DATA, 当日含; 复用
      _ad._cutoff_gate)。trading_calendar 不设数据 cutoff: 未来交易日属日程元数据,
      T+1 映射须看到日程边界之外, 且其不含任何数据值 (无 alpha 泄漏面)。
    * expected_execution_state.protocol_sha256 必须 == manifest.protocol.sha256
      (validate_manifest 已钉现场协议); 不匹配 → E022 fail-closed 不装载 —
      模板 post_check "增量检测键" 的代码落地。
    * 零真实数据访问: 一切路径来自 manifest 且经根包含闸; 无 manifest 即无输入。

E2.1 required-columns 契约 (每 loader 显式列检, 缺列 E002):
    universe_snapshot      signal_date, instrument
    trading_calendar       trade_date
    expected_execution_state  last_successful_head, last_prediction_sha256,
                               last_market_manifest_sha256, protocol_sha256
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date as _Date
from pathlib import Path
from typing import Any, Mapping, Sequence

from certalpha import execution_adapter as _ad
from certalpha import execution_schema as s

__all__ = [
    "load_universe_snapshots",
    "load_trading_calendar",
    "load_expected_execution_state",
    "load_production_inputs",
    "ProductionInputs",
    "EXEC_STATE_KEYS",
]

EXEC_STATE_KEYS: tuple[str, ...] = (
    "last_successful_head",
    "last_prediction_sha256",
    "last_market_manifest_sha256",
    "protocol_sha256",
)


def _day(v: Any, source: str) -> _Date:
    """ISO 日期解析 (str/date/NaT 防御); 非法 → E005。"""
    try:
        return _Date.fromisoformat(str(v))
    except ValueError:
        raise s.ExecutionInputError(
            s.ErrorCode.E005_DATE_ORDER, f"{source} 日期非法: {v!r}") from None


def _field(row: Mapping[str, Any], name: str, source: str) -> Any:
    if name not in row:
        raise s.ExecutionInputError(
            s.ErrorCode.E002_MISSING_FIELD, f"{source} 缺列 {name!r}")
    return row[name]


def load_universe_snapshots(
    manifest: Mapping[str, Any], *,
    allowed_roots: Sequence[Path],
    cutoff: _Date | None = None,
) -> tuple[dict[str, Any], ...]:
    """逐日宇宙快照: (signal_date→date, instrument), 排序规范, 唯一键 E001。"""
    ent, rp = _ad._resolve_entry(manifest, "universe_snapshot", allowed_roots)
    rows = _ad._read_rows(ent, rp)
    if not rows:
        raise s.ExecutionInputError(
            s.ErrorCode.E002_MISSING_FIELD, "universe_snapshot 空表")
    seen: set = set()
    out: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        src = f"universe_snapshot[{i}]"
        d = _day(_field(r, "signal_date", src), f"{src}.signal_date")
        inst = _field(r, "instrument", src)
        if not isinstance(inst, str) or not inst:
            raise s.ExecutionInputError(
                s.ErrorCode.E004_UNIT, f"{src}.instrument 须非空 str: {inst!r}")
        _ad._dup_guard(seen, (d, inst), "universe_snapshot")
        if cutoff is not None:
            _ad._cutoff_gate(d, cutoff, "universe_snapshot")
        out.append({"signal_date": d, "instrument": inst})
    out.sort(key=lambda r: (r["signal_date"], r["instrument"]))
    return tuple(out)


def load_trading_calendar(
    manifest: Mapping[str, Any], *, allowed_roots: Sequence[Path],
) -> tuple[_Date, ...]:
    """交易日历: 严格升序唯一 (dup → E001)。无数据 cutoff (日程元数据, 见模块头)。"""
    ent, rp = _ad._resolve_entry(manifest, "trading_calendar", allowed_roots)
    rows = _ad._read_rows(ent, rp)
    if not rows:
        raise s.ExecutionInputError(
            s.ErrorCode.E002_MISSING_FIELD, "trading_calendar 空表")
    days: list[_Date] = []
    for i, r in enumerate(rows):
        days.append(_day(_field(r, "trade_date", f"trading_calendar[{i}]"),
                         f"trading_calendar[{i}].trade_date"))
    seen: set = set()
    for d in days:
        _ad._dup_guard(seen, d, "trading_calendar")
    days.sort()
    return tuple(days)


def load_expected_execution_state(
    manifest: Mapping[str, Any], *, allowed_roots: Sequence[Path],
) -> dict[str, str]:
    """增量检测状态: JSON **对象** (非数组) 四键非空 str + 协议钉一致 (E022)。"""
    ent, rp = _ad._resolve_entry(
        manifest, "expected_execution_state", allowed_roots)
    fmt = ent.get("format")
    if fmt != "json":
        raise s.ExecutionInputError(
            s.ErrorCode.E002_MISSING_FIELD,
            f"expected_execution_state format 须 'json', 得 {fmt!r}")
    try:
        obj = json.loads(rp.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise s.ExecutionInputError(
            s.ErrorCode.E002_MISSING_FIELD,
            f"expected_execution_state 读取失败: {exc}") from None
    if not isinstance(obj, dict):
        raise s.ExecutionInputError(
            s.ErrorCode.E002_MISSING_FIELD,
            f"expected_execution_state 须为 JSON 对象 (P0-1: 非对象数组), "
            f"得 {type(obj).__name__}")
    out: dict[str, str] = {}
    for k in EXEC_STATE_KEYS:
        v = obj.get(k)
        if not isinstance(v, str) or not v:
            raise s.ExecutionInputError(
                s.ErrorCode.E002_MISSING_FIELD,
                f"expected_execution_state[{k}] 须非空 str, 得 {v!r}")
        out[k] = v
    want = str((manifest.get("protocol") or {}).get("sha256", ""))
    if out["protocol_sha256"] != want:
        raise s.ExecutionInputError(
            s.ErrorCode.E022_HASH_MISMATCH,
            f"expected_execution_state.protocol_sha256={out['protocol_sha256'][:12]}… "
            f"≠ manifest.protocol.sha256={want[:12]}… (增量检测键, fail-closed 不装载)")
    return out


@dataclass(frozen=True, slots=True)
class ProductionInputs:
    """九类输入装载结果 (只读; date 已解析, bars 已为 MarketBar)。"""
    predictions: tuple[dict, ...]
    bars_raw: tuple[Any, ...]          # s.MarketBar
    bars_adjusted: tuple[dict, ...]    # 仅校验/DR 对照用 — 永不进价格路径
    instrument_state: tuple[dict, ...]
    liquidity: tuple[dict, ...]
    corporate_actions: tuple[dict, ...]
    universe: tuple[dict, ...]
    calendar: tuple[_Date, ...]
    exec_state: Mapping[str, str]


def load_production_inputs(
    manifest: Mapping[str, Any], *,
    allowed_roots: Sequence[Path],
    cutoff: _Date,
) -> ProductionInputs:
    """全清单 validate + 九类装载一次到位 (fail-closed, 任何一闸不过即抛)。"""
    _ad.validate_manifest(manifest, allowed_roots=allowed_roots)
    ad = _ad
    return ProductionInputs(
        predictions=tuple(ad.load_predictions(
            manifest, allowed_roots=allowed_roots, cutoff=cutoff)),
        bars_raw=tuple(ad.load_bars(
            manifest, allowed_roots=allowed_roots, cutoff=cutoff, kind="raw")),
        bars_adjusted=tuple(ad.load_bars(
            manifest, allowed_roots=allowed_roots, cutoff=cutoff,
            kind="adjusted")),
        instrument_state=tuple(ad.load_instrument_state(
            manifest, allowed_roots=allowed_roots, cutoff=cutoff)),
        liquidity=tuple(ad.load_liquidity(
            manifest, allowed_roots=allowed_roots, cutoff=cutoff)),
        corporate_actions=tuple(ad.load_corporate_actions(
            manifest, allowed_roots=allowed_roots, cutoff=cutoff)),
        universe=load_universe_snapshots(
            manifest, allowed_roots=allowed_roots, cutoff=cutoff),
        calendar=load_trading_calendar(
            manifest, allowed_roots=allowed_roots),
        exec_state=load_expected_execution_state(
            manifest, allowed_roots=allowed_roots),
    )
