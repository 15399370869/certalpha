"""统一评价协议注册中心。

这个模块是评价语义的单一事实源：业务脚本只允许引用已登记的
``protocol_id@protocol_version``，不得在运行时静默覆盖标签、交易时点、
Top-K、成本或正式阈值。探索初筛可显式绑定经校验的 prescreen_selection，
实际阈值及其指纹随运行保存，不能应用于正式确认。运行区间、数据源和实际股票池属于 *binding*，会与
协议快照一起计算指纹并写入产物。
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from datetime import date
from pathlib import Path
from typing import Any, Mapping
from .index_pit_v1 import POOLS


SCHEMA_VERSION = "certalpha.evaluation-protocol-registry/v1"
REQUIRED_FIELDS = (
    "protocol_id", "protocol_version", "universe", "date_range", "folds",
    "label", "entry_time", "exit_time", "holding_period", "winsorization",
    "neutralization", "top_k", "rebalance_frequency", "cost_model",
    "tradability_mask", "metrics", "thresholds",
)
STAGES = ("prescreen", "confirm", "outer", "portfolio")
_SEMVER = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REGISTRY_PATH = _ROOT / "profiles" / "pku_certalpha" / "evaluation_protocol_registry_v1.json"
CHAT_HISTORY_REF = "chat_history@1.0.0"
CHAT_HISTORY_TYPES = {**dict.fromkeys(POOLS, "point_in_time"), "all": "all_market_daily"}
CHAT_HISTORY_NOTE = "全区间历史研究，仅供描述性分析，不计入开发试验、DSR 或待确认队列，不作为独立样本外证据。"


def chat_history_window(source, universe, end):
    """Additional index pools are historical only, even within the development window."""
    from .holdout import MINING_END
    return (source == "csmar" and isinstance(universe, str) and universe in CHAT_HISTORY_TYPES
            and bool(end) and (universe not in {"hs300", "zz1000", "all"}
                              or date.fromisoformat(end) > date.fromisoformat(MINING_END)))


class ProtocolRegistryError(RuntimeError):
    """协议缺失、被篡改或运行绑定越界。"""


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def content_hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _registry_path(path: str | os.PathLike[str] | None = None) -> Path:
    return Path(path or os.environ.get("CERTALPHA_EVAL_PROTOCOL_REGISTRY")
                or DEFAULT_REGISTRY_PATH).resolve()


def protocol_ref(protocol: Mapping[str, Any]) -> str:
    return f"{protocol['protocol_id']}@{protocol['protocol_version']}"


def _parse_day(value: str, field: str) -> date:
    try:
        return date.fromisoformat(str(value)[:10])
    except Exception as exc:  # noqa: BLE001
        raise ProtocolRegistryError(f"{field} 必须是 YYYY-MM-DD，实际={value!r}") from exc


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    missing = [k for k in REQUIRED_FIELDS if k not in protocol]
    if missing:
        raise ProtocolRegistryError(f"协议缺少必填字段: {missing}")
    if protocol.get("stage") not in STAGES:
        raise ProtocolRegistryError(f"非法 stage={protocol.get('stage')!r}")
    if not _SEMVER.match(str(protocol["protocol_version"])):
        raise ProtocolRegistryError("protocol_version 必须使用 x.y.z")
    if not isinstance(protocol["metrics"], list) or not protocol["metrics"]:
        raise ProtocolRegistryError("metrics 必须是非空列表")
    if not isinstance(protocol["thresholds"], Mapping):
        raise ProtocolRegistryError("thresholds 必须是对象")
    if int(protocol["holding_period"].get("trading_days", 0)) <= 0:
        raise ProtocolRegistryError("holding_period.trading_days 必须为正整数")
    if int(protocol["rebalance_frequency"].get("trading_days", 0)) <= 0:
        raise ProtocolRegistryError("rebalance_frequency.trading_days 必须为正整数")


def load_registry(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    p = _registry_path(path)
    if not p.is_file():
        raise ProtocolRegistryError(f"统一评价协议注册表不存在: {p}")
    try:
        registry = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ProtocolRegistryError(f"注册表无法解析: {p}: {exc}") from exc
    if registry.get("schema_version") != SCHEMA_VERSION:
        raise ProtocolRegistryError(
            f"不支持的 schema_version={registry.get('schema_version')!r}")
    protocols = registry.get("protocols")
    if not isinstance(protocols, list) or not protocols:
        raise ProtocolRegistryError("注册表 protocols 必须是非空列表")
    seen: set[str] = set()
    for proto in protocols:
        validate_protocol(proto)
        ref = protocol_ref(proto)
        if ref in seen:
            raise ProtocolRegistryError(f"重复协议版本: {ref}")
        seen.add(ref)
    defaults = registry.get("defaults") or {}
    if set(defaults) != set(STAGES):
        raise ProtocolRegistryError(f"defaults 必须恰好覆盖 {list(STAGES)}")
    missing_defaults = [ref for ref in defaults.values() if ref not in seen]
    if missing_defaults:
        raise ProtocolRegistryError(f"默认协议未登记: {missing_defaults}")
    return registry


def registry_hash(path: str | os.PathLike[str] | None = None) -> str:
    return content_hash(load_registry(path))


def list_protocols(path: str | os.PathLike[str] | None = None) -> list[dict[str, Any]]:
    protocols = copy.deepcopy(load_registry(path)["protocols"])
    # A separate, versioned descriptive profile. Do not invalidate the registry
    # hash on archived trials or modify the default protocol's admissible dates.
    if _registry_path(path) == DEFAULT_REGISTRY_PATH.resolve():
        base = next(p for p in protocols if protocol_ref(p) == "workspace_prescreen@3.0.0")
        profile = copy.deepcopy(base)
        profile.update(protocol_id="chat_history", protocol_version="1.0.0",
                       description=CHAT_HISTORY_NOTE, claim_boundary=CHAT_HISTORY_NOTE,
                       evaluation_only=True, date_range={"rule": "使用聊天计划批准的完整日期区间"})
        profile["universe"].update(allowed_ids=list(CHAT_HISTORY_TYPES),
                                   allowed_types=sorted(set(CHAT_HISTORY_TYPES.values())), data_sources=["csmar"])
        validate_protocol(profile)
        protocols.append(profile)
    return protocols


def get_protocol(ref: str, path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    matches = [p for p in list_protocols(path) if protocol_ref(p) == ref]
    if len(matches) != 1:
        raise ProtocolRegistryError(f"未登记评价协议: {ref!r}")
    return copy.deepcopy(matches[0])


def default_protocol_ref(stage: str, path: str | os.PathLike[str] | None = None) -> str:
    if stage not in STAGES:
        raise ProtocolRegistryError(f"未知评价阶段: {stage!r}")
    return str(load_registry(path)["defaults"][stage])


def _date_limit_for(protocol: Mapping[str, Any], universe_id: str) -> Mapping[str, Any]:
    dr = protocol["date_range"]
    for exc in dr.get("exceptions", []):
        if universe_id in exc.get("universe_ids", []):
            return exc
    return dr


def bind_protocol(
    ref: str,
    *,
    universe_id: str,
    universe_type: str,
    data_source: str,
    date_start: str,
    date_end: str,
    code_hash: str = "",
    data_hash: str = "",
    path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """把冻结语义与实际数据窗绑定；任何越界都 fail-closed。"""
    proto = get_protocol(ref, path)
    if ref == CHAT_HISTORY_REF and CHAT_HISTORY_TYPES.get(universe_id) != universe_type:
        raise ProtocolRegistryError("历史研究股票池与逐日成员类型不符")
    allowed_ids = proto["universe"].get("allowed_ids", [])
    if allowed_ids and universe_id not in allowed_ids:
        raise ProtocolRegistryError(
            f"{ref} 不允许 universe_id={universe_id!r}; allowed={allowed_ids}")
    allowed_types = proto["universe"].get("allowed_types", [])
    if allowed_types and universe_type not in allowed_types:
        raise ProtocolRegistryError(
            f"{ref} 不允许 universe_type={universe_type!r}; allowed={allowed_types}")
    allowed_sources = proto["universe"].get("data_sources", [])
    if allowed_sources and data_source not in allowed_sources:
        raise ProtocolRegistryError(
            f"{ref} 不允许 data_source={data_source!r}; allowed={allowed_sources}")
    start, end = _parse_day(date_start, "date_start"), _parse_day(date_end, "date_end")
    if start > end:
        raise ProtocolRegistryError("date_start 晚于 date_end")
    limit = _date_limit_for(proto, universe_id)
    if limit.get("min_start") and start < _parse_day(limit["min_start"], "min_start"):
        raise ProtocolRegistryError(f"{ref} 运行起点越界: {start} < {limit['min_start']}")
    if limit.get("max_end") and end > _parse_day(limit["max_end"], "max_end"):
        raise ProtocolRegistryError(f"{ref} 运行终点越界: {end} > {limit['max_end']}")
    runtime = {
        "universe_id": universe_id,
        "universe_type": universe_type,
        "data_source": data_source,
        "date_start": start.isoformat(),
        "date_end": end.isoformat(),
        "code_hash": str(code_hash or ""),
        "data_hash": str(data_hash or ""),
    }
    p_hash = content_hash(proto)
    core = {
        "schema_version": SCHEMA_VERSION,
        "registry_hash": registry_hash(path),
        "protocol_ref": ref,
        "protocol_hash": p_hash,
        "stage": proto["stage"],
        "runtime": runtime,
        "protocol": proto,
    }
    return {**core, "binding_hash": content_hash(core)}


def assert_protocol_binding(
    binding: Mapping[str, Any], *, stage: str | None = None,
    actuals: Mapping[str, Any] | None = None,
    path: str | os.PathLike[str] | None = None,
) -> None:
    """重算注册表、协议和运行绑定指纹；篡改或名实不符即拒绝。"""
    ref = str(binding.get("protocol_ref", ""))
    proto = get_protocol(ref, path)
    if binding.get("registry_hash") != registry_hash(path):
        raise ProtocolRegistryError("registry_hash 不一致：注册表已变更或绑定被篡改")
    if binding.get("protocol_hash") != content_hash(proto):
        raise ProtocolRegistryError("protocol_hash 不一致：协议快照被篡改")
    if binding.get("protocol") != proto:
        raise ProtocolRegistryError("协议快照与注册中心不一致")
    if binding.get("stage") != proto.get("stage"):
        raise ProtocolRegistryError("绑定阶段与注册协议阶段不一致")
    if stage and binding.get("stage") != stage:
        raise ProtocolRegistryError(
            f"评价阶段不匹配: binding={binding.get('stage')!r}, actual={stage!r}")
    core = {k: copy.deepcopy(binding.get(k)) for k in (
        "schema_version", "registry_hash", "protocol_ref", "protocol_hash",
        "stage", "runtime", "protocol")}
    if binding.get("binding_hash") != content_hash(core):
        raise ProtocolRegistryError("binding_hash 不一致：运行绑定被篡改")
    runtime = binding.get("runtime") or {}
    if "prescreen_selection" in runtime:
        if proto.get("stage") != "prescreen":
            raise ProtocolRegistryError("正式评价不可应用探索初筛参数")
        from .prescreen_options import validate_selection
        validate_selection(runtime["prescreen_selection"])
    for key, value in (actuals or {}).items():
        if runtime.get(key) != value:
            raise ProtocolRegistryError(
                f"运行名实不符: {key} binding={runtime.get(key)!r}, actual={value!r}")


def prescreen_thresholds_from_binding(binding: Mapping[str, Any], *,
                                      path: str | os.PathLike[str] | None = None):
    """Derive actual prescreen parameters from the validated registered binding."""
    from .prescreen import PrescreenThresholds
    assert_protocol_binding(binding, stage="prescreen", path=path)
    proto = binding["protocol"]
    th = dict(proto["thresholds"])
    selection = (binding.get("runtime") or {}).get("prescreen_selection")
    if selection is not None:
        from .prescreen_options import validate_selection
        chosen = validate_selection(selection)["thresholds"]
        th.update({("max_mean_daily_turnover" if k == "max_turnover" else k): v
                   for k, v in chosen.items()})
    # The current engine has a fixed 20-day availability gate; a new registry
    # value must not silently claim different behaviour.
    if th.get("min_valid_days") != 20:
        raise ProtocolRegistryError("当前预筛引擎仅支持 min_valid_days=20")
    return PrescreenThresholds(
        min_abs_rankic=float(th["min_abs_rankic"]), min_icir=float(th["min_icir"]),
        min_coverage=float(th["min_coverage"]),
        max_turnover=float(th["max_mean_daily_turnover"]),
        turnover_n_top=int(proto["top_k"]["value"]))


def protocol_differences(refs: list[str] | None = None,
                         path: str | os.PathLike[str] | None = None) -> list[dict[str, Any]]:
    """返回评价核心字段的逐协议矩阵，供网页与审计读取。"""
    selected = [get_protocol(r, path) for r in refs] if refs else list_protocols(path)
    fields = [k for k in REQUIRED_FIELDS if k not in ("protocol_id", "protocol_version")]
    rows = []
    for field in fields:
        values = {protocol_ref(p): p[field] for p in selected}
        rows.append({"field": field, "values": values,
                     "same": len({content_hash(v) for v in values.values()}) == 1})
    return rows


def registry_summary(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    registry = load_registry(path)
    protocols = list_protocols(path)
    return {
        "schema_version": SCHEMA_VERSION,
        "registry_id": registry.get("registry_id"),
        "registry_version": registry.get("registry_version"),
        "registry_hash": content_hash(registry),
        "defaults": copy.deepcopy(registry["defaults"]),
        "protocols": [{**p, "protocol_ref": protocol_ref(p),
                       "protocol_hash": content_hash(p)} for p in protocols],
        "differences": protocol_differences(path=path),
    }
