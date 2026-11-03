# -*- coding: utf-8 -*-
"""S2 生产 outer adapter 技术闸门 + S3 合成生产 adapter (真实 schema 契约)。

一、分层防御 (S2, 与授权层相互独立)
-----------------------------------
  L1 授权门: execution_authorization.authorize_scope — capability + token
     钉值 + 一次性账本; 由协议 boundary 控制 (五项独立授权之一)。
  L2 技术门: outer_adapter_ready() — 生产 outer adapter 是否已实现并经
     合成数据负向测试认证。未就绪 → run-outer 返回
     E020_OUTER_ADAPTER_NOT_READY, 账本零触碰。
关键不变式:
  * 授权门通过 ≠ 可执行: L2 独立拒;
  * L2 未过时, 代码路径绝不构造 synthetic_world;
  * 任何一门失败都不写账本 → 输入失败时 token 不消费。
状态: OUTER_ADAPTER_READY=False — S3 的合成验证不等于生产就绪,
取得独立生产认证前保持 False。

二、S3 组件 (全部 fail-closed; allowed_roots 必选 = 零默认真实访问)
--------------------------------------------------------------------
清单校验 (_resolve_entry / validate_manifest):
  * schema/模板态 (template=true 或 status=PENDING-AUTHORIZATION) → E002 拒;
  * 协议钉: manifest.protocol 须指当前协议文件且 sha256 现场一致 → E002;
  * 每输入项: 格式与模板一致、必需列覆盖模板 → E002;
    path 必须绝对; resolve() 归一化后 (符号链接/junction 跟随) 必须落在
    allowed_roots 内 → E021_PATH_ESCAPE (先于任何文件读取);
    文件存在 → E002; 现场逐字节 sha256 ≠ 声明 → E022_HASH_MISMATCH;
    bytes 不符 → E002。
五装载器 (load_predictions / load_bars / load_instrument_state /
load_liquidity / load_corporate_actions):
  * 列缺 → E002; 非数值/NaN/inf → E003; 日期非 ISO → E004;
  * 行日期 > cutoff → E023_FUTURE_DATA (未来渗入/末日渗入, cutoff 当日含);
  * 价格元上限 100_000 元 sanity → E004 (分/厘未换算嫌疑);
    raw bar 复用 MarketBar.from_record (OHLC/amount±20%/涨停价/负价);
  * 布尔字段仅收 bool/0/1 → E008; 重复键 → E001; rows 声明≠实读 → E002。
数据源纪律: 模板/协议只按 __file__ 相对路径读 (仓库配置, 非数据);
源码零已退役数据链引用; parquet 经 pandas 惰性导入,
缺依赖 → E002 (fail-closed 不静默降级)。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import date as _Date
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from certalpha import execution_schema as s
from certalpha.execution_schema import ErrorCode, ExecutionInputError

REPO = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = REPO / "docs" / "execution_input_manifest_template_v1.1.json"
PROTOCOL_PATH = REPO / "docs" / "execution_protocol_v1.2.json"
MANIFEST_SCHEMA = "execution-input-manifest-v1"
# 价格 sanity 上限 (元): 只抓"分/厘当元"量级错 (10000x/100x),
# 对真实 A 股价 (最贵 <1 万元) 永不误报。src=scenario (adapter 契约护栏)
MAX_PRICE_CNY = 100_000

OUTER_ADAPTER_READY = False
ADAPTER_STATUS = "OUTER-ADAPTER-NOT-READY"

__all__ = ["OUTER_ADAPTER_READY", "ADAPTER_STATUS", "outer_adapter_ready",
           "require_outer_adapter", "validate_manifest", "load_predictions",
           "load_bars", "load_instrument_state", "load_liquidity",
           "load_corporate_actions"]


# --------------------------------------------------------------------------- #
# S2 技术闸门
# --------------------------------------------------------------------------- #
def outer_adapter_ready() -> bool:
    """生产 outer adapter 就绪闸; 当前恒 False (S2/S3 期间设计如此)。"""
    return bool(OUTER_ADAPTER_READY)


def require_outer_adapter() -> None:
    """未就绪 → ExecutionInputError(E020); 就绪 → 放行 (当前不可达)。"""
    if not OUTER_ADAPTER_READY:
        raise ExecutionInputError(
            ErrorCode.E020_OUTER_ADAPTER_NOT_READY,
            "生产 outer adapter 未实现/未认证: outer 执行路径禁止",
        )


# --------------------------------------------------------------------------- #
# 内部工具
# --------------------------------------------------------------------------- #
_TPL_CACHE: dict[str, Any] | None = None


def _template() -> dict[str, Any]:
    global _TPL_CACHE
    if _TPL_CACHE is None:
        try:
            _TPL_CACHE = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ExecutionInputError(
                ErrorCode.E002_MISSING_FIELD,
                f"输入模板不可读 {TEMPLATE_PATH.name}: {exc!r}") from None
    return _TPL_CACHE


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _py(v: Any) -> Any:
    """numpy/pandas 标量 → python 标量 (有 .item 且非 str/bytes)。"""
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        try:
            return v.item()
        except Exception:  # noqa: BLE001
            return v
    return v


def _require64(v: Any, source: str) -> str:
    t = str(v or "")
    if len(t) != 64 or any(c not in "0123456789abcdefABCDEF" for c in t):
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD,
            f"{source}: sha256 须 64 位十六进制, 得到 {t!r}")
    return t.lower()


def _row_date(v: Any, source: str) -> _Date:
    v = _py(v)
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, _Date):
        return v
    if isinstance(v, str):
        try:
            return _Date.fromisoformat(v.strip())
        except ValueError:
            raise ExecutionInputError(
                ErrorCode.E004_UNIT,
                f"{source}: 日期须 ISO YYYY-MM-DD, 得到 {v!r}") from None
    raise ExecutionInputError(
        ErrorCode.E004_UNIT,
        f"{source}: 日期类型错 {type(v).__name__}")


def _finite_f(v: Any, source: str) -> float:
    v = _py(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ExecutionInputError(
            ErrorCode.E003_NON_FINITE,
            f"{source}: 非数值 {v!r}") from None
    if not math.isfinite(f):
        raise ExecutionInputError(
            ErrorCode.E003_NON_FINITE, f"{source}: 非有限 {v!r}")
    return f


def _boolish(v: Any, source: str) -> bool:
    """仅收 bool / 0 / 1 (含 numpy bool 与 0.0/1.0); str/None/其它 → E008。"""
    v = _py(v)
    if isinstance(v, str) or v is None:
        raise ExecutionInputError(
            ErrorCode.E008_UNKNOWN_STATE,
            f"{source}: 布尔字段须 bool/0/1, 得到 {v!r}")
    if v in (True, False):
        return bool(v)
    raise ExecutionInputError(
        ErrorCode.E008_UNKNOWN_STATE,
        f"{source}: 布尔字段须 bool/0/1, 得到 {v!r}")


def _nonempty_str(v: Any, source: str) -> str:
    v = _py(v)
    if not isinstance(v, str) or not v.strip():
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD,
            f"{source}: 须非空 str, 得到 {v!r}")
    return v.strip()


def _price_sanity(v: Any, source: str) -> float:
    f = _finite_f(v, source)
    if f > MAX_PRICE_CNY:
        raise ExecutionInputError(
            ErrorCode.E004_UNIT,
            f"{source}: 价格 {f} 元超 sanity 上限 {MAX_PRICE_CNY} "
            f"(疑似分/厘单位未换算)")
    return f


def _cutoff_gate(d: _Date, cutoff: _Date, source: str) -> None:
    if d > cutoff:
        raise ExecutionInputError(
            ErrorCode.E023_FUTURE_DATA,
            f"{source}: {d.isoformat()} > cutoff {cutoff.isoformat()} "
            f"(未来渗入/末日渗入)")


def _as_cutoff(cutoff: Any) -> _Date:
    if isinstance(cutoff, datetime):
        return cutoff.date()
    if isinstance(cutoff, _Date):
        return cutoff
    raise ExecutionInputError(
        ErrorCode.E002_MISSING_FIELD,
        f"cutoff 必须为 date, 得到 {cutoff!r}")


def _fields_present(row: Mapping[str, Any], required: Sequence[str],
                    source: str) -> None:
    """列必须存在 (键级); 值级校验由各字段解析器负责 (可空列合法)。"""
    missing = [k for k in required if k not in row]
    if missing:
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD, f"{source}: 缺列 {missing}")


def _is_null(v: Any) -> bool:
    v = _py(v)
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    if isinstance(v, str) and v.strip() == "":
        return True
    return False


def _rows_count(ent: Mapping[str, Any], rows: list, source: str) -> None:
    declared = ent.get("rows")
    if isinstance(declared, bool) or not isinstance(declared, int):
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD,
            f"{source}: rows 未回填/非整 ({declared!r})")
    if declared != len(rows):
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD,
            f"{source}: rows 声明 {declared} ≠ 实读 {len(rows)}")


def _dup_guard(seen: set, key: tuple, source: str) -> None:
    if key in seen:
        raise ExecutionInputError(
            ErrorCode.E001_DUP_KEY, f"{source}: 重复键 {key}")
    seen.add(key)


# --------------------------------------------------------------------------- #
# 清单校验
# --------------------------------------------------------------------------- #
def _resolve_entry(manifest: Mapping[str, Any], key: str,
                   allowed_roots: Sequence[Path]) -> tuple[dict, Path]:
    """单项解析: 模板交叉核对 → 路径含入 → 存在 → sha256 → bytes。

E021 闸在任何文件读取之前 (先判含入, 后判存在/哈希)。
    """
    tpl_inputs = _template().get("inputs") or {}
    if key not in tpl_inputs:
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD, f"模板无此输入项 {key!r}")
    t_ent = tpl_inputs[key]
    inputs = manifest.get("inputs") or {}
    if key not in inputs:
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD, f"manifest inputs 缺 {key!r}")
    ent = inputs[key]
    if not isinstance(ent, dict):
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD, f"{key}: 项须为 dict")
    # 格式与模板一致; 声明必需列必须覆盖模板必需列
    if ent.get("format") != t_ent.get("format"):
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD,
            f"{key}: format {ent.get('format')!r} ≠ 模板 {t_ent.get('format')!r}")
    req = ent.get("fields_required")
    if not isinstance(req, list):
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD, f"{key}: fields_required 缺/非 list")
    missing = [c for c in t_ent.get("fields_required") or [] if c not in req]
    if missing:
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD,
            f"{key}: 声明列未覆盖模板必需列 {missing}")
    # path: 绝对 → 含入 (归一化, 跟随符号链接) → 存在 → sha → bytes
    path = str(ent.get("path") or "").strip()
    if not path:
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD, f"{key}: path 未回填")
    p = Path(path)
    if not p.is_absolute():
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD, f"{key}: path 须绝对路径 {path!r}")
    if not allowed_roots:
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD,
            f"{key}: allowed_roots 必选且非空 (零默认真实访问)")
    roots = [Path(r).resolve() for r in allowed_roots]
    rp = p.resolve()                      # 跟随符号链接/junction 后的真实位置
    if not any(rp == r or rp.is_relative_to(r) for r in roots):
        raise ExecutionInputError(
            ErrorCode.E021_PATH_ESCAPE,
            f"{key}: 路径逃逸 {rp} 不在 allowed_roots")
    if not rp.is_file():
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD, f"{key}: 文件不存在 {rp}")
    declared = str(ent.get("sha256") or "")
    if not declared or declared.startswith("PENDING"):
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD,
            f"{key}: sha256 未回填 ({declared or '空'})")
    declared = _require64(declared, f"{key}.sha256")
    actual = _sha256_file(rp)
    if actual != declared:
        raise ExecutionInputError(
            ErrorCode.E022_HASH_MISMATCH,
            f"{key}: 声明 {declared[:12]}… ≠ 现场 {actual[:12]}…")
    b = ent.get("bytes")
    if isinstance(b, bool) or not isinstance(b, int):
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD, f"{key}: bytes 未回填/非整 ({b!r})")
    if b != rp.stat().st_size:
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD,
            f"{key}: bytes 声明 {b} ≠ 实际 {rp.stat().st_size}")
    return dict(ent), rp


def validate_manifest(manifest: Mapping[str, Any], *,
                      allowed_roots: Sequence[Path]) -> dict[str, Path]:
    """全清单逐项校验; 通过 → {输入名: 归一化绝对路径}。

协议钉: manifest.protocol 须指向当前协议文件且 sha256 现场一致。
    """
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD,
            f"schema 须 {MANIFEST_SCHEMA!r}, 得到 {manifest.get('schema')!r}")
    if manifest.get("template") is True or \
            manifest.get("status") == "PENDING-AUTHORIZATION":
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD,
            f"清单为模板态 (template={manifest.get('template')!r}, "
            f"status={manifest.get('status')!r}) — 不可作生产输入")
    if manifest.get("status") != "READY":
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD,
            f"status 须 'READY', 得到 {manifest.get('status')!r}")
    proto = manifest.get("protocol") or {}
    live_sha = _sha256_file(PROTOCOL_PATH)
    if proto.get("path") != f"docs/{PROTOCOL_PATH.name}" or \
            _require64(proto.get("sha256", ""), "manifest.protocol.sha256") \
            != live_sha:
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD,
            f"协议钉不符: 声明 {proto.get('path')}/"
            f"{str(proto.get('sha256'))[:12]}… ≠ 现场 {PROTOCOL_PATH.name}/"
            f"{live_sha[:12]}…")
    tpl_keys = set((_template().get("inputs") or {}))
    got_keys = set((manifest.get("inputs") or {}))
    miss = sorted(tpl_keys - got_keys)
    if miss:
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD, f"清单缺输入项 {miss}")
    out: dict[str, Path] = {}
    for key in sorted(tpl_keys):
        _, rp = _resolve_entry(manifest, key, allowed_roots)
        out[key] = rp
    return out


def _read_rows(ent: Mapping[str, Any], rp: Path) -> list[dict]:
    fmt = ent.get("format")
    if fmt == "parquet":
        try:
            import pandas as pd                              # noqa: PLC0415
        except ImportError as exc:
            raise ExecutionInputError(
                ErrorCode.E002_MISSING_FIELD,
                f"parquet 读取需 pandas/pyarrow (缺依赖 fail-closed): {exc!r}"
            ) from None
        df = pd.read_parquet(rp)
        rows: list[dict] = [dict(r) for r in df.to_dict("records")]
    elif fmt == "json":
        try:
            data = json.loads(rp.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ExecutionInputError(
                ErrorCode.E002_MISSING_FIELD,
                f"{rp.name}: JSON 不可读 {exc!r}") from None
        if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
            raise ExecutionInputError(
                ErrorCode.E002_MISSING_FIELD,
                f"{rp.name}: JSON 须为对象数组")
        rows = data
    elif fmt == "csv":
        try:
            with open(rp, encoding="utf-8-sig", newline="") as fh:
                rows = [dict(r) for r in csv.DictReader(fh)]
        except OSError as exc:
            raise ExecutionInputError(
                ErrorCode.E002_MISSING_FIELD,
                f"{rp.name}: CSV 不可读 {exc!r}") from None
    else:
        raise ExecutionInputError(
            ErrorCode.E002_MISSING_FIELD,
            f"{rp.name}: format 不支持 {fmt!r}")
    _rows_count(ent, rows, rp.name)
    return rows


# --------------------------------------------------------------------------- #
# 五装载器
# --------------------------------------------------------------------------- #
def load_predictions(manifest: Mapping[str, Any], *,
                     allowed_roots: Sequence[Path],
                     cutoff: _Date) -> list[dict]:
    """OOF 预测装载: 列/有限性/日期/PIT cutoff/重复键/哈希全闸。"""
    cutoff = _as_cutoff(cutoff)
    ent, rp = _resolve_entry(manifest, "oof_prediction", allowed_roots)
    rows = _read_rows(ent, rp)
    req = list(ent["fields_required"])
    out: list[dict] = []
    seen: set = set()
    for i, r in enumerate(rows):
        src = f"oof_prediction[{i}]"
        _fields_present(r, req, src)
        d = _row_date(r["signal_date"], f"{src}.signal_date")
        _cutoff_gate(d, cutoff, f"{src}.signal_date")
        inst = _nonempty_str(r["instrument"], f"{src}.instrument")
        score = _finite_f(r["score"], f"{src}.score")
        fold = _py(r["fold_id"])
        model = _py(r["model_id"])
        if fold is None or model is None:
            raise ExecutionInputError(
                ErrorCode.E002_MISSING_FIELD,
                f"{src}: fold_id/model_id 不得为空")
        psha = _require64(r["prediction_sha256"], f"{src}.prediction_sha256")
        _dup_guard(seen, (d.isoformat(), inst, str(fold), str(model)), src)
        out.append({"signal_date": d.isoformat(), "instrument": inst,
                    "score": score, "fold_id": fold, "model_id": model,
                    "prediction_sha256": psha})
    return out


def load_bars(manifest: Mapping[str, Any], *,
              allowed_roots: Sequence[Path], cutoff: _Date,
              kind: str = "raw") -> list:
    """行情 bar 装载。kind='raw' → list[MarketBar] (from_record 强校验);
kind='adjusted' → list[dict] (date/instrument/open_c/close_c, 仅 DR 重算用)。
    """
    cutoff = _as_cutoff(cutoff)
    if kind == "raw":
        key = "market_bars_raw"
    elif kind == "adjusted":
        key = "market_bars_adjusted"
    else:
        raise ExecutionInputError(
            ErrorCode.E008_UNKNOWN_STATE, f"bars kind 须 raw/adjusted, 得到 {kind!r}")
    ent, rp = _resolve_entry(manifest, key, allowed_roots)
    rows = _read_rows(ent, rp)
    req = list(ent["fields_required"])
    out: list = []
    seen: set = set()
    if kind == 'raw':
        from .production_anomalies import audit_rows, require_report, day
        normalized=[{**r,'date':str(r.get('trade_date'))} for r in rows]
        require_report(audit_rows(normalized,kind='market_state',source=str(rp),
            source_sha256=_sha256_file(rp),start=min((day(r.get('trade_date')) for r in rows if day(r.get('trade_date')) and day(r.get('trade_date'))<=cutoff.isoformat()),default=cutoff.isoformat()),end=cutoff.isoformat()))
    for i, r in enumerate(rows):
        src = f"{key}[{i}]"
        _fields_present(r, req, src)
        d = _row_date(r["trade_date"], f"{src}.trade_date")
        _cutoff_gate(d, cutoff, f"{src}.trade_date")
        inst = _nonempty_str(r["instrument"], f"{src}.instrument")
        _boolish(r["is_suspended"], f"{src}.is_suspended") \
            if "is_suspended" in req else None
        if kind == "raw":
            for col in ("raw_open", "raw_high", "raw_low", "raw_close"):
                _price_sanity(r[col], f"{src}.{col}")
            bar = s.MarketBar.from_record({
                "date": d, "instrument": inst,
                "open": r["raw_open"], "high": r["raw_high"],
                "low": r["raw_low"], "close": r["raw_close"],
                "volume": r["volume"], "amount": r["amount"],
                "limit_up": r.get("upper_limit_price"),
                "limit_down": r.get("lower_limit_price"),
                "is_suspended": r.get("is_suspended"),   # P1-10: 随 bar 落地, 不再丢弃
            })
            _dup_guard(seen, (d.isoformat(), inst), src)
            out.append(bar)
        else:
            oc = _price_sanity(r["raw_adjusted_open"], f"{src}.open")
            cc = _price_sanity(r["raw_adjusted_close"], f"{src}.close")
            open_c = s.price_to_cents(oc, f"{src}.raw_adjusted_open")
            close_c = s.price_to_cents(cc, f"{src}.raw_adjusted_close")
            _dup_guard(seen, (d.isoformat(), inst), src)
            out.append({"date": d.isoformat(), "instrument": inst,
                        "open_c": open_c, "close_c": close_c})
    return out


def load_instrument_state(manifest: Mapping[str, Any], *,
                          allowed_roots: Sequence[Path],
                          cutoff: _Date) -> list[dict]:
    """证券状态装载: asof 只认 effective_date ≤ cutoff (未来名单禁回填)。"""
    cutoff = _as_cutoff(cutoff)
    ent, rp = _resolve_entry(manifest, "instrument_state", allowed_roots)
    rows = _read_rows(ent, rp)
    req = list(ent["fields_required"])
    out: list[dict] = []
    seen: set = set()
    for i, r in enumerate(rows):
        src = f"instrument_state[{i}]"
        _fields_present(r, req, src)
        inst = _nonempty_str(r["instrument"], f"{src}.instrument")
        eff = _row_date(r["effective_date"], f"{src}.effective_date")
        _cutoff_gate(eff, cutoff, f"{src}.effective_date")
        listing = _row_date(r["listing_date"], f"{src}.listing_date")
        del_raw = _py(r["delisting_date"])
        delisting = None
        if not _is_null(del_raw):
            delisting = _row_date(del_raw, f"{src}.delisting_date")
            if listing > delisting:
                raise ExecutionInputError(
                    ErrorCode.E005_DATE_ORDER,
                    f"{src}: listing {listing} > delisting {delisting}")
        _boolish(r["st_flag"], f"{src}.st_flag")
        _boolish(r["is_suspended"], f"{src}.is_suspended")
        _dup_guard(seen, (inst, eff.isoformat()), src)
        out.append({"instrument": inst,
                    "effective_date": eff.isoformat(),
                    "listing_date": listing.isoformat(),
                    "delisting_date": delisting.isoformat() if delisting else None,
                    "st_flag": bool(_boolish(r["st_flag"], f"{src}.st_flag")),
                    "is_suspended": bool(_boolish(r["is_suspended"], f"{src}.is_suspended"))})
    return out


def load_liquidity(manifest: Mapping[str, Any], *,
                   allowed_roots: Sequence[Path],
                   cutoff: _Date) -> list[dict]:
    """流动性快照装载: adv20/sigma20 值域 + history_days ≥1 + cutoff。"""
    cutoff = _as_cutoff(cutoff)
    ent, rp = _resolve_entry(manifest, "liquidity_snapshot", allowed_roots)
    rows = _read_rows(ent, rp)
    req = list(ent["fields_required"])
    out: list[dict] = []
    seen: set = set()
    for i, r in enumerate(rows):
        src = f"liquidity_snapshot[{i}]"
        _fields_present(r, req, src)
        d = _row_date(r["signal_date"], f"{src}.signal_date")
        _cutoff_gate(d, cutoff, f"{src}.signal_date")
        inst = _nonempty_str(r["instrument"], f"{src}.instrument")
        adv = _finite_f(r["adv20_cny"], f"{src}.adv20_cny")
        if adv < 0:
            raise ExecutionInputError(
                ErrorCode.E004_UNIT, f"{src}: adv20_cny 不得为负 {adv}")
        sig = _finite_f(r["sigma20"], f"{src}.sigma20")
        if sig < 0:
            raise ExecutionInputError(
                ErrorCode.E004_UNIT, f"{src}: sigma20 不得为负 {sig}")
        hd = _py(r["history_days"])
        if isinstance(hd, bool) or not isinstance(hd, (int, float)) \
                or float(hd) != int(hd) or int(hd) < 1:
            raise ExecutionInputError(
                ErrorCode.E004_UNIT,
                f"{src}: history_days 须 ≥1 整数, 得到 {hd!r}")
        _dup_guard(seen, (d.isoformat(), inst), src)
        out.append({"signal_date": d.isoformat(), "instrument": inst,
                    "adv20_cny": adv, "sigma20": sig,
                    "history_days": int(hd)})
    return out


def load_corporate_actions(manifest: Mapping[str, Any], *,
                           allowed_roots: Sequence[Path],
                           cutoff: _Date) -> list[dict]:
    """公司行动装载: ex_date ≤ cutoff; 现金分红 ≥0; 拆股比分子分母 ≥1 整数。"""
    cutoff = _as_cutoff(cutoff)
    ent, rp = _resolve_entry(manifest, "corporate_actions", allowed_roots)
    rows = _read_rows(ent, rp)
    if rows:
        from .production_anomalies import audit_rows, action_rows, require_report, day
        require_report(audit_rows(action_rows(rows),kind='corporate_action',source=str(rp),source_sha256=_sha256_file(rp),
            start=min((day(r.get('ex_date')) for r in rows if day(r.get('ex_date')) and day(r.get('ex_date'))<=cutoff.isoformat()),default=cutoff.isoformat()),end=cutoff.isoformat()))
    else:
        from .production_anomalies import audit_rows, require_report
        # An empty legacy action array has no all-event coverage proof.
        require_report(audit_rows([],kind='coverage',source=str(rp),source_sha256=_sha256_file(rp),start=cutoff.isoformat(),end=cutoff.isoformat()))
    req = list(ent["fields_required"])
    out: list[dict] = []
    seen: set = set()
    for i, r in enumerate(rows):
        src = f"corporate_actions[{i}]"
        _fields_present(r, req, src)
        ex = _row_date(r["ex_date"], f"{src}.ex_date")
        _cutoff_gate(ex, cutoff, f"{src}.ex_date")
        inst = _nonempty_str(r["instrument"], f"{src}.instrument")
        cash = _finite_f(r["cash_dividend_per_share_adjustment"],
                         f"{src}.cash_dividend")
        if cash < 0:
            raise ExecutionInputError(
                ErrorCode.E004_UNIT, f"{src}: 现金分红不得为负 {cash}")
        nums = {}
        for col in ("split_numerator", "split_denominator"):
            v = _py(r[col])
            if isinstance(v, bool) or not isinstance(v, (int, float)) \
                    or float(v) != int(v) or int(v) < 1:
                raise ExecutionInputError(
                    ErrorCode.E004_UNIT,
                    f"{src}.{col}: 须 ≥1 整数比值, 得到 {v!r}")
            nums[col] = int(v)
        _dup_guard(seen, (ex.isoformat(), inst, cash,
                          nums["split_numerator"], nums["split_denominator"]), src)
        out.append({"ex_date": ex.isoformat(), "instrument": inst,
                    "cash_dividend_per_share_adjustment": cash,
                    **nums})
    return out
