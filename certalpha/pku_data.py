# -*- coding: utf-8 -*-
"""PKU CSMAR-only prepared data access.

This module is the only data adapter used by the PKU research programs.  It
accepts only a prepared dataset whose provenance is bound to ``data_csmar``.
Paths or manifests mentioning the retired retired_source dataset are rejected.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("CERTALPHA_PKU_CSMAR_DATA", REPO / "data" / "pku_csmar_after_close_dev_v6"))
FINAL_VAL_START = "2023-08-08"
PROVENANCE_FILE = DATA / "provenance.json"
MANIFEST_FILE = DATA / "manifest.json"
_VERIFIED: set[tuple[str, int, int, str]] = set()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(4 * 1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _reject_legacy_path(path: Path) -> None:
    text = str(path.resolve()).replace("\\", "/").lower()
    if re.search(r"(?i)task[-_ ]*\d+_data", text):
        raise RuntimeError(f"PKU 数据隔离门禁：拒绝旧 retired_source 数据路径 {path}")


def provenance() -> dict:
    _reject_legacy_path(DATA)
    if not PROVENANCE_FILE.is_file():
        raise FileNotFoundError(
            f"CSMAR 北大数据集未构建：{PROVENANCE_FILE}；"
            "请运行 scripts/build_pku_csmar_data.py")
    doc = json.loads(PROVENANCE_FILE.read_text(encoding="utf-8"))
    if doc.get("schema") != "certalpha-pku-csmar-v1":
        raise RuntimeError("PKU 数据来源清单 schema 不受信")
    if doc.get("source_provider") != "CSMAR":
        raise RuntimeError("PKU 数据来源不是 CSMAR，拒绝运行")
    raw_root = Path(doc.get("raw_root", ""))
    _reject_legacy_path(raw_root)
    if str(raw_root).replace("\\", "/").rstrip("/").split("/")[-1].lower() != "data_csmar":
        raise RuntimeError(f"PKU 原始数据根必须是 data_csmar：{raw_root}")
    if doc.get("retired_inputs") not in ([], None):
        raise RuntimeError("PKU 来源清单包含旧 retired_source 输入，拒绝运行")
    return doc


def _manifest() -> dict:
    source = provenance()
    scope = source.get("security_scope") or {}
    if (scope.get("source") != "CSMAR TRD_Dalyr.Markettype"
            or set(scope.get("included_codes", [])) != {1, 4, 16, 32, 64}
            or scope.get("unknown_or_missing") != "excluded for that date"):
        raise RuntimeError("CSMAR 股票池缺少逐日全 A 市场类型约束，拒绝用于 PKU 数据读取；请使用新构建数据")
    if not MANIFEST_FILE.is_file():
        raise FileNotFoundError(f"缺 CSMAR 准备数据清单：{MANIFEST_FILE}")
    doc = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    body = {k: v for k, v in doc.items() if k != "manifest_sha256"}
    got = hashlib.sha256(json.dumps(
        body, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    if doc.get("manifest_sha256") != got:
        raise RuntimeError("CSMAR 准备数据清单自校验失败")
    entries = [e for e in doc.get("files", []) if e.get("rel") == "provenance.json"]
    if len(entries) != 1 or entries[0].get("sha256") != _sha256_file(PROVENANCE_FILE):
        raise RuntimeError("CSMAR 来源信息未绑定准备数据清单")
    return doc


def _verify_registered(path: Path) -> None:
    _reject_legacy_path(path)
    st = path.stat()
    doc = _manifest()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns, doc["manifest_sha256"])
    if key in _VERIFIED:
        return
    rel = path.resolve().relative_to(DATA.resolve()).as_posix()
    matches = [x for x in doc.get("files", []) if x.get("rel") == rel]
    if len(matches) != 1:
        raise RuntimeError(f"CSMAR 准备数据文件未登记：{rel}")
    ent = matches[0]
    if int(ent.get("bytes", -1)) != st.st_size or ent.get("sha256") != _sha256_file(path):
        raise RuntimeError(f"CSMAR 准备数据文件与清单不符：{rel}")
    _VERIFIED.add(key)


def verify_batch_manifest_binding(path: Path) -> None:
    """Verify the prepared-data manifest and an optional per-run manifest."""
    _verify_registered(path)
    mf = os.environ.get("CERTALPHA_BATCH_DATA_MANIFEST")
    if not mf:
        return
    mp = Path(mf)
    _reject_legacy_path(mp)
    doc = json.loads(mp.read_text(encoding="utf-8"))
    body = {k: v for k, v in doc.items() if k != "manifest_sha256"}
    calculated = hashlib.sha256(json.dumps(
        body, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    if doc.get("manifest_sha256") != calculated:
        raise RuntimeError("运行批次清单自校验失败")
    root = Path(doc.get("data_root", ""))
    _reject_legacy_path(root)
    rel = path.resolve().relative_to(root.resolve()).as_posix()
    ent = next((x for x in doc.get("files", []) if x.get("rel") == rel), None)
    if ent is None or ent.get("sha256") != _sha256_file(path):
        raise RuntimeError(f"运行批次清单未登记或哈希不符：{rel}")


def batch_data_manifest_hash() -> str:
    mf = os.environ.get("CERTALPHA_BATCH_DATA_MANIFEST")
    if mf:
        mp = Path(mf)
        _reject_legacy_path(mp)
        doc = json.loads(mp.read_text(encoding="utf-8"))
        body = {k: v for k, v in doc.items() if k != "manifest_sha256"}
        calculated = hashlib.sha256(json.dumps(
            body, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")).hexdigest()
        if doc.get("manifest_sha256") != calculated:
            raise RuntimeError("运行批次清单自校验失败")
        return str(doc.get("manifest_sha256", ""))
    return str(_manifest().get("manifest_sha256", ""))


def load_registered_parquet(path: Path, **kwargs) -> pd.DataFrame:
    verify_batch_manifest_binding(path)
    return pd.read_parquet(path, **kwargs)


def require_unlagged_market_prices() -> None:
    """Fail closed when a t-close execution protocol lacks price timing proof.

    This is a necessary timing check only. It does not establish that a
    same-close order is executable, or certify the universe, revisions or costs.
    """
    _manifest()
    doc = provenance()
    if (doc.get("asof_rule") != "after_close" or doc.get("market_price_lag_sessions") != 0
            or not doc.get("build_code_sha256") or not doc.get("source_manifest_file_sha256")):
        raise RuntimeError("收盘价时点未证明与执行协议一致：需要登记 after_close 和行情滞后 0 日；当前数据只能作探索")


def load_feature_manifest() -> dict:
    path = DATA / "feature_manifest.json"
    verify_batch_manifest_binding(path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_development_kline(end_date: str) -> tuple[dict[str, pd.DataFrame], pd.DatetimeIndex]:
    """Read registered CSMAR OHLCVA panels through the shared data gate."""
    end = pd.Timestamp(end_date)
    if end >= pd.Timestamp(FINAL_VAL_START):
        raise ValueError("K 线开发入口不允许读取保留区间")
    override = os.environ.get("PKU_KRONOS_PANEL")
    if override and Path(override).resolve() != (DATA / "panel_train").resolve():
        raise RuntimeError("PKU_KRONOS_PANEL 必须指向已登记的 CSMAR panel_train")
    panels = {name: load_panel("train", name).loc[:end]
              for name in ("open", "high", "low", "close", "volume", "amount")}
    idx = panels["close"].index
    if idx.empty:
        raise ValueError("指定日期之前没有 CSMAR K 线")
    for name, frame in panels.items():
        if not frame.index.equals(idx) or not frame.columns.equals(panels["close"].columns):
            raise ValueError(f"CSMAR K 线 {name} 的日期或股票列未对齐")
    return panels, idx


def load_panel(split: str, col: str) -> pd.DataFrame:
    if split not in {"train", "test"}:
        raise ValueError(f"split 仅支持 train|test：{split}")
    aliases = {"vol": "volume"}
    name = aliases.get(col, col)
    path = DATA / f"panel_{split}" / f"{name}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"CSMAR 准备面板缺字段 {split}/{name}: {path}")
    verify_batch_manifest_binding(path)
    return pd.read_parquet(path)


def development_forward_returns(close: pd.DataFrame, horizon: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cut the development window before forming forward-return labels.

    The last ``horizon`` rows have no label: their exit prices would lie
    beyond the development boundary. This prevents those prices from entering
    development scoring, but does not certify other stages of the pipeline.
    """
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("horizon 必须是正整数")
    if not isinstance(close.index, pd.DatetimeIndex):
        raise ValueError("收盘价索引必须是 DatetimeIndex")
    if not close.index.is_monotonic_increasing or not close.index.is_unique:
        raise ValueError("收盘价日期必须唯一且按升序排列")
    dev = close.loc[close.index < pd.Timestamp(FINAL_VAL_START)].copy()
    if dev.empty:
        raise ValueError("保留区间之前没有开发数据")
    future = dev.shift(-horizon).where(lambda x: x > 0)
    labels = future.div(dev.where(dev > 0)).sub(1.0)
    labels = labels.where(np.isfinite(labels))
    return dev, labels


def build_training_mask(close: pd.DataFrame, y: pd.DataFrame | None = None,
                        features: pd.DataFrame | None = None,
                        flag_limit_up: pd.DataFrame | None = None,
                        universe_member: pd.DataFrame | None = None,
                        is_tradable: pd.DataFrame | None = None) -> dict:
    """Keep evaluation eligibility separate from signal-time trading eligibility.

    ``label_valid`` describes a future observation and must never be used to
    select an order.  Callers requesting ``tradable`` must supply the prepared
    source state; a limit-up flag alone cannot prove tradability.
    """
    for name, frame in (("y", y), ("features", features),
                        ("flag_limit_up", flag_limit_up),
                        ("universe_member", universe_member),
                        ("is_tradable", is_tradable)):
        if frame is not None and (not frame.index.equals(close.index)
                                  or not frame.columns.equals(close.columns)):
            raise ValueError(f"{name} 与 close 面板未对齐")
    feature_valid = np.isfinite(close) & (close > 0)
    if features is not None:
        feature_valid &= np.isfinite(features)
    universe_valid = (universe_member.fillna(False).astype(bool)
                      if universe_member is not None else
                      pd.DataFrame(True, index=close.index, columns=close.columns))
    out = {"feature_valid": feature_valid, "universe_valid": universe_valid}
    if y is not None:
        out["label_valid"] = np.isfinite(y)
        out["eval_valid"] = feature_valid & out["label_valid"] & universe_valid
        out["train_valid"] = out["eval_valid"]
    if is_tradable is not None:
        trade_valid = is_tradable.fillna(False).astype(bool) & universe_valid
        if flag_limit_up is not None:
            trade_valid &= flag_limit_up.eq(0)
        out["trade_valid"] = trade_valid
        out["tradable"] = feature_valid & trade_valid
    elif flag_limit_up is not None:
        raise ValueError("交易掩码需要 CSMAR is_tradable；flag_limit_up 单独不足以证明可交易")
    return out


def coverage(signal: pd.DataFrame, y: pd.DataFrame,
             date_slice: slice | None = None) -> pd.Series:
    sig, lab = ((signal, y) if date_slice is None
                else (signal.loc[date_slice], y.loc[date_slice]))
    both = (np.isfinite(sig) & np.isfinite(lab)).sum(axis=1)
    denom = np.isfinite(lab).sum(axis=1)
    return (both / denom.replace(0, np.nan)).rename("coverage")


COVERAGE_RULE = (
    "coverage_t=#(signal finite and label finite)/#(label finite); "
    "CSMAR prepared universe; no fillna or backfill"
)


def coverage_protocol_hash() -> str:
    return hashlib.sha256(COVERAGE_RULE.encode("utf-8")).hexdigest()[:16]

