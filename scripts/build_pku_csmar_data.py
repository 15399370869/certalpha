# -*- coding: utf-8 -*-
"""Build the PKU prepared dataset exclusively from the local CSMAR store."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from certalpha import csmar_loader  # noqa: E402
from certalpha.pit_data import get_panel  # noqa: E402
from certalpha.pku_factor_runtime import seed_expressions  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(4 * 1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def raw_store_snapshot(root: Path) -> dict:
    """Check raw parquet inventory and pin full hashes for this build.

    The existing raw manifest contains shortened hashes. Matching those hashes
    checks consistency, not the identity or authenticity of the data provider.
    """
    root = root.resolve()
    manifest_path = root / "manifest.json"
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    registered = {}
    for table in doc.get("tables", {}).values():
        for entry in table.get("files", []):
            rel = entry.get("file", "")
            # Some CSMAR tables are directory junctions to the historical
            # data_wind storage name. Validate the logical manifest path;
            # content hashes below bind the file actually read via the junction.
            if not rel or Path(rel).anchor or ".." in Path(rel).parts:
                raise RuntimeError(f"原始 CSMAR 清单路径无效: {rel!r}")
            if rel in registered or not re.fullmatch(r"[0-9a-f]{16,64}", str(entry.get("sha256", ""))):
                raise RuntimeError(f"原始 CSMAR 文件重复或指纹无效: {rel}")
            registered[rel] = entry["sha256"]
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*.parquet") if p.is_file()}
    if not registered or actual != set(registered):
        raise RuntimeError(f"原始 CSMAR 文件集与清单不一致: missing={sorted(set(registered)-actual)[:5]}, extra={sorted(actual-set(registered))[:5]}")
    hashes = {}
    physical_roots = set()
    for rel, prefix in sorted(registered.items()):
        path = root / rel
        physical_roots.add(str(path.resolve().parent.parent))
        digest = sha256_file(path)
        if not digest.startswith(prefix):
            raise RuntimeError(f"原始 CSMAR 文件指纹不一致: {rel}")
        hashes[rel] = digest
    aggregate = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":"))
                               .encode("utf-8")).hexdigest()
    return {"manifest_sha256": sha256_file(manifest_path),
            "full_file_hashes_sha256": aggregate, "file_count": len(hashes),
            "physical_table_roots": sorted(physical_roots)}


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)


def apply_a_share_scope(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Keep only daily CSMAR A-share market types, without filling gaps.

    Markettype: 1 Shanghai A, 4 Shenzhen A, 16 ChiNext, 32 STAR, 64 Beijing A.
    B shares (2/8), unknown types and missing rows are not A-share observations.
    The market_type panel remains available for auditing the exclusion.
    """
    market_type = frames["market_type"]
    eligible = market_type.isin({1, 4, 16, 32, 64})
    result = {}
    for name, frame in frames.items():
        if not frame.index.equals(market_type.index) or not frame.columns.equals(market_type.columns):
            raise ValueError(f"市场类型与 {name} 的日期或证券列未对齐")
        if name == "market_type":
            result[name] = frame.copy()
        elif name in {"is_tradable", "universe_member"}:
            result[name] = frame.fillna(False).astype(bool) & eligible
        else:
            result[name] = frame.where(eligible)
    return result


def feature_frames(open_: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame,
                   close: pd.DataFrame, volume: pd.DataFrame,
                   amount: pd.DataFrame):
    ret = close.pct_change(fill_method=None)
    vol_change = volume.pct_change(fill_method=None)
    safe_amount = amount.where(amount > 0)
    daily_range = (high - low) / close.replace(0, np.nan)
    close_location = (close - low) / (high - low).replace(0, np.nan)
    body = (close - open_) / (high - low).replace(0, np.nan)
    gap = open_ / close.shift(1) - 1.0

    yield "ret_1", ret
    yield "gap_1", gap
    yield "range_1", daily_range
    yield "close_location_1", close_location
    yield "body_1", body
    for window in (5, 10, 20, 60):
        yield f"momentum_{window}", close / close.shift(window) - 1.0
        yield f"volatility_{window}", ret.rolling(window, min_periods=window).std()
        yield f"range_mean_{window}", daily_range.rolling(window, min_periods=window).mean()
        yield f"volume_relative_{window}", volume / volume.rolling(
            window, min_periods=window).mean() - 1.0
        yield f"amount_relative_{window}", amount / amount.rolling(
            window, min_periods=window).mean() - 1.0
    for window in (10, 20, 60):
        yield f"price_volume_corr_{window}", ret.rolling(
            window, min_periods=window).corr(vol_change)
    yield "amihud_20", (ret.abs() / safe_amount).rolling(20, min_periods=20).mean()
    yield "volume_volatility_20", vol_change.rolling(20, min_periods=20).std()


def canonical_manifest(files: list[dict]) -> dict:
    body = {
        "schema": "certalpha-pku-csmar-manifest-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "files": sorted(files, key=lambda x: x["rel"]),
    }
    body["manifest_sha256"] = hashlib.sha256(json.dumps(
        body, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    return body


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2018-01-02")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--universe", default="all", choices=["all", "hs300", "zz1000", "a500"])
    parser.add_argument("--asof-rule", default="before_open", choices=["before_open", "after_close"],
                        help="after_close 使用同日收盘行情；不同口径应输出到独立目录")
    parser.add_argument("--out", default=str(REPO / "data" / "pku_csmar"))
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()

    build_sources = [Path(__file__).resolve(), REPO / "certalpha" / "csmar_loader.py",
                     REPO / "certalpha" / "pit_data.py", REPO / "certalpha" / "pku_factor_runtime.py"]
    build_hashes = {p.relative_to(REPO).as_posix(): sha256_file(p) for p in build_sources}
    raw_root = Path(csmar_loader.CSMAR_DIR).resolve()
    raw_snapshot = raw_store_snapshot(raw_root)

    out = Path(args.out).resolve()
    if re.search(r"(?i)task[-_ ]*\d+_data", str(out).replace("\\", "/").lower()):
        raise SystemExit("拒绝输出到旧 retired_source 数据路径")
    if out.exists() and args.replace:
        shutil.rmtree(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"输出目录非空：{out}；使用 --replace 显式重建")
    out.mkdir(parents=True, exist_ok=True)

    fields = ["open", "high", "low", "close", "volume", "amount", "market_type",
              "is_one_price_limit_up", "is_one_price_limit_down",
              "is_tradable", "universe_member"]
    print(f"[CSMAR] load {args.start}..{args.end} universe={args.universe}", flush=True)
    panel = get_panel(fields, args.universe, args.start, args.end,
                      asof_rule=args.asof_rule, adjustment="csmar_total_return")
    frames = apply_a_share_scope({name: panel.field(name) for name in fields})
    renamed = {
        "is_one_price_limit_up": "flag_limit_up",
        "is_one_price_limit_down": "flag_limit_down",
    }
    for name, frame in frames.items():
        target = renamed.get(name, name)
        if target.startswith("flag_"):
            frame = frame.astype("float32")
        write_parquet(frame, out / "panel_train" / f"{target}.parquet")
    # A separate holdout view is available for consumers that require a split.
    holdout_start = pd.Timestamp("2023-08-08")
    for name, frame in frames.items():
        target = renamed.get(name, name)
        sub = frame.loc[frame.index >= holdout_start]
        if target.startswith("flag_"):
            sub = sub.astype("float32")
        write_parquet(sub, out / "panel_test" / f"{target}.parquet")

    base = {k: frames[k] for k in ("open", "high", "low", "close", "volume", "amount")}
    families = {"price": [], "risk": [], "liquidity": [], "interaction": []}
    for name, frame in feature_frames(base["open"], base["high"], base["low"],
                                      base["close"], base["volume"], base["amount"]):
        write_parquet(frame.astype("float32"), out / "features" / f"{name}.parquet")
        if name.startswith(("ret", "gap", "momentum", "body", "close_location")):
            families["price"].append(name)
        elif name.startswith(("volatility", "range")):
            families["risk"].append(name)
        elif name.startswith(("volume", "amount", "amihud")):
            families["liquidity"].append(name)
        else:
            families["interaction"].append(name)

    feature_manifest = {
        "schema": "certalpha-pku-csmar-features-v1",
        "source_provider": "CSMAR",
        "families": families,
        "feature_count": sum(map(len, families.values())),
        "discipline": "features use CSMAR market panels only; labels are built at runtime",
    }
    (out / "feature_manifest.json").write_text(
        json.dumps(feature_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    candidates = pd.DataFrame(seed_expressions())
    data_anchor = csmar_loader.csmar_data_anchor()
    candidates["data_hash"] = data_anchor
    for rel in ["factory/candidates.parquet",
                "nested/fold1/factory/candidates.parquet",
                "nested/fold2/factory/candidates.parquet",
                "nested/fold3/factory/candidates.parquet"]:
        write_parquet(candidates, out / rel)

    if any(sha256_file(p) != build_hashes[p.relative_to(REPO).as_posix()] for p in build_sources):
        raise RuntimeError("准备数据期间构建源码发生变化，拒绝封存；请使用新的输出目录重建")
    if raw_store_snapshot(raw_root) != raw_snapshot:
        raise RuntimeError("准备数据期间原始 CSMAR 文件发生变化，拒绝封存")
    provenance = {
        "schema": "certalpha-pku-csmar-v1",
        "source_provider": "CSMAR",
        "raw_root": str(raw_root),
        "source_manifest_anchor": data_anchor,
        "source_manifest_file_sha256": sha256_file(raw_root / "manifest.json"),
        "raw_snapshot": raw_snapshot,
        "build_code_sha256": build_hashes,
        "pit_data_version": panel.metadata.get("pit_data_version"),
        "quality_screen_use": panel.metadata.get("quality_screen_use"),
        "pit_known_limits": panel.metadata.get("known_limits", []),
        "source_package_manifest": str(raw_root / "source_packages.json"),
        "date_range": [args.start, args.end],
        "universe": args.universe,
        "security_scope": {"source": "CSMAR TRD_Dalyr.Markettype",
                           "included_codes": [1, 4, 16, 32, 64],
                           "excluded_codes": [2, 8],
                           "unknown_or_missing": "excluded for that date",
                           "rule": "daily market type intersected with requested universe; no forward fill",
                           "market_type_asof_rule": args.asof_rule},
        "adjustment": "CSMAR TRD_Dalyr.Adjprcwd close; same-day Adjprcwd/Clsprc factor applied to OHLC",
        "asof_rule": args.asof_rule,
        "market_price_lag_sessions": 1 if args.asof_rule == "before_open" else 0,
        "retired_inputs": [],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")

    entries = []
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            entries.append({"rel": path.relative_to(out).as_posix(),
                            "bytes": path.stat().st_size,
                            "sha256": sha256_file(path)})
    manifest = canonical_manifest(entries)
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "out": str(out),
                      "files": len(entries), "features": feature_manifest["feature_count"],
                      "manifest_sha256": manifest["manifest_sha256"]},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

