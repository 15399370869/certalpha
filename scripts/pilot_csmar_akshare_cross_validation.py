"""Read-only CSMAR/AkShare current-value pilot for the cross-source gate.

The pilot saves raw query snapshots and normalized observations.  It does not
modify the production CSMAR panel and does not claim historical-vintage proof.
JoinQuant is intentionally reported as unavailable unless a separate licensed
export is later appended through the common JSONL contract.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from certalpha.data_cross_validation import (
    SourceObservation, build_validation_report, load_protocol, verify_report,
)


ROOT = Path(__file__).resolve().parent.parent


def canonical_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def load_csmar(symbols: list[str], start: str, end: str) -> pd.DataFrame:
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    frames = []
    for year in years:
        for path in sorted((ROOT / "data_csmar" / "TRD_Dalyr").glob(f"{year}_p*.parquet")):
            frame = pd.read_parquet(path)
            code = frame["Stkcd"].astype(str).str.zfill(6)
            day = pd.to_datetime(frame["Trddt"], errors="coerce")
            keep = code.isin(symbols) & day.between(pd.Timestamp(start), pd.Timestamp(end))
            if keep.any():
                part = frame.loc[keep].copy()
                part["symbol"] = code[keep].to_numpy()
                part["date"] = day[keep].dt.strftime("%Y-%m-%d").to_numpy()
                frames.append(part)
    if not frames:
        raise RuntimeError("no CSMAR pilot rows found")
    return pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"])


def load_akshare(symbol: str, start: str, end: str, *, backend: str) -> pd.DataFrame:
    try:
        import akshare as ak
    except ImportError as exc:
        raise RuntimeError("akshare is not installed in the optional validation environment") from exc
    if backend == "sina":
        exchange = "sh" if symbol.startswith(("5", "6", "9")) else "sz"
        frame = ak.stock_zh_a_daily(
            symbol=exchange + symbol, start_date=start.replace("-", ""),
            end_date=end.replace("-", ""), adjust="")
        required = {"date", "open", "high", "low", "close", "volume", "amount"}
        columns = {"date": "date", "open": "open", "high": "high", "low": "low",
                   "close": "close", "volume": "volume", "amount": "amount"}
    elif backend == "eastmoney":
        frame = ak.stock_zh_a_hist(
            symbol=symbol, period="daily", start_date=start.replace("-", ""),
            end_date=end.replace("-", ""), adjust="")
        required = {"日期", "开盘", "最高", "最低", "收盘", "成交量", "成交额"}
        columns = {"日期": "date", "开盘": "open", "最高": "high", "最低": "low",
                   "收盘": "close", "成交量": "volume_lot", "成交额": "amount"}
    else:
        raise RuntimeError(f"unsupported AKShare backend: {backend}")
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"AKShare schema drift for {symbol}: missing={sorted(missing)}")
    out = frame.rename(columns=columns).copy()
    out["symbol"] = symbol
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    return out.sort_values("date")


def timestamp_for(day: str) -> str:
    return f"{day}T15:00:00+08:00"


def observation(raw: dict, *, source: str, upstream: str, endpoint: str,
                symbol: str, day: str, field: str, value, unit: str,
                raw_sha: str, code_sha: str, retrieved: str,
                source_vintage_id: str | None) -> SourceObservation:
    payload = {
        "source": source, "upstream_provider": upstream,
        "source_endpoint": endpoint, "security_id": symbol,
        "field": field, "effective_at": timestamp_for(day),
        "available_at": timestamp_for(day), "query_asof": timestamp_for(day),
        "retrieved_at_utc": retrieved, "normalized_value": value,
        "unit": unit, "adjustment": "raw", "report_period": None,
        "revision_id": None, "source_vintage_id": source_vintage_id,
        "vintage_evidence_kind": "current_query",
        "raw_response_sha256": raw_sha, "adapter_code_sha256": code_sha,
        "immutable_snapshot": True, "authoritative": False,
        "usage": "validation_only",
    }
    payload["observation_id"] = digest({
        "source": source, "symbol": symbol, "day": day, "field": field,
        "raw_sha": raw_sha,
    })[:24]
    return SourceObservation.from_mapping(payload, protocol=raw["protocol"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", default="600000,000001,000002")
    parser.add_argument("--start", default="2026-09-07")
    parser.add_argument("--end", default="2026-09-11")
    parser.add_argument("--akshare-backend", choices=["sina", "eastmoney"],
                        default="sina")
    parser.add_argument("--out", default="certalpha_runs/data_cross_validation_20261023/pilot_v1")
    args = parser.parse_args()
    symbols = [s.strip().zfill(6) for s in args.symbols.split(",") if s.strip()]
    protocol = load_protocol()
    out = Path(args.out)
    snapshots = out / "source_snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    retrieved = datetime.now(timezone.utc).isoformat()
    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    csmar = load_csmar(symbols, args.start, args.end)
    csmar_records = csmar.to_dict(orient="records")
    csmar_sha = digest(csmar_records)
    (snapshots / "csmar_query.json").write_bytes(canonical_bytes(csmar_records))
    manifest_path = ROOT / "data_csmar" / "manifest.json"
    csmar_vintage = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    ak_frames = []
    for symbol in symbols:
        ak_frames.append(load_akshare(symbol, args.start, args.end,
                                      backend=args.akshare_backend))
    akshare = pd.concat(ak_frames, ignore_index=True)
    ak_records = akshare.to_dict(orient="records")
    ak_sha = digest(ak_records)
    (snapshots / f"akshare_{args.akshare_backend}_query.json").write_bytes(
        canonical_bytes(ak_records))
    csmar_idx = csmar.set_index(["symbol", "date"])
    ak_idx = akshare.set_index(["symbol", "date"])
    common = csmar_idx.index.intersection(ak_idx.index).sort_values()
    if len(common) == 0:
        raise RuntimeError("CSMAR and AKShare pilot have no common rows")
    mapping = {
        "open": ("Opnprc", "open", "CNY_PER_SHARE", 1.0),
        "high": ("Hiprc", "high", "CNY_PER_SHARE", 1.0),
        "low": ("Loprc", "low", "CNY_PER_SHARE", 1.0),
        "close": ("Clsprc", "close", "CNY_PER_SHARE", 1.0),
        "volume": ("Dnshrtrd", ("volume_lot" if args.akshare_backend == "eastmoney"
                                  else "volume"), "SHARE",
                   (100.0 if args.akshare_backend == "eastmoney" else 1.0)),
        "amount": ("Dnvaltrd", "amount", "CNY", 1.0),
    }
    rows: list[SourceObservation] = []
    context = {"protocol": protocol}
    for symbol, day in common:
        left, right = csmar_idx.loc[(symbol, day)], ak_idx.loc[(symbol, day)]
        for field, (c_col, a_col, unit, a_scale) in mapping.items():
            rows.append(observation(
                context, source="CSMAR_LOCAL", upstream="CSMAR",
                endpoint="data_csmar/TRD_Dalyr", symbol=symbol, day=day,
                field=field, value=float(left[c_col]), unit=unit,
                raw_sha=csmar_sha, code_sha=code_sha, retrieved=retrieved,
                source_vintage_id=csmar_vintage,
            ))
            rows.append(observation(
                context,
                source=("AKSHARE_SINA" if args.akshare_backend == "sina"
                        else "AKSHARE_EASTMONEY"),
                upstream=("SINA" if args.akshare_backend == "sina" else "EASTMONEY"),
                endpoint=("ak.stock_zh_a_daily(adjust='')" if args.akshare_backend == "sina"
                          else "ak.stock_zh_a_hist(adjust='')"),
                symbol=symbol, day=day,
                field=field, value=float(right[a_col]) * a_scale, unit=unit,
                raw_sha=ak_sha, code_sha=code_sha, retrieved=retrieved,
                source_vintage_id=None,
            ))
    observations_path = out / "observations.jsonl"
    observations_path.write_text("".join(
        json.dumps(row.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
        for row in rows), encoding="utf-8")
    report = build_validation_report(rows, protocol=protocol)
    verify_report(report)
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    acquisition = {
        "schema": "certalpha.cross-source-acquisition/v1",
        "retrieved_at_utc": retrieved,
        "symbols": symbols, "start": args.start, "end": args.end,
        "csmar_status": "CURRENT_SNAPSHOT_CAPTURED",
        "akshare_status": "CURRENT_SNAPSHOT_CAPTURED",
        "akshare_backend": args.akshare_backend,
        "joinquant_status": "NOT_RUN_REQUIRES_LICENSED_JQDATA_EXPORT",
        "historical_vintage_claim": False,
        "production_csmar_modified": False,
        "report_sha256": report["report_sha256"],
    }
    acquisition["acquisition_sha256"] = digest(acquisition)
    (out / "acquisition.json").write_text(
        json.dumps(acquisition, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"], "historical_vintages":
        report["authenticated_historical_vintages"],
        "common_security_days": len(common),
        "comparisons": report["comparison_count"],
        "joinquant": acquisition["joinquant_status"], "out": str(out),
    }, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
