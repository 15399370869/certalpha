"""Export an auditable JoinQuant validation bundle from an authorized account.

The script is intentionally validation-only. It records raw provider output,
API parameters, SDK version, retrieval time and SHA256 for every file; it does
not transform or merge values into the CSMAR research dataset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "profiles" / "pku_certalpha" / "joinquant_export_protocol_v1.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_frame(path: Path, frame: pd.DataFrame) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=True, encoding="utf-8-sig")
    return {"path": path.name, "rows": int(len(frame)),
            "columns": [str(x) for x in frame.columns],
            "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _price_observations(price: pd.DataFrame, *, raw_sha256: str,
                        retrieved_at_utc: str) -> list[dict[str, Any]]:
    """Normalize raw JQData prices to the existing comparison contract."""
    table = price.reset_index()
    time_name = next((name for name in ("time", "date", "datetime", "level_0", "index")
                      if name in table.columns), None)
    code_name = next((name for name in ("code", "security", "level_1")
                      if name in table.columns), None)
    if time_name is None or code_name is None:
        raise RuntimeError("JQData get_price output lacks an identifiable time/code grain")
    adapter_sha = sha256_file(Path(__file__))
    observations: list[dict[str, Any]] = []
    field_map = {
        "open": ("open", "CNY_PER_SHARE"),
        "high": ("high", "CNY_PER_SHARE"),
        "low": ("low", "CNY_PER_SHARE"),
        "close": ("close", "CNY_PER_SHARE"),
        "volume": ("volume", "SHARE"),
        "money": ("amount", "CNY"),
        "paused": ("is_suspended", "BOOLEAN"),
    }
    for _, row in table.iterrows():
        date = pd.Timestamp(row[time_name]).date().isoformat()
        effective = f"{date}T15:00:00+08:00"
        security = str(row[code_name]).split(".")[0]
        for source_field, (field, unit) in field_map.items():
            if source_field not in table or pd.isna(row[source_field]):
                continue
            value: Any = row[source_field]
            if field == "is_suspended":
                value = bool(int(value))
            else:
                value = float(value)
            identity = f"JOINQUANT_NATIVE|{security}|{field}|{effective}|{value}"
            observations.append({
                "observation_id": hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24],
                "source": "JOINQUANT_NATIVE",
                "upstream_provider": "JQDATA",
                "source_endpoint": "jqdatasdk.get_price(fq=None,panel=False)",
                "security_id": security,
                "field": field,
                "effective_at": effective,
                "available_at": effective,
                "query_asof": effective,
                "retrieved_at_utc": retrieved_at_utc,
                "normalized_value": value,
                "unit": unit,
                "adjustment": "raw",
                "report_period": None,
                "revision_id": None,
                "source_vintage_id": None,
                "vintage_evidence_kind": "current_query",
                "raw_response_sha256": raw_sha256,
                "adapter_code_sha256": adapter_sha,
                "immutable_snapshot": True,
                "authoritative": False,
                "usage": "validation_only",
            })
    return observations


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                            for row in rows), encoding="utf-8")
    return {"path": path.name, "rows": len(rows), "bytes": path.stat().st_size,
            "sha256": sha256_file(path)}


def _fundamental_query(jq: Any, securities: list[str]) -> Any:
    fields = [
        jq.valuation.code, jq.valuation.market_cap, jq.valuation.pe_ratio,
        jq.valuation.pb_ratio, jq.income.total_operating_revenue,
        jq.income.net_profit, jq.balance.total_assets,
        jq.balance.total_liability,
    ]
    return jq.query(*fields).filter(jq.valuation.code.in_(securities))


def export_bundle(jq: Any, *, securities: list[str], start_date: str,
                  end_date: str, asof_dates: list[str], indexes: list[str],
                  industries: list[str], out: Path,
                  protocol_path: Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=False)
    retrieved_at_utc = datetime.now(timezone.utc).isoformat()
    calls: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []

    price_params = {
        "security": securities, "start_date": start_date,
        "end_date": end_date, "frequency": "daily",
        "fields": protocol["price"]["fields"], "skip_paused": False,
        "fq": None, "panel": False,
    }
    price = jq.get_price(**price_params)
    files.append(write_frame(out / "price_unadjusted.csv", price))
    calls.append({"api_name": "get_price", "parameters": price_params,
                  "output": files[-1]["path"]})
    normalized_prices = write_jsonl(
        out / "observations_joinquant_price.jsonl",
        _price_observations(price, raw_sha256=files[-1]["sha256"],
                            retrieved_at_utc=retrieved_at_utc))

    extras_params = {"info": "is_st", "security_list": securities,
                     "start_date": start_date, "end_date": end_date,
                     "df": True}
    is_st = jq.get_extras(**extras_params)
    files.append(write_frame(out / "is_st.csv", is_st))
    calls.append({"api_name": "get_extras", "parameters": extras_params,
                  "output": files[-1]["path"]})

    index_rows: list[dict[str, str]] = []
    for asof in asof_dates:
        for index in indexes:
            for code in jq.get_index_stocks(index, date=asof):
                index_rows.append({"asof_date": asof, "index": index, "code": code})
            calls.append({"api_name": "get_index_stocks",
                          "parameters": {"index_symbol": index, "date": asof},
                          "output": "index_members.csv"})
    files.append(write_frame(out / "index_members.csv", pd.DataFrame(index_rows)))

    industry_rows: list[dict[str, str]] = []
    for asof in asof_dates:
        for industry in industries:
            for code in jq.get_industry_stocks(industry, date=asof):
                industry_rows.append({"asof_date": asof, "industry": industry,
                                      "code": code})
            calls.append({"api_name": "get_industry_stocks",
                          "parameters": {"industry_code": industry, "date": asof},
                          "output": "industry_members.csv"})
    files.append(write_frame(out / "industry_members.csv", pd.DataFrame(industry_rows)))

    fundamentals: list[pd.DataFrame] = []
    for asof in asof_dates:
        query = _fundamental_query(jq, securities)
        frame = jq.get_fundamentals(query, date=asof).copy()
        frame.insert(0, "asof_date", asof)
        fundamentals.append(frame)
        calls.append({"api_name": "get_fundamentals",
                      "parameters": {"date": asof, "securities": securities,
                                     "fields": protocol["fundamentals"]["fields"]},
                      "output": "fundamentals_asof.csv"})
    files.append(write_frame(out / "fundamentals_asof.csv",
                             pd.concat(fundamentals, ignore_index=True)
                             if fundamentals else pd.DataFrame()))

    listing_params = {"types": ["stock"], "date": None}
    listing = jq.get_all_securities(**listing_params)
    if securities:
        listing = listing.reindex([code for code in securities if code in listing.index])
    files.append(write_frame(out / "listing_and_delisting.csv", listing))
    calls.append({"api_name": "get_all_securities", "parameters": listing_params,
                  "output": files[-1]["path"]})

    manifest = {
        "schema": "certalpha.joinquant-cross-validation-export-manifest/v1",
        "status": "RAW_PROVIDER_EXPORT",
        "provider": "JoinQuant/JQData",
        "sdk_version": str(getattr(jq, "__version__", "unknown")),
        "python_version": sys.version,
        "exported_at_utc": retrieved_at_utc,
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "security_count": len(securities),
        "date_range": [start_date, end_date],
        "asof_dates": asof_dates,
        "api_calls": calls,
        "raw_files": files,
        "derived_validation_files": [normalized_prices],
        "credentials_recorded": False,
        "research_input_mutated": False,
        "claim_boundary": protocol["claim_boundary"],
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    return manifest | {"manifest_file_sha256": sha256_file(manifest_path)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--securities", nargs="+", required=True,
                        help="JoinQuant codes, e.g. 600000.XSHG 000001.XSHE")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--asof-dates", nargs="+", required=True)
    parser.add_argument("--indexes", nargs="+", default=["000905.XSHG"])
    parser.add_argument("--industries", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    user, password = os.environ.get("JQDATA_USER"), os.environ.get("JQDATA_PASSWORD")
    if not user or not password:
        raise SystemExit("set JQDATA_USER and JQDATA_PASSWORD; credentials are never logged")
    try:
        import jqdatasdk as jq
    except ImportError as exc:
        raise SystemExit("jqdatasdk is required in the licensed export environment") from exc
    jq.auth(user, password)
    result = export_bundle(
        jq, securities=args.securities, start_date=args.start, end_date=args.end,
        asof_dates=args.asof_dates, indexes=args.indexes,
        industries=args.industries, out=Path(args.out),
    )
    print(json.dumps({"status": result["status"],
                      "manifest_file_sha256": result["manifest_file_sha256"],
                      "out": args.out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
