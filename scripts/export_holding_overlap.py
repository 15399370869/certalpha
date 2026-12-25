"""Export read-only, integer-cent holdings at frozen rebalance executions."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/account_continuation_20261210/dashboard_v1"
OUT = ROOT / "webapp-ui/src/data/holdingOverlap20261209.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(ref, field="sha256"):
    raw = Path(ref["path"]).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == ref[field], f"Fingerprint mismatch: {ref['path']}")
    return json.loads(raw)


def export(base=BASE):
    delivery = json.loads((base / "delivery.json").read_bytes())
    records = delivery["records"]
    contract = checked(delivery["historical_contract"])
    accepted = checked(records["ledger_acceptance.json"])["accounts"]
    equity = checked(records["daily_equity_cents.json"])
    summary = checked(records["replay_summary.json"])
    require(summary["status"] == "REPLAY_COMPLETED" and summary["formal_forward_evidence"] is False
            and summary["valuation_day"] == "2026-12-09", "Wrong replay")
    factors = {f["id"]: f for f in contract["factors"]}
    require(len(factors) == len(accepted) == len(contract["factors"]) == 455, "Unexpected roster")
    accounts, dates = {}, set()
    for ref in accepted:
        key = ref["account"]
        body = checked(ref, "file_sha256")
        j, f = body["journal"], factors[key]
        require(key not in accounts and body["account"] == key and j["complete"] is True
                and j["sha256"] == ref["sha256"] and body["formal_forward_evidence"] is False
                and f["direction"] == 1, f"Invalid historical account: {key}")
        daily = {r["date"]: r for r in j["daily"]}
        snapshots = {}
        for execution in j["days"]:
            if execution["signal_date"] not in summary["signals"]:
                continue
            date = execution["exec_date"]
            require(date not in snapshots, f"Duplicate execution: {key}/{date}")
            row = daily[date]
            positions = {}
            for p in j["positions"]:
                if p["date"] != date:
                    continue
                code, value = p["instrument"], p["market_value_cents"]
                require(code not in positions and type(value) is int and value >= 0, f"Invalid position: {key}/{date}")
                positions[code] = value
            nav = row["equity_cents"]
            require(nav == equity[date][key] and nav > 0 and sum(positions.values()) == row["market_value_cents"]
                    and nav == row["cash_cents"] + sum(positions.values()), f"Unreconciled NAV: {key}/{date}")
            snapshots[date] = {"nav": nav, "positions": {s: v for s, v in positions.items() if v > 0}}
        dates.update(snapshots)
        accounts[key] = {"expression": f["expression"], "snapshots": snapshots}
    return {"asOf": summary["valuation_day"], "dates": sorted(dates), "accounts": accounts,
            "acceptanceSha256": records["ledger_acceptance.json"]["sha256"],
            "contractSha256": delivery["historical_contract"]["sha256"]}


if __name__ == "__main__":
    data = export()
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(len(data["accounts"]), data["dates"], OUT.stat().st_size)
