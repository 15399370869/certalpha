"""Build the dated, read-only comparison from the accepted ledger and curated formula labels."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/account_continuation_20261210"
OUT = ROOT / "webapp-ui/src/data/factorReplay20261209.json"


def checked(reference):
    raw = Path(reference["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference["sha256"]:
        raise ValueError("Replay input fingerprint mismatch")
    return json.loads(raw)


def main():
    delivery = json.loads((BASE / "dashboard_v1/delivery.json").read_bytes())
    summary = checked(delivery["records"]["replay_summary.json"])
    assert summary["status"] == "REPLAY_COMPLETED" and summary["formal_forward_evidence"] is False
    contract = checked(delivery["historical_contract"])
    equity = checked(delivery["records"]["daily_equity_cents.json"])
    start, end = "2026-11-05", summary["valuation_day"]
    assert end == "2026-12-09"
    with (BASE / "factor_comparison/455个因子_表达式族群和收益.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    labels = {r["id"]: r for r in rows}
    records = []
    for factor in contract["factors"]:
        key = factor["id"]
        label = labels[key]
        assert label["expression"] == factor["expression"] and factor["direction"] == 1
        ret = equity[end][key] / equity[start][key] - 1
        assert abs(ret * 100 - float(label["区间净收益（%）"])) < 1e-8
        records.append(dict(id=key, source=label["来源"], family=label["经济族群（按公式解释）"],
                            expr=factor["expression"], meaning=label["高分含义补充"], ret=ret))
    keys = {r["id"] for r in records}
    assert len(rows) == len(keys) == len(records) == summary["settled_accounts"] == 455
    assert keys == labels.keys() == equity[start].keys() == equity[end].keys()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(dict(start=start, end=end, records=records), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
