"""Verify the stability-search training bundle and prospective contract."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from run_tsfresh_abcd_pilot import sha256_file


def _canonical_hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    args = parser.parse_args()
    run_dir = Path(args.run_dir).resolve()
    hashes = json.loads((run_dir / "artifact_hashes.json").read_text(encoding="utf-8"))
    mismatches = {}
    for name, expected in hashes.items():
        path = run_dir / name
        actual = sha256_file(path) if path.is_file() else None
        if actual != expected:
            mismatches[name] = {"expected": expected, "actual": actual}
    report = json.loads((run_dir / "training_report.json").read_text(encoding="utf-8"))
    access = json.loads((run_dir / "training_access_log.json").read_text(encoding="utf-8"))
    shortlist = json.loads((run_dir / "candidate_shortlist.json").read_text(encoding="utf-8"))
    models = json.loads((run_dir / "frozen_model_bundle.json").read_text(encoding="utf-8"))
    contract = json.loads((run_dir / "prospective_forward_contract.json").read_text(encoding="utf-8"))
    contract_core = {key: value for key, value in contract.items()
                     if key != "contract_sha256"}
    checks = {
        "training_completed_but_forward_not_evaluated": (
            report.get("status") == "MODEL_FROZEN_FORWARD_NOT_EVALUATED"),
        "all_artifact_hashes_match": not mismatches,
        "forbidden_prior_outer_files_not_opened": not access["forbidden_files_opened"],
        "prospective_forward_values_not_opened": (
            access["prospective_forward_values_opened"] is False
            and models["prospective_forward_values_read"] is False),
        "shortlist_nonempty_and_count_bound": (
            0 < shortlist["formula_count"] <= 20
            and shortlist["formula_count"] == len(shortlist["formulas"])),
        "baseline_model_shape_valid": (
            len(models["baseline"]["feature_names"])
            == len(models["baseline"]["coefficients"])),
        "candidate_model_shape_valid": (
            len(models["candidate"]["feature_names"])
            == len(models["candidate"]["coefficients"])),
        "forward_contract_hash_valid": (
            contract["contract_sha256"] == _canonical_hash(contract_core)),
        "forward_waits_for_not_yet_present_data": (
            contract["status"] == "REGISTERED_WAITING_NOT_YET_PRESENT_DATA"
            and contract["current_result"] == "NOT_EVALUATED"),
        "minimum_forward_length_126": (
            contract["forward_interval"]["minimum_signal_dates"] == 126),
    }
    ok = all(checks.values())
    print(json.dumps({
        "ok": ok, "checks": checks, "mismatches": mismatches,
        "training_report_sha256": sha256_file(run_dir / "training_report.json"),
        "contract_sha256": contract["contract_sha256"],
    }, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
