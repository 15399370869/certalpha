"""Verify a completed tsfresh restricted-formula contrast bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from certalpha.tsfresh_formula_dsl import validate_feature_registry
from run_tsfresh_abcd_pilot import sha256_file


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
    registry = json.loads((run_dir / "feature_registry.json").read_text(encoding="utf-8"))
    validate_feature_registry(registry)
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    checks = {
        "completed": report.get("status") == "COMPLETED_POST_ABC_EXPLORATORY",
        "all_artifact_hashes_match": not mismatches,
        "registry_valid": True,
        "registry_covers_extracted_columns": (
            report["sample"]["registry_feature_count"]
            == report["sample"]["tsfresh_extracted_feature_count"]),
        "production_ohlcva_dsl_untouched": (
            report["dsl"]["production_ohlcva_dsl_modified"] is False),
        "identity_feature_exact": report["dsl"]["identity_feature_max_abs_difference"] == 0,
        "identity_prediction_exact": report["dsl"]["identity_prediction_max_abs_difference"] == 0,
        "sealed_holdout_not_accessed": report.get("sealed_holdout_accessed") is False,
    }
    ok = all(checks.values())
    print(json.dumps({"ok": ok, "checks": checks, "mismatches": mismatches,
                      "report_sha256": sha256_file(run_dir / "report.json")},
                     ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
