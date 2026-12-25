"""Build a content-bound CSMAR/JQData/AKShare cross-validation report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from certalpha.data_cross_validation import (
    build_validation_report, load_observations_jsonl, load_protocol,
    verify_report,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--observations", required=True,
                        help="Normalized immutable source observations (JSONL)")
    parser.add_argument("--protocol", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol or None)
    observations = load_observations_jsonl(args.observations, protocol=protocol)
    report = build_validation_report(observations, protocol=protocol)
    verify_report(report)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "historical_vintages": report["authenticated_historical_vintages"],
        "comparisons": report["comparison_count"],
        "disagreements": report["disagreement_count"],
        "report_sha256": report["report_sha256"],
        "out": str(out),
    }, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
