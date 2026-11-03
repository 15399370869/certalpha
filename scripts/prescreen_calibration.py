#!/usr/bin/env python
"""Write a diagnostic synthetic calibration report to a new file."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.prescreen_calibration import run_synthetic_calibration

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", required=True)
args = parser.parse_args()
report = run_synthetic_calibration()
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("x", encoding="utf-8") as stream:
    json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
print(json.dumps({"out": str(out.resolve()), "protocol_ref": report["protocol_ref"],
                  "results": [{k: row[k] for k in ("scenario", "runs", "counts", "pass_rate", "wilson_95_percent_interval")}
                              for row in report["results"]]}, ensure_ascii=False, indent=2))
