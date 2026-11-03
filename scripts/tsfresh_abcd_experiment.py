"""Register the tsfresh A/B/C/D experiment without touching market values."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from certalpha.tsfresh_abcd import build_experiment_plan, verify_experiment_plan


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-manifest-sha256", required=True)
    parser.add_argument("--split-manifest-sha256", required=True)
    parser.add_argument("--baseline-feature-manifest-sha256", required=True)
    parser.add_argument("--code-sha256", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    plan = build_experiment_plan(
        data_manifest_sha256=args.data_manifest_sha256,
        split_manifest_sha256=args.split_manifest_sha256,
        baseline_feature_manifest_sha256=args.baseline_feature_manifest_sha256,
        code_sha256=args.code_sha256,
    )
    verify_experiment_plan(plan)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(json.dumps({"status": plan["status"], "ga_status": plan["ga_status"],
                      "plan_sha256": plan["plan_sha256"], "out": str(out)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
