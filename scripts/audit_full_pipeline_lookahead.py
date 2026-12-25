#!/usr/bin/env python
"""CLI for the complete prefix-replay/static/selection lookahead audit.

Example
-------
python scripts/audit_full_pipeline_lookahead.py ^
  --data data/panel.parquet ^
  --runner my_package.my_pipeline:replay_snapshot ^
  --static my_package/my_pipeline.py ^
  --selection-audit certalpha_runs/my_run/selection_audit.jsonl ^
  --run-id campaign-001 ^
  --out certalpha_runs/my_run/full_pipeline_lookahead.json

The runner must have signature ``runner(dataframe, as_of) -> PipelineSnapshot``.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from certalpha.full_pipeline_lookahead import (  # noqa: E402
    SelectionAuditTrail,
    audit_full_pipeline,
    runner_source_hash,
    scan_python_files,
)


def _load_callable(ref: str):
    if ":" not in ref:
        raise ValueError("--runner must be module.path:function")
    module_name, attr = ref.split(":", 1)
    obj = importlib.import_module(module_name)
    for name in attr.split("."):
        obj = getattr(obj, name)
    if not callable(obj):
        raise TypeError(f"runner is not callable: {ref}")
    return obj


def _load_data(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        data = pd.read_parquet(path)
    elif suffix == ".csv":
        data = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        raise ValueError("--data supports parquet/pq/csv")
    if not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(data.index, errors="raise")
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description="CertAlpha complete prefix replay audit")
    ap.add_argument("--data", required=True)
    ap.add_argument("--runner", required=True, help="module.path:function")
    ap.add_argument("--static", action="append", default=[],
                    help="Python source to scan; repeatable")
    ap.add_argument("--selection-audit", default="")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--n-probes", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261018)
    ap.add_argument("--min-history", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    runner = _load_callable(args.runner)
    dynamic = audit_full_pipeline(
        runner, _load_data(Path(args.data)), n_probes=args.n_probes,
        seed=args.seed, min_history=args.min_history, require_temporal_contract=True)
    dynamic["runner_source_hash"] = runner_source_hash(runner)
    static = scan_python_files(args.static) if args.static else {
        "verdict": "not_evaluated", "findings": [],
        "note": "no --static source supplied"}
    selection = ({"verdict": "not_evaluated", "note": "no selection audit supplied"}
                 if not args.selection_audit else
                 SelectionAuditTrail(args.selection_audit).post_holdout_changes(
                     args.run_id or None))

    components = {"dynamic": dynamic["verdict"], "static": static["verdict"],
                  "human_selection": selection["verdict"]}
    if any(v == "failed" for v in components.values()):
        verdict = "failed"
    elif all(v == "passed" for v in components.values()):
        verdict = "passed"
    else:
        verdict = "not_evaluated"
    report = {
        "schema": "certalpha-complete-lookahead-audit-v1",
        "verdict": verdict,
        "components": components,
        "dynamic_replay": dynamic,
        "static_scan": static,
        "human_selection_audit": selection,
        "end_to_end_no_lookahead_certified": False,
        "source_revision_authenticity": "NOT_ESTABLISHED_BY_THIS_COMMAND",
        "acceptance": (
            "PASS requires dynamic replay passed, static scan passed with no unresolved "
            "review items, and a valid human-selection chain with no post-holdout changes. "
            "This is scoped replay acceptance, NOT certification of authentic historical "
            "data vintages, external IO isolation, or all production model paths."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out), "verdict": verdict,
                      "components": components}, ensure_ascii=False))
    return 0 if verdict == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())

