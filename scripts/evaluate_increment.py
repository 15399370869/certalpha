"""Run paired factor-increment exploration from an explicit CSV/parquet and protocol."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from certalpha.incremental_evaluation import evaluate_increment, evaluate_ablation
from certalpha.trial_ledger import increment


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hyp-id", required=True, help="Registered exploratory hypothesis; consumes one budget unit")
    ap.add_argument("--registry", help="Existing dual-track registry path")
    ap.add_argument("--input", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--baseline", nargs="+", required=True)
    ap.add_argument("--candidate", required=True, nargs="+")
    ap.add_argument("--execution-panel", help="Parquet execution panel with native MultiIndex field/instrument columns")
    ap.add_argument("--execution-options", help="JSON keyword arguments for existing portfolio execution layer")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    output = Path(args.output)
    if output.exists():
        ap.error("Output already exists; use a new path to preserve experiment evidence")
    from certalpha import dual_track
    import uuid
    run_id = "increment_" + uuid.uuid4().hex
    dual_track.assert_run_entry(run_id, dual_track._now(), track="exploratory",
                                hyp_id=args.hyp_id, registry_path=args.registry)
    dual_track.consume_exploration_trial(args.hyp_id, run_id, registry_path=args.registry)
    trial = increment(label="paired increment: " + ",".join(args.candidate), event_type="incremental_evaluation",
                      trial_kind="exploration")
    try:
        frame = pd.read_parquet(args.input) if args.input.endswith(".parquet") else pd.read_csv(args.input)
        kwargs = {}
        if bool(args.execution_panel) != bool(args.execution_options):
            raise ValueError("Both execution panel and execution options must be supplied")
        if args.execution_panel:
            kwargs = {"execution_panel": pd.read_parquet(args.execution_panel),
                      "execution_options": json.loads(Path(args.execution_options).read_text(encoding="utf-8"))}
        for extra in (args.candidate if len(args.candidate) > 1 else []):
            dual_track.consume_exploration_trial(args.hyp_id, run_id + "_" + extra, registry_path=args.registry)
            increment(label="ablation: " + extra, event_type="incremental_evaluation", trial_kind="exploration")
        result = (evaluate_increment(frame, args.baseline, args.candidate[0], protocol, **kwargs)
                  if len(args.candidate) == 1 else evaluate_ablation(frame, args.baseline, args.candidate, protocol, **kwargs))
    except Exception as exc:
        result = {"status": "failed", "error": str(exc), "scope": protocol}
    result["trial_id"] = trial
    result["run_id"] = run_id
    result["hyp_id"] = args.hyp_id
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({"status": result["status"], "trial_id": trial, "output": str(output)}))
    return 1 if result["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
