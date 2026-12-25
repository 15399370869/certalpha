"""Reconcile every frozen GA proposal; never infer missing statistical inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "certalpha_runs/tsfresh_stability_search_20261023/v1"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit(run_dir: Path) -> tuple[list[dict], dict]:
    prereg_path = run_dir / "00_preregistration_snapshot.json"
    audit_path = run_dir / "ga_search_audit.json"
    report_path = run_dir / "training_report.json"
    hash_path = run_dir / "artifact_hashes.json"
    frozen_hashes = json.loads(hash_path.read_text(encoding="utf-8"))
    for name in (prereg_path.name, audit_path.name, report_path.name):
        if digest(run_dir / name) != frozen_hashes[name]:
            raise ValueError(f"frozen artifact changed: {name}")
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    runs = json.loads(audit_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    seeds = prereg["protocol"]["ga"]["seeds"]
    if [run["seed"] for run in runs] != seeds:
        raise ValueError("GA seed roster differs from preregistration")
    rows: list[dict] = []
    for run in runs:
        seed = run["seed"]
        attempts = run["attempts"]
        result = run["result"]
        if len(attempts) != result["proposal_attempt_count"]:
            raise ValueError(f"proposal count mismatch for seed {seed}")
        counted = Counter(attempt["status"] for attempt in attempts)
        if (counted["EVALUATED"] != result["evaluated_attempt_count"]
                or counted["REJECTED_ENGINEERING"] != result["engineering_rejection_count"]
                or sum(counted.values()) != len(attempts)):
            raise ValueError(f"GA outcome denominator mismatch for seed {seed}")
        for ordinal, attempt in enumerate(attempts, start=1):
            row = {
                "attempt_id": f"seed-{seed}-proposal-{ordinal:04d}",
                "seed": seed,
                "proposal_ordinal": ordinal,
                "expression": attempt["expression"],
                "status": attempt["status"],
                "ast_hash": attempt.get("ast_hash"),
                "canonical_expression": attempt.get("canonical_expression"),
                "reward": attempt.get("reward"),
                "direction": attempt.get("direction"),
                "raw_fold_rankic": attempt.get("raw_fold_rankic"),
                "directed_fold_rankic": attempt.get("directed_fold_rankic"),
                "worst_fold_rankic": attempt.get("worst_fold_rankic"),
                "fold_std": attempt.get("fold_std"),
                "penalties": attempt.get("penalties"),
                "missing_share": attempt.get("missing_share"),
                "node_count": attempt.get("node_count"),
                "engineering_failure_reason": attempt.get("reason"),
                "parent_candidates": None,
                "generation_index": None,
                "parentage_status": "NOT_RECORDED_IN_FROZEN_V1",
                "source_ga_audit_sha256": frozen_hashes[audit_path.name],
                "source_training_protocol_sha256": prereg["protocol_sha256"],
                "source_input_sha256": {
                    key: value["sha256"]
                    for key, value in prereg["allowed_input_files"].items()
                },
            }
            rows.append(row)
    totals = Counter(row["status"] for row in rows)
    expected = report["search"]
    if (len(rows) != expected["proposal_attempt_count"]
            or totals["EVALUATED"] != expected["evaluated_attempt_count"]
            or totals["REJECTED_ENGINEERING"] != expected["engineering_rejection_count"]):
        raise ValueError("candidate population does not reconcile with frozen report")
    unique = {row["ast_hash"] for row in rows if row["ast_hash"]}
    registered = datetime.fromisoformat(
        prereg["protocol"]["registered_at_utc"].replace("Z", "+00:00"))
    completed = datetime.fromisoformat(report["completed_at_utc"])
    chronology_valid = registered <= completed
    gap = {
        "schema": "certalpha.tsfresh-candidate-statistical-input-audit/v1",
        "status": "POPULATION_RECONCILED_STATISTICAL_INPUT_INCOMPLETE",
        "scope": "frozen development GA proposals only; not an independent evaluation",
        "proposal_attempt_count": len(rows),
        "evaluated_attempt_count": totals["EVALUATED"],
        "engineering_rejection_count": totals["REJECTED_ENGINEERING"],
        "distinct_evaluated_ast_count": len(unique),
        "registration_chronology": {
            "protocol_registered_at_utc": registered.astimezone(timezone.utc).isoformat(),
            "training_completed_at_utc": completed.astimezone(timezone.utc).isoformat(),
            "registered_before_training_completion": chronology_valid,
            "interpretation": ("timestamp order is consistent" if chronology_valid
                               else "protocol states registration after training completion; do not claim contemporaneous preregistration without independent timestamp evidence"),
        },
        "statistical_inputs": {
            "complete_candidate_identity_roster": True,
            "all_failures_retained_in_denominator": True,
            "per_candidate_aligned_daily_ic_series": False,
            "per_candidate_aligned_net_return_series": False,
            "per_candidate_trade_journal": False,
            "parent_candidates_and_generation_index": False,
        },
        "allowed_inference_now": "search budget and engineering-failure accounting",
        "forbidden_inference_now": [
            "candidate-level FDR corrected significance",
            "Deflated Sharpe Ratio",
            "Probability of Backtest Overfitting",
            "White or bootstrap Reality Check",
            "independent effectiveness or cost-adjusted profitability",
        ],
        "reason": "The frozen GA log stores five inner-fold average RankIC values, not an aligned daily IC/net-return panel for every attempted candidate; rejected formulas have no defined portfolio return. Parentage was not logged.",
        "source_artifact_sha256": {
            name: frozen_hashes[name]
            for name in (prereg_path.name, audit_path.name, report_path.name)
        },
    }
    return rows, gap


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite candidate audit: {args.out}")
    rows, gap = audit(args.run_dir.resolve())
    args.out.mkdir(parents=True)
    roster = args.out / "all_proposals.jsonl"
    with roster.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    gap["roster_sha256"] = digest(roster)
    (args.out / "statistical_input_status.json").write_text(
        json.dumps(gap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), **gap}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
