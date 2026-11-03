# -*- coding: utf-8 -*-
"""Run the LangGraph pilot with the fail-closed CSMAR exploration adapter."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from certalpha.accepted_factor_library import AcceptedFactorLibrary
from certalpha.csmar_exploration import CSMARExplorationConfig, CSMARExplorationEvaluator
from certalpha.evaluation_protocol import content_hash
from certalpha.manifests import code_hash_live
from certalpha import pku_data
from certalpha.langgraph_pilot import (
    PilotRuntime,
    ScriptedCandidateAgent,
    ScriptedHypothesisAgent,
    ScriptedReviewAgent,
)


HYPOTHESIS = {
    "mechanism": "短期拥挤交易和流动性补偿可能令过去20日相对强弱发生修正",
    "prediction": "过去20日相对收益较弱的股票，下一持有期收益排序可能更高",
    "observables": ["close"],
    "failure_conditions": [
        "按预注册方向调整后的探索样本日度截面 Rank IC 未通过阈值",
        "候选与已接受因子库的输出新颖度低于冻结阈值",
    ],
    "scope": {"market": "A-share", "frequency": "daily"},
}

SEED_ID = "github_qlib_alpha158_roc20"


def _load_exploration_seed(registry_root: Path | None = None) -> tuple[dict, str]:
    """Consume a licensed formula seed without loading any upstream Python."""
    root = registry_root or Path(__file__).resolve().parents[1] / "external_factor_registry"
    catalog = json.loads((root / "search_seed_catalog.json").read_text(encoding="utf-8"))
    if catalog.get("catalog_sha256") != content_hash({
            k: v for k, v in catalog.items() if k != "catalog_sha256"}):
        raise RuntimeError("external search seed catalog hash mismatch")
    matches = [item for item in catalog["seeds"] if item["candidate_id"] == SEED_ID]
    if len(matches) != 1:
        raise RuntimeError("external search seed is missing or duplicated")
    seed = matches[0]
    card = json.loads((root / "source_cards" / f"{SEED_ID}.json").read_text(encoding="utf-8"))
    if (card.get("source_card_sha256") != content_hash({
            k: v for k, v in card.items() if k != "source_card_sha256"}) or
            seed["source_card_sha256"] != card["source_card_sha256"] or
            seed["expression"] != card["candidate"]["expression"] or
            seed["direction"] != card["candidate"]["direction"] or
            seed["source_status"] != "EXTERNAL_UNVERIFIED" or
            seed["permitted_use"] != "exploration_search_start_only" or
            seed["license"] != "MIT"):
        raise RuntimeError("external search seed provenance or use boundary mismatch")
    candidate = {
        "candidate_id": seed["candidate_id"],
        "expression": seed["expression"],
        "direction": seed["direction"],
        "family": seed["family"],
        "source_status": seed["source_status"],
        "source_card_sha256": seed["source_card_sha256"],
        "search_seed_catalog_sha256": catalog["catalog_sha256"],
        "permitted_use": seed["permitted_use"],
    }
    return candidate, catalog["catalog_sha256"]


def _write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/langgraph_pilot_demo"),
    )
    parser.add_argument("--thread-id", default=None)
    args = parser.parse_args()
    exploration_seed, seed_catalog_sha256 = _load_exploration_seed()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    thread_id = args.thread_id or f"csmar-exploration-pilot-{stamp}"
    run_dir = args.output / thread_id
    run_dir.mkdir(parents=True, exist_ok=False)
    database = run_dir / "pilot.sqlite"
    accepted_library = AcceptedFactorLibrary(Path("accepted_factor_library"))
    accepted_outputs = accepted_library.load_all_outputs()
    accepted_expressions = {
        factor_id: accepted_library.get_card(factor_id)["expression"]
        for factor_id in accepted_outputs
    }
    # External outputs are baseline/dedup references only. They remain
    # EXTERNAL_UNVERIFIED and are not inserted into the accepted library.
    external_card_path = Path(
        "external_factor_registry/source_cards/github_qlib_alpha158_high0.json")
    external_card = json.loads(external_card_path.read_text(encoding="utf-8"))
    replay_root = Path("external_factor_registry")
    manifest = json.loads((replay_root / "csmar_replay/manifest.json").read_text(
        encoding="utf-8"))
    if manifest.get("manifest_sha256") != content_hash({
            k: v for k, v in manifest.items() if k != "manifest_sha256"}):
        raise RuntimeError("external replay manifest hash mismatch")
    replay_script = Path("scripts/replay_external_factor_candidates.py")
    if (not replay_script.is_file() or
            manifest.get("replay_script_sha256") !=
            hashlib.sha256(replay_script.read_bytes()).hexdigest()):
        raise RuntimeError("external replay entry script changed")
    runtime = manifest["protocol_binding"]["runtime"]
    if (runtime["code_hash"] != code_hash_live() or
            runtime["data_hash"] != pku_data.batch_data_manifest_hash()):
        raise RuntimeError("external replay binding is stale; rerun CSMAR replay")
    matches = [row for row in manifest["results"]
               if row["candidate_id"] == external_card["candidate"]["candidate_id"]
               and row["status"] == "computed"]
    if len(matches) != 1:
        raise RuntimeError("external baseline lacks one complete CSMAR replay result")
    row = matches[0]
    if row["expression_hash"] != external_card["semantic_identity"]["exact_hash"]:
        raise RuntimeError("external baseline expression identity mismatch")
    external_output_path = replay_root / row["output_relpath"]
    if (not external_output_path.is_file() or
            hashlib.sha256(external_output_path.read_bytes()).hexdigest()
            != row["output_sha256"]):
        raise RuntimeError("external baseline output hash mismatch")
    import pandas as pd
    reference_outputs = {**accepted_outputs,
                         external_card["candidate"]["candidate_id"]: pd.read_parquet(
                             external_output_path)}
    accepted_expressions[external_card["candidate"]["candidate_id"]] = \
        external_card["candidate"]["expression"]
    gate = json.loads(Path("profiles/pku_certalpha/novelty_gate_v2.json").read_text(
        encoding="utf-8"))
    request = {
        "accepted_expressions": accepted_expressions,
        "min_output_novelty": float(gate["selected"]["threshold"]),
        "novelty_calibration_sha256": gate["calibration_sha256"],
        "evidence_scope": "csmar_development_exploration_only",
    }
    agents = {
        "hypothesis_agent": ScriptedHypothesisAgent(HYPOTHESIS),
        "candidate_agent": ScriptedCandidateAgent([exploration_seed]),
        "review_agent": ScriptedReviewAgent(recommended_verdict="passed"),
        "evaluator": CSMARExplorationEvaluator(
            config=CSMARExplorationConfig(info_daily_ic=False),
            accepted_outputs=reference_outputs),
    }

    with PilotRuntime(database, **agents) as runtime:
        paused = runtime.start(
            thread_id,
            request,
            budget=2,
            max_candidate_attempts=2,
        )
        paused_snapshot = runtime.snapshot(thread_id)
    _write_json(run_dir / "01_paused_state.json", paused_snapshot)

    # Re-open the database to prove restart recovery before the human boundary.
    with PilotRuntime(database, **agents) as recovered:
        final = recovered.resume(
            thread_id,
            approve=True,
            reason="同意形成确证合同草案；不打开留出集，不视为因子有效",
            actor="csmar-pilot-operator",
        )
        final_snapshot = recovered.snapshot(thread_id)
    _write_json(run_dir / "02_final_state.json", final_snapshot)

    event_nodes = [row["node"] for row in final.get("events", [])]
    summary = {
        "schema_version": "certalpha-langgraph-csmar-pilot/1.0.0",
        "thread_id": thread_id,
        "status": "PASS" if final.get("outcome") == "eligible_for_confirmation_draft" else "FAIL",
        "paused_at": paused_snapshot["next"],
        "final_next": final_snapshot["next"],
        "candidate_attempts": final.get("candidate_attempt"),
        "selected_candidate_id": final.get("candidate", {}).get("candidate_id"),
        "search_seed_catalog_sha256": seed_catalog_sha256,
        "search_seed_source_status": exploration_seed["source_status"],
        "fixed_verdict": final.get("fixed_verdict"),
        "outcome": final.get("outcome"),
        "output_novelty": final.get("diversity_report", {}).get("output", {}).get("novelty"),
        "nearest_factor_id": final.get("diversity_report", {}).get("output", {}).get("nearest_factor_id"),
        "event_nodes": event_nodes,
        "database": str(database),
        "claim_boundary": (
            "This run is CSMAR development-sample exploration only. It is not independent "
            "historical evidence, forward evidence, or proof of executable alpha."
        ),
    }
    _write_json(run_dir / "00_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
