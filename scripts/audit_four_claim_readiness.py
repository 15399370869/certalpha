"""Audit claim prerequisites without loading sealed market values or promoting claims."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def inspect(root: Path) -> dict:
    refs = {
        "candidate_protocol": "profiles/pku_certalpha/candidate_isolation_campaign_v1.json",
        "candidate_code": "scripts/run_candidate_isolation_campaign.py",
        "candidate_certificate": "certalpha_runs/dual_isolation_candidate/candidate_v1_20261023/candidate_model_isolation_certificate.json",
        "provenance": "data/pku_csmar_after_close_dev_v6/provenance.json",
        "local_holdout_log": "certalpha_runs/dual_isolation/holdout_access_log.json",
        "global_consumption_registry": ".holdout_seals/holdout_consumption_registry.json",
        "acceptance_draft": "profiles/pku_certalpha/four_claim_acceptance_draft_v1.json",
        "portfolio_smoke": "certalpha_runs/audits/claims_readiness_portfolio_20261023.json",
    }
    documents, bindings = {}, {}
    for key, rel in refs.items():
        p = root / rel
        if not p.is_file():
            bindings[key] = {"path": rel, "status": "MISSING"}
            continue
        raw = p.read_bytes()
        bindings[key] = {"path": rel, "sha256": hashlib.sha256(raw).hexdigest()}
        if p.suffix == ".json":
            documents[key] = json.loads(raw.decode("utf-8-sig"))
    cert = documents.get("candidate_certificate", {})
    provenance = documents.get("provenance", {})
    log = documents.get("local_holdout_log", {})
    return {
        "schema": "certalpha.four-claim-readiness/v1",
        "kind": "prerequisite_audit_not_effect_validation",
        "bindings": bindings,
        "claims": {
            "candidate_model_effective": {
                "status": "NOT_ESTABLISHED",
                "observed_metrics": cert.get("validation_metrics"),
                "blockers": ["pilot shares one historical market window", "coverage and turnover computed over full evaluation window", "creation timestamps are execution chronology, not historical as-of snapshots", "no equal-budget random/heuristic paired comparison", "10 training and 10 validation candidates do not establish adequate power"]
            },
            "net_profit": {
                "status": "NOT_ESTABLISHED",
                "separate_smoke_configuration": documents.get("portfolio_smoke", {}).get("configuration"),
                "separate_smoke_result": documents.get("portfolio_smoke", {}).get("result"),
                "blockers": ["isolation predictions have no bound frozen-strategy execution evidence", "standalone momentum smoke is not the Ridge strategy and cannot substitute for it"]
            },
            "complete_pit_correctness": {
                "status": "NOT_ESTABLISHED",
                "registered_known_limits": provenance.get("pit_known_limits", ["provenance missing"]),
                "blockers": ["source hashes prove bytes, not historical availability", "scope-wide source vintage and full-pipeline prefix verification required"]
            },
            "final_holdout_passed": {
                "status": "NOT_EVALUATED",
                "local_log": log,
                "global_registry_entries": len(documents.get("global_consumption_registry", {})),
                "blockers": ["local empty log does not prove the dataset was never exposed through another chain", "no frozen final execution contract and final result", "exposure mapping requires source lineage; unrelated historic seals are not proof of contamination"]
            }
        },
        "allowed_strong_claims": [],
        "holdout_values_read_by_this_audit": False
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = inspect(ROOT)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({"report": str(args.out), "claims": {k:v["status"] for k,v in result["claims"].items()}}, ensure_ascii=False))

if __name__ == "__main__":
    main()
