#!/usr/bin/env python
"""Adversarial self-test for enforced exploratory/confirmation isolation."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from certalpha import dual_track as dt  # noqa: E402
from certalpha.confirmation_runtime import (  # noqa: E402
    ConfirmationRuntimeError, bind_runtime_protocol, seal_result_exclusive,
    strict_contract_issues,
)
from certalpha.knowledge_model import expression_node_inventory  # noqa: E402


def _contract(run_id: str, variant: int = 1) -> dict:
    expression = "rank(close)" if variant == 1 else "rank(delay(close,1))"
    claim = {
        "claim_id": "K_AI", "claim_text": "candidate for confirmation",
        "claim_type": "AI_HYPOTHESIS", "claim_role": "OTHER",
        "paper_id": "", "pdf_sha256": "",
        "page_number": None, "section": "", "quote": "",
        "quote_offsets": None, "retrieval_score": 0.0,
        "entailment_label": "NOT_APPLICABLE", "human_review_status": "PENDING",
    }
    attributions = [{
        "node_key": node["node_key"], "node_text": node["node_text"],
        "claim_type": "AI_HYPOTHESIS", "claim_ids": ["K_AI"],
        "rationale": "adversarial runtime fixture", "requires_revalidation": True,
    } for node in expression_node_inventory(expression)]
    contract = {
        "hypothesis": "H", "expected_sign": "+1", "expression": expression,
        "canonical_expression": expression, "universe": "A500 PIT",
        "sample_window": {"start": "2020", "end": "2023"}, "data_version": "d1",
        "failure_criteria": ["ic_fail"],
        "fingerprints": {"code_sha256": "a" * 64, "config_sha256": "b" * 64,
                         "protocol_sha256": "c" * 64, "input_sha256": "d" * 64,
                         "certificate_path": "cert.json", "data_root": "data"},
        "allowed_manual_ops": ["cancel_only"], "run_id": run_id,
        "execution": {"mode": "confirm", "data_source": "csmar", "universe": "a500",
                      "start_date": "2020-01-01", "end_date": "2023-08-31",
                      "profile": "confirmation_pit_strict"},
        "holdout_authorization": {"protocol": {}, "ledger_path": "once.jsonl"},
        "knowledge_model": {
            "schema": "certalpha-knowledge-provenance-v1",
            "claims": [claim], "expression_attributions": attributions,
        },
        "knowledge_context": {
            "page_stores": {}, "nli_models": {},
            "human_review_ledger": "reviews.jsonl",
            "human_review_ledger_head_sha256": "0" * 64,
        },
    }
    bind_runtime_protocol(contract)
    return contract


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="track-v2-"))
    checks: list[tuple[str, bool]] = []
    try:
        reg = tmp / "registry.jsonl"
        ev = dt.register_hypothesis({
            "title": "E", "hypothesis": "H",
            "exploration_budget": {"max_trials": 2},
            "viewed_windows": ["2020/2022"],
        }, track="exploratory", registry_path=str(reg), hyp_id="EXP")
        start = (dt._parse_ts(ev["registered_at"]) + timedelta(seconds=1)).isoformat()
        for idx in (1, 2):
            dt.assert_run_entry(f"E{idx}", start, track="exploratory",
                                hyp_id="EXP", registry_path=str(reg))
            dt.consume_exploration_trial("EXP", f"E{idx}", registry_path=str(reg))
        try:
            dt.consume_exploration_trial("EXP", "E3", registry_path=str(reg))
            exhausted = False
        except dt.GateBlocked as exc:
            exhausted = exc.code == "exploration_budget_exhausted"
        checks.append(("exploration budget fails closed", exhausted))
        checks.append(("exploration cannot become OOS by naming",
                       dt.evidence_track("E1", registry_path=str(reg)) == "exploratory"))

        dt.register_hypothesis({"title": "C", "hypothesis": "H", "expected_output": "O"},
                               track="confirm", registry_path=str(reg), hyp_id="CONF")
        c1 = _contract("RUN-1")
        f1 = dt.freeze_contract("CONF", c1, registry_path=str(reg))
        c2 = _contract("RUN-1", variant=2)
        f2 = dt.freeze_contract("CONF", c2, registry_path=str(reg))
        try:
            dt.frozen_contract("CONF", f2["contract_sha256"],
                               registry_path=str(reg), strict_run_id=True)
            reused = False
        except dt.GateBlocked as exc:
            reused = exc.code == "run_id_reused_across_protocols"
        checks.append(("changed protocol requires new run id", reused))

        dt.register_hypothesis({"title": "C2", "hypothesis": "H", "expected_output": "O"},
                               track="confirm", registry_path=str(reg), hyp_id="CONF2")
        c3 = _contract("RUN-2")
        f3 = dt.freeze_contract("CONF2", c3, registry_path=str(reg))
        frozen_at = [json.loads(x) for x in reg.read_text(encoding="utf-8").splitlines()
                     if json.loads(x).get("contract_sha256") == f3["contract_sha256"]][0]["registered_at"]
        dt.assert_run_entry("RUN-2",
                            (dt._parse_ts(frozen_at) + timedelta(seconds=1)).isoformat(),
                            track="confirm", hyp_id="CONF2",
                            contract_sha256=f3["contract_sha256"], registry_path=str(reg))
        out_dir = tmp / "run2"
        out_dir.mkdir()
        _, digest = seal_result_exclusive(out_dir, {"status": "passed", "run": "RUN-2"})
        dt.publish_confirmation_result(
            "RUN-2", hyp_id="CONF2", contract_sha256=f3["contract_sha256"],
            result_sha256=digest, status="passed", registry_path=str(reg))
        checks.append(("published result is authoritative read-only",
                       dt.evidence_track("RUN-2", registry_path=str(reg)) ==
                       "confirmed_read_only"))
        try:
            seal_result_exclusive(out_dir, {"status": "changed"})
            overwrite = False
        except FileExistsError:
            overwrite = True
        checks.append(("sealed result cannot be overwritten", overwrite))
        try:
            dt.publish_confirmation_result(
                "RUN-2", hyp_id="CONF2", contract_sha256=f3["contract_sha256"],
                result_sha256="f" * 64, status="changed", registry_path=str(reg))
            republish = False
        except dt.GateBlocked as exc:
            republish = exc.code == "result_already_published"
        checks.append(("confirmation publish is append-once", republish))
        dt.register_hypothesis({"title": "C3", "hypothesis": "H", "expected_output": "O"},
                               track="confirm", registry_path=str(reg), hyp_id="CONF3")
        c4 = _contract("RUN-3")
        f4 = dt.freeze_contract("CONF3", c4, registry_path=str(reg))
        frozen4 = [json.loads(x) for x in reg.read_text(encoding="utf-8").splitlines()
                   if json.loads(x).get("contract_sha256") == f4["contract_sha256"]][0]
        start4 = (dt._parse_ts(frozen4["registered_at"])
                  + timedelta(seconds=1)).isoformat()

        def enter_same_run() -> str:
            try:
                dt.assert_run_entry(
                    "RUN-3", start4, track="confirm", hyp_id="CONF3",
                    contract_sha256=f4["contract_sha256"], registry_path=str(reg))
                return "won"
            except dt.GateBlocked as exc:
                return exc.code

        with ThreadPoolExecutor(max_workers=2) as pool:
            entry_outcomes = list(pool.map(lambda _x: enter_same_run(), range(2)))
        checks.append(("concurrent same run id has one winner",
                       sorted(entry_outcomes) == ["run_id_reused", "won"]))
        try:
            conflict = _contract("RUN-X")
            conflict["random_seed"] = 999
            bind_runtime_protocol(conflict)
            runtime_conflict = False
        except ConfirmationRuntimeError:
            runtime_conflict = True
        checks.append(("contract cannot contradict runtime profile", runtime_conflict))
        checks.append(("strict runtime fields required", not strict_contract_issues(c3)))
        bad = dict(c3)
        bad.pop("holdout_authorization")
        checks.append(("missing holdout authorization rejected",
                       "holdout_authorization" in strict_contract_issues(bad)))
        missing_knowledge = dict(c3)
        missing_knowledge.pop("knowledge_model")
        checks.append(("missing knowledge provenance rejected",
                       "knowledge_model" in strict_contract_issues(missing_knowledge)))
        missing_model_registry = dict(c3)
        missing_model_registry["knowledge_context"] = dict(c3["knowledge_context"])
        missing_model_registry["knowledge_context"].pop("nli_models")
        checks.append(("missing NLI model registry rejected",
                       "knowledge_context.nli_models" in
                       strict_contract_issues(missing_model_registry)))
        checks.append(("registry chain remains valid", dt.validate_registry(str(reg))["ok"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    failed = [name for name, ok in checks if not ok]
    print(json.dumps({"passed": not failed, "checks": checks, "failed": failed},
                     ensure_ascii=False, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
