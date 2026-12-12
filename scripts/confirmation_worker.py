#!/usr/bin/env python
"""Independent, one-shot worker for a preregistered confirmation contract."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from certalpha import dual_track  # noqa: E402
from certalpha._paths import ORIGIN_DIR  # noqa: E402
from certalpha.experiment_snapshot import current_experiment  # noqa: E402

ORIGIN = Path(ORIGIN_DIR)
from certalpha.confirmation_runtime import (  # noqa: E402
    ConfirmationRuntimeError, load_and_verify_job, seal_result_exclusive,
)
from certalpha.execution_authorization import (  # noqa: E402
    append_ledger, authorize_scope,
)
from certalpha.full_pipeline_lookahead import SelectionAuditTrail  # noqa: E402


def _inside(relative: str) -> Path:
    p = Path(str(relative).replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts:
        raise ConfirmationRuntimeError("合同审计路径必须是项目内相对路径")
    out = (ORIGIN / p).resolve()
    if not out.is_relative_to(ORIGIN.resolve()):
        raise ConfirmationRuntimeError("合同审计路径越出项目根")
    return out


def _result_line(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        if line.startswith("##WS_RESULT## "):
            return json.loads(line[len("##WS_RESULT## "):])
    return {"status": "failed", "execution_state": "infra_error",
            "evaluated": False, "error_class": "CONFIRM_CHILD_NO_RESULT",
            "reason": "独立确证子进程未返回结构化结果"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    token = os.environ.pop("CERTALPHA_HOLDOUT_TOKEN", "")
    experiment = current_experiment(Path(args.job).parent)
    if experiment is None:
        from certalpha.experiment_snapshot import launch_direct
        job_path = Path(args.job).resolve(strict=True)
        return launch_direct(__file__, job_path.parent, ["--job", str(job_path)], token=token)
    job, ctx = load_and_verify_job(args.job, repo_root=ORIGIN, code_root=ROOT)
    contract = ctx["contract"]
    # Validate development evidence before marking a holdout authorization as
    # STARTED. Missing material must not spend a one-shot confirmation chance.
    from certalpha.confirmation_evidence import load_confirmation_evidence
    load_confirmation_evidence(contract, ORIGIN)
    run_id = str(job["run_id"])
    run_dir = Path(job["workdir"])
    payload_dir = run_dir / "confirmation_payload"
    payload_dir.mkdir(parents=False, exist_ok=False)

    auth = contract["holdout_authorization"]
    ledger = _inside(str(auth["ledger_path"]))
    permit = authorize_scope(
        "holdout", token, dict(auth["protocol"]), ledger_path=ledger)
    token_fp = permit["token_fingerprint"]
    append_ledger(ledger, "AUTHORIZED", token_fp, scope="holdout",
                  run_id=run_id, contract_sha256=job["contract_sha256"])
    append_ledger(ledger, "STARTED", token_fp, scope="holdout",
                  run_id=run_id, contract_sha256=job["contract_sha256"])

    audit_rel = str(contract.get("selection_audit_path")
                    or "certalpha_runs/selection_audit.jsonl")
    selection_audit = SelectionAuditTrail(_inside(audit_rel))
    selection_audit.record_configuration(
        run_id, "confirmation_worker", {
            "formula": contract["canonical_expression"],
            "direction": contract["expected_sign"],
            "window": contract.get("parameters") or {},
            "threshold": contract["metrics_thresholds"],
            "universe": contract["universe"],
            "model": contract.get("model") or "formula_dsl",
            "cost": contract["cost_tradability"],
            "portfolio_rule": contract.get("portfolio_rule") or {},
        }, reason="frozen confirmation contract before holdout access")
    selection_audit.record_holdout_view(
        run_id, "confirmation_worker", scope="holdout",
        reason="one-shot preregistered confirmation",
        artifact_hash=ctx["certificate"]["data"]["root_sha256"])

    execution = contract["execution"]
    cmd = [sys.executable, str(ROOT / "scripts" / "_ws_run_factor.py"),
           "--mode", "confirm",
           "--factor-id", str(contract.get("factor_id") or job["hyp_id"]),
           "--name", str(contract.get("title") or job["hyp_id"]),
           "--expression", str(contract["expression"]),
           "--family", str(contract.get("family") or "price_volume"),
           "--hypothesis", str(contract["hypothesis"]),
           "--mechanism", str(contract.get("mechanism") or ""),
           "--workdir", str(payload_dir),
           "--data-source", str(execution["data_source"]),
           "--universe", str(execution["universe"]),
           "--start-date", str(execution["start_date"]),
           "--end-date", str(execution["end_date"])]
    cmd += ["--confirm-profile", str(execution["profile"])]
    cmd += ["--confirmation-job", str(Path(args.job).resolve())]
    cmd, child_env, _ = experiment.launch(cmd)
    child_env = {**child_env, "CERTALPHA_CONFIRM_WORKER": "1",
                 "CERTALPHA_CONFIRM_RUN_ID": run_id,
                 "CERTALPHA_HYP_REGISTRY": str(ctx["registry"])}
    started_ns = time.time_ns()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=child_env,
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    result = _result_line(proc.stdout)
    experiment.accept(result)
    selection_verdict = selection_audit.post_holdout_changes(run_id)
    if selection_verdict.get("verdict") != "passed":
        result.update(
            status="not_evaluated", evaluated=False,
            execution_state="authorization_error",
            error_class="POST_HOLDOUT_SELECTION_CHANGE",
            reason="holdout 查看后检测到研究选择变更或审计链异常；确证资格作废",
        )
    result.update({
        "track": "confirm", "exploratory": False,
        "evidence_state": "confirmed_read_only",
        "contract_sha256": job["contract_sha256"],
        "contract_version": dual_track.confirmation_entry(
            run_id, registry_path=str(ctx["registry"])).get("contract_version"),
        "worker": "independent_confirmation_worker_v1",
        "selection_audit": selection_verdict,
    })
    sealed_payload = {
        "schema": "certalpha-confirmation-result-v1",
        "run_id": run_id, "hyp_id": job["hyp_id"],
        "contract_sha256": job["contract_sha256"],
        "track": "confirm", "read_only": True,
        "worker_started_ns": started_ns, "worker_finished_ns": time.time_ns(),
        "child_returncode": proc.returncode,
        "child_stdout_sha256": hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest(),
        "child_stderr_sha256": hashlib.sha256(proc.stderr.encode("utf-8")).hexdigest(),
        "fingerprint_certificate_sha256": ctx["certificate"]["certificate_sha256"],
        "run_root_sha256": ctx["certificate"]["run_root_sha256"],
        "result": result,
    }
    sealed_path, sealed_sha = seal_result_exclusive(run_dir, sealed_payload)
    result["sealed_result"] = sealed_path.name
    result["sealed_result_sha256"] = sealed_sha
    dual_track.publish_confirmation_result(
        run_id, hyp_id=str(job["hyp_id"]),
        contract_sha256=str(job["contract_sha256"]),
        result_sha256=sealed_sha, status=str(result.get("status") or "failed"),
        registry_path=str(ctx["registry"]))
    append_ledger(ledger, "PUBLISHED", token_fp, scope="holdout",
                  run_id=run_id, result_sha256=sealed_sha)
    append_ledger(ledger, "CONSUMED", token_fp, scope="holdout", run_id=run_id)

    for line in proc.stdout.splitlines():
        if not line.startswith("##WS_RESULT## "):
            print(line)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, end="")
    print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False))
    return 0 if proc.returncode == 0 else proc.returncode or 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # fail closed; never fabricate a confirm result
        print(f"confirmation worker blocked: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        raise SystemExit(3)
