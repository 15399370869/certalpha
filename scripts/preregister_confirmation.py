#!/usr/bin/env python
"""Freeze a strict confirmation contract before any confirmation execution.

The one-time holdout token is read from CERTALPHA_HOLDOUT_TOKEN or an
interactive hidden prompt.  Only its SHA-256 is stored in the contract.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from certalpha import dual_track  # noqa: E402
from certalpha.confirmation_runtime import (  # noqa: E402
    bind_runtime_protocol, strict_contract_issues, verify_contract_fingerprints,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract-json", required=True)
    parser.add_argument("--hyp-id", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--expected-output", default="通过全部冻结判据或按失败判据淘汰")
    parser.add_argument("--registry", default="certalpha_runs/hyp_registry.jsonl")
    args = parser.parse_args()
    contract = json.loads(Path(args.contract_json).read_text(encoding="utf-8"))
    runtime = bind_runtime_protocol(contract)
    token = os.environ.get("CERTALPHA_HOLDOUT_TOKEN") or getpass.getpass(
        "一次性 holdout token（不会落盘）: ")
    if len(token) < 24:
        raise SystemExit("token 至少 24 个字符；请使用密码管理器生成的随机值")
    auth = contract.setdefault("holdout_authorization", {})
    protocol = auth.setdefault("protocol", {})
    protocol["boundary"] = {
        "authorized_capabilities": ["holdout_read"],
        "explicitly_denied": ["final_read"],
    }
    protocol["gates_authorization"] = {
        "capability_token_sha256": {
            "holdout_read": hashlib.sha256(token.encode("utf-8")).hexdigest(),
        }
    }
    auth.setdefault("ledger_path", "certalpha_runs/confirmation_execution_once.jsonl")
    issues = strict_contract_issues(contract)
    if issues:
        raise SystemExit(f"严格合同缺字段: {issues}")
    verify_contract_fingerprints(contract, ROOT)
    registry = (ROOT / args.registry).resolve()
    if not registry.is_relative_to(ROOT.resolve()):
        raise SystemExit("registry 必须位于项目内")
    dual_track.register_hypothesis({
        "title": args.title,
        "hypothesis": str(contract.get("hypothesis") or ""),
        "expected_output": args.expected_output,
    }, track="confirm", registry_path=str(registry), hyp_id=args.hyp_id)
    frozen = dual_track.freeze_contract(
        args.hyp_id, contract, registry_path=str(registry))
    print(json.dumps({
        "passed": True,
        "hyp_id": args.hyp_id,
        "run_id": contract["run_id"],
        "contract_version": frozen["contract_version"],
        "contract_sha256": frozen["contract_sha256"],
        "token_sha256": hashlib.sha256(token.encode("utf-8")).hexdigest(),
        "runtime_protocol_sha256": contract["execution"]["runtime_protocol_sha256"],
        "runtime_protocol": runtime,
        "next": "POST /api/workspace/runs with factor identity + holdoutToken",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
