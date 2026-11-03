#!/usr/bin/env python
"""Build or verify a CertAlpha code/data/protocol fingerprint certificate."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from certalpha.run_fingerprint import (  # noqa: E402
    build_run_certificate,
    protocol_payload_from_config,
    verify_run_certificate,
)


def _read_json(path: str) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="hash current bytes and write a frozen certificate")
    build.add_argument("--repo-root", default=str(ROOT))
    build.add_argument("--data-root", required=True)
    build.add_argument("--protocol-json", required=True)
    build.add_argument("--out", required=True)
    build.add_argument(
        "--follow-data-junctions", action="store_true",
        help="follow directory junctions below data-root and hash target bytes by logical path")
    snapshot = sub.add_parser(
        "snapshot-protocol", help="export a complete OrchestratorConfig protocol payload")
    snapshot.add_argument("--profile", default="confirmation_pit_strict")
    snapshot.add_argument("--universe", default="a500")
    snapshot.add_argument("--start-date", default="2015-01-01")
    snapshot.add_argument("--end-date", default="2023-08-31")
    snapshot.add_argument("--asof-rule", default="after_close")
    snapshot.add_argument("--adjustment", default="csmar_total_return")
    snapshot.add_argument("--availability-lag", type=int, default=0)
    snapshot.add_argument("--label-horizon", type=int, default=5)
    snapshot.add_argument("--holdout-start", default="2023-09-01")
    snapshot.add_argument("--out", required=True)
    verify = sub.add_parser("verify", help="recompute and compare; never updates the certificate")
    verify.add_argument("--repo-root", default=str(ROOT))
    verify.add_argument("--data-root", required=True)
    verify.add_argument("--protocol-json", required=True)
    verify.add_argument("--certificate", required=True)
    args = parser.parse_args()

    if args.command == "snapshot-protocol":
        from certalpha.orchestrator import config_from_profile

        cfg = config_from_profile(args.profile,
                                  holdout_start=args.holdout_start)
        from certalpha.factor_contract import DATA_SOURCE_FIELDS
        contract_path = ROOT / "docs" / "pit_field_contract_v1.json"
        contract = (json.loads(contract_path.read_text(encoding="utf-8"))
                    if contract_path.is_file() else None)
        payload = protocol_payload_from_config(cfg, extra={
            "profile": args.profile,
            "data_query": {
                "universe": args.universe,
                "start": args.start_date,
                "end": args.end_date,
                "asof_rule": args.asof_rule,
                "adjustment": args.adjustment,
                "availability_lag": args.availability_lag,
                "fields": sorted(DATA_SOURCE_FIELDS["csmar"]),
            },
            "label": {
                "horizon_trading_days": args.label_horizon,
                "timing": "next_open",
            },
            "point_in_time_data_contract": "pit-field-contract-v1",
            "point_in_time_data_contract_payload": contract,
        })
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"passed": True, "protocol": str(out), "profile": args.profile},
                         ensure_ascii=False, indent=2))
        return 0

    if args.command == "build":
        certificate = build_run_certificate(
            args.repo_root, args.data_root, _read_json(args.protocol_json),
            follow_data_directory_links=args.follow_data_junctions)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(certificate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "passed": True,
            "certificate": str(out),
            "run_root_sha256": certificate["run_root_sha256"],
            "certificate_sha256": certificate["certificate_sha256"],
            "code_files": certificate["code"]["n_files"],
            "data_files": certificate["data"]["n_files"],
        }, ensure_ascii=False, indent=2))
        return 0

    certificate = _read_json(args.certificate)
    result = verify_run_certificate(
        args.repo_root,
        args.data_root,
        certificate,
        current_protocol=_read_json(args.protocol_json),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
