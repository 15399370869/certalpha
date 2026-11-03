#!/usr/bin/env python3
"""Local verifier for a returned PKU cloud-run folder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--return-dir", required=True)
    ap.add_argument("--expected-input-manifest", required=True)
    args = ap.parse_args()
    root = Path(args.return_dir)
    event_path = root / "cloud_events.json"
    if not event_path.is_file():
        raise SystemExit("FAIL: cloud_events.json missing")
    event = json.loads(event_path.read_text(encoding="utf-8"))
    expected = json.loads(Path(args.expected_input_manifest).read_text(encoding="utf-8"))
    errors = []
    if event.get("status") != "success":
        errors.append("cloud job was not successful")
    if event.get("input_manifest_sha256") != expected.get("manifest_sha256"):
        errors.append("input manifest hash mismatch")
    if len(event.get("events") or []) != 3:
        errors.append("expected alpha-select, ML and manifest stages")
    if any(e.get("exit_code") != 0 for e in event.get("events") or []):
        errors.append("one or more cloud stages failed")
    print(json.dumps({"status": "pass" if not errors else "fail", "errors": errors, "return_dir": str(root)}, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
