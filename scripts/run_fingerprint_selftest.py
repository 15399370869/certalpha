#!/usr/bin/env python
"""Adversarial self-test for run_fingerprint; no pytest inventory mutation."""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from certalpha.run_fingerprint import (  # noqa: E402
    FingerprintError,
    build_run_certificate,
    canonical_json_bytes,
    verify_run_certificate,
)


def main() -> int:
    checks: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "certalpha").mkdir()
        (root / "scripts").mkdir()
        (root / "data").mkdir()
        (root / "certalpha" / "a.py").write_bytes(b"x=1\n")
        (root / "scripts" / "run.py").write_bytes(b"print('ok')\n")
        (root / "data" / "x.csv").write_bytes(b"d,v\n1,2\n")
        protocol = {"seed": 42, "thresholds": {"ic": 0.02}, "features": ["x", "y"]}
        cert = build_run_certificate(
            root, root / "data", protocol,
            code_scopes=["certalpha/**/*.py", "scripts/*.py"],
            data_scopes=["**/*.csv"],
        )
        checks.append(("clean certificate passes", verify_run_certificate(
            root, root / "data", cert, current_protocol=protocol)["passed"]))

        # Same byte length, different content: size/mtime-only checks would miss this.
        (root / "data" / "x.csv").write_bytes(b"d,v\n1,9\n")
        bad = verify_run_certificate(root, root / "data", cert, current_protocol=protocol)
        checks.append(("same-size data mutation rejected", not bad["passed"]))
        (root / "data" / "x.csv").write_bytes(b"d,v\n1,2\n")

        (root / "certalpha" / "new.py").write_bytes(b"z=3\n")
        bad = verify_run_certificate(root, root / "data", cert, current_protocol=protocol)
        checks.append(("added code file rejected", not bad["passed"]))
        (root / "certalpha" / "new.py").unlink()

        (root / "scripts" / "run.py").unlink()
        bad = verify_run_certificate(root, root / "data", cert, current_protocol=protocol)
        checks.append(("deleted code file rejected", not bad["passed"]))
        (root / "scripts" / "run.py").write_bytes(b"print('ok')\n")

        changed_protocol = {"seed": 43, "thresholds": {"ic": 0.02}, "features": ["x", "y"]}
        bad = verify_run_certificate(root, root / "data", cert, current_protocol=changed_protocol)
        checks.append(("protocol change rejected", not bad["passed"]))
        reordered = {"features": ["x", "y"], "thresholds": {"ic": 0.02}, "seed": 42}
        checks.append(("key order is canonical", verify_run_certificate(
            root, root / "data", cert, current_protocol=reordered)["passed"]))

        tampered = json.loads(json.dumps(cert))
        tampered["run_root_sha256"] = "0" * 64
        checks.append(("certificate tamper rejected", not verify_run_certificate(
            root, root / "data", tampered, current_protocol=protocol)["passed"]))
        try:
            canonical_json_bytes({"bad": math.nan})
            finite_rejected = False
        except FingerprintError:
            finite_rejected = True
        checks.append(("NaN protocol rejected", finite_rejected))

    failed = [name for name, passed in checks if not passed]
    print(json.dumps({"passed": not failed, "checks": checks, "failed": failed},
                     ensure_ascii=False, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
