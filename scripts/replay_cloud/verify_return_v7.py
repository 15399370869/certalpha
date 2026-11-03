#!/usr/bin/env python3
"""Small cloud/local wrapper for v7 package verification; performs no scoring."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from certalpha.replay_package import ReplayPackageError  # noqa: E402
from certalpha.replay_publish import (ReplayPublicationError,
                                      attest_return_package)  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zip", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--expect-zip-sha256", required=True,
                   help="out-of-band SHA printed by collect_replay_v7.py")
    args = p.parse_args(argv)
    try:
        report = attest_return_package(
            args.zip, args.manifest, expected_zip_sha256=args.expect_zip_sha256)
    except (ReplayPackageError, ReplayPublicationError, OSError, ValueError) as exc:
        print(f"VERIFY-V7-FAIL: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
