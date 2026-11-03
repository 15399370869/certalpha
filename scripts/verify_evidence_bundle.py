"""Verify a supplied frozen manifest; NEVER generate replacement expectations.

python scripts/verify_evidence_bundle.py --root BUNDLE --manifest FROZEN.json
Optionally pin the expected manifest byte hash with --manifest-sha256 HASH.
Exit 0 only for a complete match, 1 for failed verification, 2 for invalid input.
No files are written; redirect stdout explicitly if a report is required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certalpha.evidence_integrity import verify_manifest


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-sha256", help="trusted external SHA-256 of the frozen manifest bytes")
    args = parser.parse_args(argv)
    try:
        raw = Path(args.manifest).read_bytes()
        actual_manifest_hash = hashlib.sha256(raw).hexdigest()
        if args.manifest_sha256 is not None:
            if not re.fullmatch(r"[0-9a-f]{64}", args.manifest_sha256):
                raise ValueError("manifest-sha256 must be 64 lowercase hexadecimal characters")
            if actual_manifest_hash != args.manifest_sha256:
                raise ValueError("frozen manifest does not match the trusted external hash")
        frozen = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_object)
        result = verify_manifest(args.root, frozen)
        result["manifest_sha256"] = actual_manifest_hash
        result["manifest_hash_pinned"] = args.manifest_sha256 is not None
        print(json.dumps(result, ensure_ascii=True, indent=2))
        return 0 if result["passed"] else 1
    except (OSError, UnicodeError, ValueError) as exc:
        message = type(exc).__name__ if isinstance(exc, OSError) else str(exc)
        print(json.dumps({"passed": False, "errors": [{"kind": "invalid_input", "message": message}]}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
