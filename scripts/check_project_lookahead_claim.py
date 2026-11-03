"""Evaluate whether a project-wide no-lookahead claim is currently admissible."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from certalpha.lookahead_certification import admission


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = admission(args.inventory)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"status": result["status"], "reasons": len(result["reasons"]),
                      "out": str(out)}, ensure_ascii=False))
    return 0 if result["authorized_claim"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
