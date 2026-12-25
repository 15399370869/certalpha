"""Create a new external-market staging version from captured inputs.

spec JSON: {"plan": {...}, "captures": [{"path":..., ...}], "evidence": [...]}
Paths in the spec resolve relative to the spec directory. Never overwrites a run.
"""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certalpha.external_market import create_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding='utf-8'))
    for cap in spec['captures']:
        cap['path'] = str((args.spec.parent / cap['path']).resolve())
        cap['wire_paths'] = [str((args.spec.parent / p).resolve()) for p in cap.get('wire_paths', [])]
    for item in spec.get('evidence', []):
        item['path'] = str((args.spec.parent / item['path']).resolve())
    report = create_bundle(args.out, spec['plan'], spec['captures'], evidence=spec.get('evidence', []))
    print(json.dumps({k: report[k] for k in ('status', 'binding_sha256', 'expected_security_days', 'complete_security_days', 'production_use_allowed')}, indent=2))


if __name__ == '__main__':
    main()
