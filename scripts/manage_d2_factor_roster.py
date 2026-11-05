"""Initialize or revise a hash-bound D2 factor roster without updating metrics."""
import argparse
import json
import re
from pathlib import Path

from certalpha.d2_factor_roster import change, create, validate
from certalpha.public_factor_catalog import file_sha


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-manifest', type=Path, required=True)
    ap.add_argument('--roster', type=Path, required=True)
    ap.add_argument('--action', choices=('init', 'include', 'exclude'), required=True)
    ap.add_argument('--factor-id')
    ap.add_argument('--reason')
    args = ap.parse_args()
    manifest = json.loads(args.input_manifest.read_text(encoding='utf-8'))
    ids = manifest['feature_contract']['feature_ids']
    manifest_hash = file_sha(args.input_manifest)
    if args.action == 'init':
        if args.factor_id or args.reason: raise ValueError('init has no factor or reason')
        roster = create(ids, manifest_hash)
    else:
        if not args.factor_id or not args.reason: raise ValueError('factor and reason are required')
        roster = change(json.loads(args.roster.read_text(encoding='utf-8')),
                        ids, manifest_hash, args.action, args.factor_id, args.reason)
    validate(roster, ids, manifest_hash)
    args.roster.parent.mkdir(parents=True, exist_ok=True)
    # New version is written as a separate file. An existing version is never replaced.
    stem = re.sub(r'\.v\d+$', '', args.roster.stem)
    path = args.roster if args.action == 'init' else args.roster.with_name(
        f'{stem}.v{roster["version"]}{args.roster.suffix}')
    with path.open('x', encoding='utf-8') as stream:
        json.dump(roster, stream, ensure_ascii=False, indent=2)
    print(json.dumps(dict(path=str(path), version=roster['version'],
                          active_factors=len(roster['active_factor_ids']), sha256=roster['sha256'])))


if __name__ == '__main__': main()
