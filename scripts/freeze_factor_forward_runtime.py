"""Copy the exact local runtime before registering prospective accounts."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    files=list((ROOT/'certalpha').rglob('*.py'))
    files += [ROOT/'scripts'/n for n in ['factor_forward_daily.py','collect_shsz_current_states.py',
        'collect_forward_market.py','assemble_forward_market.py','report_factor_forward_accounts.py']]
    files += [ROOT/'profiles/pku_certalpha/evaluation_protocol_registry_v1.json']
    extra=ROOT/'docs/evidence/corporate_action_rounding_v1/policy_registry.json'
    if extra.exists():files.append(extra)
    import hashlib
    manifest={}
    for path in files:
        rel=path.relative_to(ROOT);dest=a.out/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        data=path.read_bytes();dest.write_bytes(data);manifest[str(rel)]=hashlib.sha256(data).hexdigest()
    (a.out/'runtime_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({'runtime':str(a.out.resolve()),'files':len(manifest)}))


if __name__=='__main__':main()
