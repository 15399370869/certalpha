"""Operator CLI for local shadow candidate health, monitoring, rollback and backup.

Run under a separately provisioned operator OS principal for actual isolation.
This CLI itself cannot create that isolation.
"""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.production_candidate import CandidateRuntime

def main():
    p=argparse.ArgumentParser();p.add_argument('--db',type=Path,required=True)
    p.add_argument('--action',choices=['health','monitor','backup','rollback'],required=True)
    p.add_argument('--destination',type=Path);p.add_argument('--release-id')
    a=p.parse_args();r=CandidateRuntime(a.db)
    if a.action=='health':value=r.health()
    elif a.action=='monitor':value=r.monitor()
    elif a.action=='backup':
        if not a.destination:p.error('--destination required')
        value=r.backup(a.destination,role='release_operator')
    else:
        if not a.release_id:p.error('--release-id required')
        value=r.activate(a.release_id,role='release_operator')
    print(json.dumps(value,ensure_ascii=True,indent=2))
if __name__=='__main__':main()
