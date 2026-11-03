"""One command for the current frozen paper-account pipeline; verifies all code."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime,timezone
import os

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--active',type=Path,default=ROOT/'certalpha_runs/factor_forward_accounts_20261103_v1/active.json')
    p.add_argument('--status',action='store_true');a=p.parse_args()
    active=json.loads(a.active.read_text(encoding='utf-8'));base=a.active.parent
    runtime=(base/active['runtime']).resolve();campaign=(base/active['campaign']).resolve()
    manifest=json.loads((runtime/'runtime_manifest.json').read_text(encoding='utf-8'))
    for rel,expected in manifest.items():
        if hashlib.sha256((runtime/rel).read_bytes()).hexdigest()!=expected:raise ValueError('frozen runtime changed: '+rel)
    contract=json.loads((campaign/'contract.json').read_text(encoding='utf-8'))
    if contract['sha256']!=active['contract_sha256']:raise ValueError('active contract mismatch')
    cmd=[sys.executable,'-u',str(runtime/'scripts/factor_forward_daily.py'),'status' if a.status else 'tick','--root',str(campaign)]
    if not a.status:
        cmd+=['--collect','--csmar',str(ROOT/'data_csmar'),'--deps',active['baostock_dependencies'],
              '--budget-seconds',str(active.get('collection_budget_seconds',10800))]
    result=subprocess.run(cmd,cwd=ROOT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
        capture_output=True,text=True,encoding='utf-8',env={**os.environ,'PYTHONIOENCODING':'utf-8'})
    logs=campaign/'runner_results';logs.mkdir(exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    (logs/(stamp+'.stdout.json')).write_text(result.stdout,encoding='utf-8')
    (logs/(stamp+'.stderr.log')).write_text(result.stderr,encoding='utf-8')
    print(result.stdout,end='')
    if result.stderr:print(result.stderr,file=sys.stderr,end='')
    return result.returncode

if __name__=='__main__':raise SystemExit(main())
