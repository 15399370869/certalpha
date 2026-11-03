"""Launch a pinned isolated research activity; never fall back to active code."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys,os

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['check','execute'])
    p.add_argument('--code-root',type=Path,required=True)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--contract-sha',required=True)
    a=p.parse_args();d=a.directory.resolve();root=a.code_root.resolve()
    path=d/'contract.json';actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual!=a.contract_sha:raise ValueError('contract checksum differs')
    c=json.loads(path.read_text(encoding='utf-8'))
    rel='scripts/run_pool_conditioned_research.py';script=root/rel
    expected=c['implementation']['files'].get(rel)
    if not expected or hashlib.sha256(script.read_bytes()).hexdigest()!=expected:
        raise ValueError('runner not bound to this contract')
    # Worker verifies full dependency inventory, environment, inputs and universe.
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
    return subprocess.call([sys.executable,'-B',str(script),a.mode,'--directory',str(d),
                            '--contract-sha',a.contract_sha],env=env,cwd=str(root))

if __name__=='__main__':raise SystemExit(main())
