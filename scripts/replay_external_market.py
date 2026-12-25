"""Replay bound snapshot code in a separate offline Python process.

Audit hooks restrict Python file reads to the bundle/runtime and deny writes,
network and child processes. This is not an OS security sandbox for hostile code.
Pin --expected-binding to a separately retained receipt to detect entire-bundle
replacement; self-contained hashes alone are not a digital signature.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def canonical(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def preflight(root, expected=None):
    manifest = json.loads((root / 'bindings.json').read_text(encoding='utf-8'))
    digest = manifest.pop('sha256')
    if canonical(manifest) != digest or (expected is not None and expected != digest):
        raise ValueError('binding receipt mismatch')
    required = {'code_snapshot/__init__.py', 'code_snapshot/external_market.py', 'code_snapshot/data_cross_validation.py'}
    if not required <= set(manifest['files']):
        raise ValueError('incomplete frozen code')
    allowed=set(manifest['files'])|{'bindings.json','expected_report.json','release.json','coverage.csv','state_and_corporate_gaps.json'}
    if any(p.relative_to(root).as_posix() not in allowed for p in root.rglob('*') if p.is_file()):
        raise ValueError('unlisted file could shadow frozen imports')
    for name, value in manifest['files'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != value:
            raise ValueError('invalid bound file: ' + name)


BOOTSTRAP = r'''
import sys, pathlib, json, os
root=pathlib.Path(sys.argv[1]).resolve()
allowed=[root, pathlib.Path(sys.prefix).resolve(), pathlib.Path(sys.base_prefix).resolve()]
sys.dont_write_bytecode=True
sys.path.insert(0,str(root))
def audit(event,args):
    if event in ('socket.connect','socket.getaddrinfo','subprocess.Popen','os.system','os.exec','os.spawn'):
        raise PermissionError('offline replay forbids '+event)
    if event=='open':
        name,mode,flags=args
        if isinstance(name,int):return
        p=pathlib.Path(name).resolve()
        if not any(p.is_relative_to(x) for x in allowed):
            raise PermissionError('replay file outside bound inputs/runtime: '+str(p))
        if (isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)):
            raise PermissionError('replay is read only')
sys.addaudithook(audit)
from code_snapshot.external_market import replay_bundle
print(json.dumps(replay_bundle(root),sort_keys=True))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--expected-binding')
    args = parser.parse_args()
    root = args.bundle.resolve()
    preflight(root, args.expected_binding)
    result = subprocess.run([sys.executable, '-I', '-B', '-c', BOOTSTRAP, str(root)], cwd=root, capture_output=True, text=True, encoding='utf-8', timeout=180)
    if result.returncode:
        sys.stderr.write(result.stderr)
        raise SystemExit(result.returncode)
    print(result.stdout.strip())


if __name__ == '__main__':
    main()
