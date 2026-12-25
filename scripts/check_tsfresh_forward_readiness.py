"""Repeatable score-blind preflight; never claim an evaluation slot."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__' and (ROOT/'outputs/forward_execution_release_20261025.json').is_file():
    import hashlib
    import subprocess
    pointer=json.loads((ROOT/'outputs/forward_execution_release_20261025.json').read_text(encoding='utf-8'))
    release=Path(pointer['release_root']); entry=release/'scripts'/Path(__file__).name
    if (hashlib.sha256((release/'snapshot_manifest.json').read_bytes()).hexdigest()!=pointer['snapshot_manifest_sha256']
            or hashlib.sha256(entry.read_bytes()).hexdigest()!=pointer['entrypoints'][Path(__file__).name]):
        raise RuntimeError('registered execution release identity mismatch')
    raise SystemExit(subprocess.call([sys.executable,str(entry),*sys.argv[1:]],cwd=release))
sys.path.insert(0,str(ROOT))
from certalpha.tsfresh_execution_guard import preflight

if __name__=='__main__':
    print(json.dumps(preflight(),ensure_ascii=False,indent=2))
