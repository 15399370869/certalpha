"""Launch a manifest-only replay bundle in an existing pinned Docker image.

The container never mounts the repository, source dataset or sibling variants.
Image provisioning is deliberately separate; a missing daemon/image is failure.
"""
import hashlib
import json
from pathlib import Path
import re
import subprocess


def container_command(bundle, output, *, image, entrypoint):
    root, out = Path(bundle).resolve(), Path(output).resolve()
    if not re.fullmatch(r'(?:.+@)?sha256:[0-9a-f]{64}', image):
        raise ValueError('replay image must be pinned by digest')
    if root == out or root in out.parents or out in root.parents:
        raise ValueError('input and output roots must be disjoint')
    manifest_path = root/'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    expected = manifest['files']
    observed = set()
    for p in root.rglob('*'):
        if p.is_symlink() or p.is_junction() or not p.resolve().is_relative_to(root):
            raise ValueError('links outside isolated bundle are forbidden')
        if p.is_file() and p != manifest_path:
            rel = p.relative_to(root).as_posix()
            observed.add(rel)
            if hashlib.sha256(p.read_bytes()).hexdigest() != expected.get(rel):
                raise ValueError('unregistered or modified bundle file: '+rel)
    if observed != set(expected) or entrypoint not in expected:
        raise ValueError('incomplete bundle or unregistered entrypoint')
    if out.exists():
        raise FileExistsError('replay output must be a new directory')
    return ['docker','run','--rm','--pull=never','--network=none','--read-only',
        '--cap-drop=ALL','--security-opt=no-new-privileges','--pids-limit=64',
        '--memory=8g','--cpus=4','--user=65534:65534',
        '--tmpfs=/tmp:rw,noexec,nosuid,size=512m',
        '--mount',f'type=bind,source={root},target=/bundle,readonly',
        '--mount',f'type=bind,source={out},target=/output',
        '--workdir=/bundle','--env=PYTHONDONTWRITEBYTECODE=1',
        '--entrypoint=python', image,'-I',f'/bundle/{entrypoint}', '--out','/output']


def run_isolated(bundle, output, *, image, entrypoint, timeout=3600):
    cmd = container_command(bundle, output, image=image, entrypoint=entrypoint)
    # Fail before creating a result directory if isolation is unavailable.
    subprocess.run(['docker','info','--format','{{.OSType}}'],check=True,capture_output=True,timeout=20)
    Path(output).mkdir(parents=True,exist_ok=False)
    return subprocess.run(cmd,check=True,capture_output=True,text=True,timeout=timeout)
