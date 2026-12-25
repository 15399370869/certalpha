"""Run the unchanged A/D collectors against an exact frozen research package."""
import argparse
import hashlib
import json
import runpy
import sys
from datetime import datetime, timezone
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted((root / 'certalpha').rglob('*.py'))}


def validate(root, runtime, manifest):
    if sha(root / 'scripts/frozen_forward_runtime.py') != manifest['launcher_sha256']:
        raise ValueError('runtime launcher changed')
    for name, digest in manifest['bindings'].items():
        if sha(root / name) != digest:
            raise ValueError('bound original changed: ' + name)
    expected = manifest['code_files_sha256']
    if inventory(runtime) != expected:
        raise ValueError('isolated research inventory changed')
    for name, digest in manifest['scripts_sha256'].items():
        if sha(runtime / 'scripts' / name) != digest:
            raise ValueError('isolated collector changed: ' + name)
    if (runtime / 'certalpha_runs').resolve() != (root / 'certalpha_runs').resolve():
        raise ValueError('runtime must share the original evidence store and collector lock')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['audit', 'guard'])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    runtime = root / '.runtime/frozen_forward_v1'
    manifest_path = runtime / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    validate(root, runtime, manifest)
    if any(n == 'certalpha' or n.startswith('certalpha.') for n in sys.modules):
        raise ValueError('research package imported before runtime isolation')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(runtime))
    import certalpha
    if Path(certalpha.__file__).resolve() != (runtime / 'certalpha/__init__.py').resolve():
        raise ValueError('research import escaped frozen runtime')
    from certalpha.daily_sim_campaign import save_new
    now = datetime.now(timezone.utc)
    receipt = {'schema': 'certalpha.frozen-runtime-execution/v1',
        'observed_at_utc': now.isoformat(), 'runtime': str(runtime),
        'manifest_sha256': sha(manifest_path), 'step': args.step,
        'original_extra_modules_excluded': sorted(set(inventory(root)) - set(manifest['code_files_sha256'])),
        'development_files_differing_from_frozen': [name for name, digest in manifest['code_files_sha256'].items()
            if not (root / name).exists() or sha(root / name) != digest],
        'research_contract_changed': False, 'operational_guard_changed': False}
    script = {'audit': 'line_a_snapshot.py', 'guard': 'line_d_forward_guard.py'}[args.step]
    sys.argv = [str(runtime / 'scripts' / script)]
    try:
        runpy.run_path(sys.argv[0], run_name='__main__')
        validate(root, runtime, manifest)
        receipt['status'] = 'COMPLETED'
    except BaseException as exc:
        receipt.update(status='FAILED', error=str(exc))
        raise
    finally:
        receipt['research_imports'] = {name: str(Path(module.__file__).resolve())
            for name, module in sys.modules.items()
            if (name == 'certalpha' or name.startswith('certalpha.')) and getattr(module, '__file__', None)}
        save_new(root / 'certalpha_runs/parallel_abcd_20261030/D/runtime_runs' /
            (now.strftime('%Y%m%dT%H%M%S%fZ') + '.json'), receipt)


if __name__ == '__main__':
    main()
