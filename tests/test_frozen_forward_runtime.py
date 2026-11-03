import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('runtime_launcher', Path(__file__).resolve().parents[1] / 'scripts/frozen_forward_runtime.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


@pytest.fixture
def case(tmp_path):
    root = tmp_path
    for name, value in {'scripts/frozen_forward_runtime.py': 'launcher', 'contract.json': 'original',
                        'certalpha/__init__.py': '', 'certalpha/scores.py': 'score=1',
                        'scripts/guard.py': 'guard'}.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(value)
    (root / 'certalpha_runs').mkdir()
    manifest = {'launcher_sha256': m.sha(root/'scripts/frozen_forward_runtime.py'),
                'bindings': {'contract.json': m.sha(root/'contract.json')},
                'code_files_sha256': m.inventory(root),
                'scripts_sha256': {'guard.py': m.sha(root/'scripts/guard.py')}}
    return root, manifest


def test_valid_exact_inventory(case):
    r, manifest = case
    m.validate(r, r, manifest)


@pytest.mark.parametrize('name', ['certalpha/scores.py', 'certalpha/new.py', 'contract.json',
                                 'scripts/guard.py', 'scripts/frozen_forward_runtime.py'])
def test_mutation_fails_closed(case, name):
    r, manifest = case
    (r/name).write_text('changed')
    with pytest.raises(ValueError):
        m.validate(r, r, manifest)


def test_missing_frozen_module_fails_closed(case):
    r, manifest = case
    (r/'certalpha/scores.py').unlink()
    with pytest.raises(ValueError):
        m.validate(r, r, manifest)
