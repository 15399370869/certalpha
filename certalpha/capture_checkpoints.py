"""Hash-bound resumable capture units; checkpoints never grant admission."""
import json
from pathlib import Path
from .public_factor_catalog import file_sha
from .durable_steps import save


def bind(folder, binding, *, resume=False):
    folder = Path(folder)
    path = folder / '_checkpoints/binding.json'
    if folder.exists():
        if not resume or not path.exists():
            raise ValueError('resume requires a bound capture directory')
        if json.loads(path.read_text(encoding='utf-8')) != binding:
            raise ValueError('resume binding mismatch')
    else:
        folder.mkdir(parents=True)
        save(path, binding)


def bounded(folder, name):
    folder = Path(folder).resolve()
    path = (folder / name).resolve()
    if not path.is_relative_to(folder) or path == folder:
        raise ValueError('checkpoint path outside capture')
    return path


def load(folder, name):
    path = bounded(folder, '_checkpoints/' + name + '.json')
    if not path.exists():
        return None
    value = json.loads(path.read_text(encoding='utf-8'))
    for rel, expected in value['files'].items():
        if file_sha(bounded(folder, rel)) != expected:
            raise ValueError('checkpoint artifact changed: ' + rel)
    return value['payload']


def seal(folder, name, payload, files):
    folder = Path(folder).resolve()
    hashes = {}
    for p in files:
        p = Path(p).resolve()
        rel = p.relative_to(folder).as_posix()
        hashes[rel] = file_sha(bounded(folder, rel))
    path = bounded(folder, '_checkpoints/' + name + '.json')
    if path.exists():
        raise ValueError('checkpoint already sealed')
    save(path, {'payload': payload, 'files': hashes})
