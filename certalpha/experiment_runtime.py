"""Materialize a private CPython + site-packages tree for experiment workers.

No pip invocation, network access, editable installs, startup hooks or hard links.
The quick index is disposable. Published runtime IDs depend on file bytes.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

_LOCK = threading.Lock()
PYTHON = "python.exe" if os.name == "nt" else "bin/python"
_PROBE = """import json, sys, sysconfig, platform
print(json.dumps([sys.base_prefix, sys._base_executable, sysconfig.get_path('purelib'),
                  sysconfig.get_path('platlib'), platform.python_version(), sys.platform,
                  platform.machine(), sys.implementation.cache_tag]))"""


def digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _layout(python):
    # Do not resolve venv symlinks. Two venvs can point at the same executable.
    if Path(python).absolute() == Path(sys.executable).absolute():
        return [sys.base_prefix, sys._base_executable, sysconfig.get_path("purelib"),
                sysconfig.get_path("platlib"), platform.python_version(), sys.platform,
                platform.machine(), sys.implementation.cache_tag]
    data = subprocess.check_output([python, "-I", "-B", "-c", _PROBE], timeout=30)
    return json.loads(data)


def _linked(info):
    return stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400


def _tree(root, prefix="", *, source=False, stdlib=False):
    """Use directory-entry attributes on Windows to avoid opening each large DLL."""
    with os.scandir(root) as entries:
        for entry in entries:
            name = entry.name
            if source and (name in {"__pycache__", "direct_url.json", "sitecustomize.py",
                                    "usercustomize.py", ".git", ".env"}
                           or name.endswith((".pyc", ".pyo", ".pth", ".egg-link"))
                           or name.startswith(("__editable__", "certalpha-"))
                           or (not prefix and name == "certalpha")
                           or (stdlib and name in {"site-packages", "dist-packages"})):
                continue
            info = entry.stat(follow_symlinks=False)
            key = prefix + name
            if _linked(info):
                raise ValueError(f"runtime link refused: {key}")
            if stat.S_ISDIR(info.st_mode):
                yield from _tree(entry.path, key + "/", source=source, stdlib=stdlib)
            elif stat.S_ISREG(info.st_mode):
                yield key, entry.path, (info.st_size, info.st_mtime_ns)
            else:
                raise ValueError(f"irregular runtime file: {key}")


def _sources(layout):
    base, exe, pure, plat, version = layout[:5]
    lib = "Lib" if os.name == "nt" else "lib/python" + version.rsplit(".", 1)[0]
    for key in ([PYTHON] if os.name != "nt" else
                ["python.exe"] + [p.name for p in Path(base).glob("*.dll")]):
        path = Path(exe).resolve() if key == PYTHON else Path(base) / key
        info = path.stat()
        yield key, str(path), (info.st_size, info.st_mtime_ns)
    for key in ([lib, "DLLs"] if os.name == "nt" else [lib]):
        yield from _tree(Path(base) / key, key + "/", source=True, stdlib=True)
    for folder in dict.fromkeys((pure, plat)):
        for name, path, stamp in _tree(folder, source=True):
            yield "packages/" + name, path, stamp


def _source_map(layout):
    files = {}
    for dest, path, stamp in _sources(layout):
        if dest in files:
            raise ValueError(f"runtime path collision: {dest}")
        files[dest] = (path, stamp)
    return files


def publish(stage, target):
    """Atomic publication also handles workers in a different server process."""
    try:
        stage.rename(target)
    except OSError:
        if not target.is_dir() or target.is_symlink():
            raise


def _stamps(root):
    return {key: stamp for key, _, stamp in _tree(root)}


@dataclass(frozen=True)
class Runtime:
    home: Path
    sha256: str
    stamp: str
    details: dict

    @property
    def python(self):
        return self.home / PYTHON

    def packages(self):
        from importlib.metadata import distributions
        return sorted(f"{d.name}=={d.version}" for d in
                      distributions(path=[str(self.home / "packages")]))

    def verify(self, *, deep=False):
        if self.home.resolve() != self.home or digest(_stamps(self.home)) != self.stamp:
            raise ValueError("experiment runtime changed")
        if deep:
            hashes = {key: file_hash(path) for key, path, _ in _tree(self.home)}
            if digest([self.details, hashes]) != self.sha256:
                raise ValueError("experiment runtime digest mismatch")


def freeze_runtime(store: Path, python: str) -> Runtime:
    """Reuse a physical copy only while the original file inventory is unchanged."""
    layout = _layout(python)
    details = dict(zip(("python", "platform", "machine", "abi"), layout[4:]))
    store = store.resolve()
    store.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        files = _source_map(layout)
        index = store / (digest([layout, files]) + ".json")
        if index.is_file():
            ref = json.loads(index.read_text("utf-8"))
            if any(len(ref[k]) != 64 or set(ref[k]) - set("0123456789abcdef")
                   for k in ("sha256", "stamp")):
                raise ValueError("invalid runtime index")
            runtime = Runtime(store / ref["sha256"][:24], ref["sha256"], ref["stamp"], details)
            runtime.verify()
            return runtime

        stage = Path(tempfile.mkdtemp(prefix="new-", dir=store))
        try:
            hashes = {}
            created = set()
            for key, (src, _) in files.items():
                dest = stage / key
                if dest.parent not in created:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    created.add(dest.parent)
                shutil.copyfile(src, dest)
                if os.name != "nt":
                    shutil.copymode(src, dest)
                hashes[key] = file_hash(dest)
            if _source_map(layout) != files:
                raise ValueError("Python environment changed during capture")
            sha = digest([details, hashes])
            target = store / sha[:24]
            publish(stage, target)
            runtime = Runtime(target, sha, digest(_stamps(target)), details)
            if stage.exists():
                runtime.verify(deep=True)
            ref = {"sha256": sha, "stamp": runtime.stamp}
            with tempfile.NamedTemporaryFile("w", dir=store, delete=False) as f:
                json.dump(ref, f)
            os.replace(f.name, index)
            return runtime
        finally:
            if stage.exists():
                shutil.rmtree(stage)
