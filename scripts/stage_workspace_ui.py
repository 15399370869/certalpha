"""Local staging for a shared checkout. Never marks a dirty build as verified."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.build_identity import manifest

UI = ROOT / "webapp-ui"
LIVE = UI / "dist"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity():
    state = manifest(ROOT, LIVE)
    return {k: state[k] for k in ("branch", "commit", "source_sha256", "index_sha256", "frontend_sha256")}


def files(path):
    return {p.relative_to(path).as_posix(): digest(p) for p in path.rglob("*") if p.is_file()}


@contextmanager
def exclusive():
    lock = UI / ".stage-ui.lock"
    handle = lock.open("x")
    try:
        yield
    finally:
        handle.close()
        lock.unlink()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def stage(folder):
    folder.mkdir(parents=True, exist_ok=False)
    output = folder / "build"
    before = identity()
    require(before["index_sha256"], "Missing baseline")
    shutil.copyfile(LIVE / "index.html", folder / "previous.html")
    npm = shutil.which("npm.cmd") or "npm"
    for args in (["lint", "--", "--deny-warnings"], ["build", "--", "--outDir", str(output)]):
        subprocess.run([npm, "run", *args], cwd=UI, check=True)
    require(before == identity(), "Concurrent source or live asset change during build")
    require((output / "index.html").exists() and any(output.glob("assets/*.js")), "Incomplete build")
    (folder / "stage.json").write_text(json.dumps({"before": before, "files": files(output)}, indent=2))


def swap(entry, expected):
    dest = LIVE / "index.html"
    tmp = LIVE / ("index-" + uuid4().hex + ".tmp")
    try:
        shutil.copyfile(entry, tmp)
        require(digest(dest) == expected, "Another deployment replaced the entry")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def publish(folder, rollback):
    record = json.loads((folder / "stage.json").read_text())
    before, assets = record["before"], record["files"]
    output = folder / "build"
    old = folder / "previous.html"
    require(digest(old) == before["index_sha256"], "Rollback entry changed")
    if rollback:
        swap(old, assets["index.html"])
        return
    require(files(output) == assets and identity() == before, "Stale stage or concurrent changes")
    for name, expected in assets.items():
        if name == "index.html":
            continue
        dest = LIVE / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            with dest.open("xb") as fp:
                fp.write((output / name).read_bytes())
        require(digest(dest) == expected, "Asset collision: " + name)
    now = identity()
    require(all(now[k] == before[k] for k in before if k != "frontend_sha256"), "Checkout changed")
    swap(output / "index.html", before["index_sha256"])
    try:
        require(identity()["source_sha256"] == before["source_sha256"], "Concurrent edit")
        require(all(digest(LIVE / name) == h for name,h in assets.items()), "Incomplete publish")
    except Exception:
        swap(old, assets["index.html"])
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["stage", "publish", "rollback"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder.resolve()
    require(not folder.is_relative_to(UI), "Use a separate staging directory")
    with exclusive():
        if args.action == "stage":
            stage(folder)
        else:
            publish(folder, args.action == "rollback")
