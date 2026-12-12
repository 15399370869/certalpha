"""Reproducible source and frontend inventory, plus a startup-bound runtime identity."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import subprocess


def digest(root, paths):
    value=sha256()
    count=0
    for path in sorted(set(paths)):
        if not path.is_file() or path.is_symlink():
            continue
        data=path.read_bytes()
        if path.suffix in {".py",".tsx",".ts",".css",".json",".html"}:
            data=data.replace(b"\\r\\n",b"\\n")
        value.update(path.relative_to(root).as_posix().encode()+b"\\0"+sha256(data).digest())
        count+=1
    return value.hexdigest() if count else None


def inventory(root,dist):
    backend=[p for folder in ("certalpha","scripts") for p in (root/folder).rglob("*.py")]
    frontend=[p for p in (root/"webapp-ui"/"src").rglob("*") if p.is_file()]
    frontend.extend(root/"webapp-ui"/k for k in ("index.html","package.json","package-lock.json","vite.config.ts"))
    return dict(source_sha256=digest(root,backend+frontend),
                frontend_sha256=digest(dist,[p for p in dist.rglob("*") if p.name!="build-manifest.json"]),
                index_sha256=sha256((dist/"index.html").read_bytes()).hexdigest() if (dist/"index.html").is_file() else None)


def git_state(root):
    def cmd(*args):
        return subprocess.check_output(["git",*args],cwd=root,timeout=12,stderr=subprocess.DEVNULL).decode().strip()
    try:
        return dict(commit=cmd("rev-parse","HEAD"),branch=cmd("branch","--show-current"),
                    dirty=bool(cmd("status","--porcelain","--","certalpha","scripts","webapp-ui/src","webapp-ui/package.json","webapp-ui/package-lock.json")))
    except (OSError,subprocess.SubprocessError,UnicodeError):
        return dict(commit=None,branch=None,dirty=None)


def manifest(root,dist):
    return dict(**git_state(root),**inventory(root,dist),built_at=datetime.now(timezone.utc).isoformat())


def startup(root,dist):
    actual=manifest(root,dist)
    actual["started_at"]=actual.pop("built_at")
    try:
        expected=json.loads((dist/"build-manifest.json").read_text("utf8"))
        if not isinstance(expected,dict):
            expected={}
    except (ValueError,OSError):
        expected={}
    keys=("commit","branch","source_sha256","frontend_sha256","index_sha256")
    match=all(actual.get(k) and actual[k]==expected.get(k) for k in keys)
    actual.update(expected_commit=expected.get("commit"),built_at=expected.get("built_at"),
                  verified=bool(match and actual["dirty"] is False and expected.get("dirty") is False),
                  hashes_match=bool(match))
    return actual
