"""Reproducible source and frontend inventory, plus a startup-bound runtime identity."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import subprocess


BUILD_SCHEMA = "certalpha.workspace-build/v3"
IDENTITY = ("commit", "branch", "source_sha256", "frontend_sha256", "index_sha256")


def digest(root, paths, *, files=None, prefix=""):
    value=sha256()
    count=0
    for path in sorted(set(paths)):
        if not path.is_file() or path.is_symlink():
            continue
        data=path.read_bytes()
        rel = path.relative_to(root).as_posix()
        fingerprint = sha256(data)
        value.update(rel.encode()+b"\0"+fingerprint.digest())
        if files is not None:
            files[prefix+rel] = fingerprint.hexdigest()
        count+=1
    return value.hexdigest() if count else None


def inventory(root,dist,files=None):
    backend=[p for folder in ("certalpha","scripts") for p in (root/folder).rglob("*.py")]
    frontend=[p for p in (root/"webapp-ui"/"src").rglob("*") if p.is_file()]
    frontend.extend(p for p in (root/"webapp-ui/public").rglob("*") if p.is_file())
    frontend.extend((root/"webapp-ui").glob("tsconfig*.json"))
    frontend.extend(root/"webapp-ui"/k for k in ("index.html","package.json","package-lock.json","vite.config.ts"))
    return dict(source_sha256=digest(root,backend+frontend,files=files),
                frontend_sha256=digest(dist,[p for p in dist.rglob("*") if p != dist/"build-manifest.json"],files=files,prefix="webapp-ui/dist/"),
                index_sha256=sha256((dist/"index.html").read_bytes()).hexdigest() if (dist/"index.html").is_file() else None)


def git_state(root):
    def cmd(*args):
        return subprocess.check_output(["git","--no-optional-locks",*args],cwd=root,timeout=12,stderr=subprocess.DEVNULL).decode().strip()
    try:
        return dict(commit=cmd("rev-parse","HEAD"),branch=cmd("branch","--show-current"),
                    dirty=bool(cmd("status","--porcelain","--untracked-files=all","--","certalpha","scripts",
                                   "webapp-ui/src","webapp-ui/public","webapp-ui/index.html",
                                   "webapp-ui/package.json","webapp-ui/package-lock.json",
                                   "webapp-ui/vite.config.ts","webapp-ui/tsconfig*.json")))
    except (OSError,subprocess.SubprocessError,UnicodeError):
        return dict(commit=None,branch=None,dirty=None)


def manifest(root,dist,files=None):
    return dict(**git_state(root),**inventory(root,dist,files),built_at=datetime.now(timezone.utc).isoformat())


def startup(root,dist,files=None):
    actual=manifest(root,dist,files)
    actual["started_at"]=actual.pop("built_at")
    actual["manifest_sha256"] = None
    try:
        raw = (dist/"build-manifest.json").read_bytes()
        actual["manifest_sha256"] = sha256(raw).hexdigest()
        expected = json.loads(raw)
        if not isinstance(expected,dict):
            expected={}
    except (ValueError,OSError):
        expected={}
    match=all(actual.get(k) and actual[k]==expected.get(k) for k in IDENTITY)
    built = bool(expected.get("schema")==BUILD_SCHEMA and expected.get("built_at")
                 and expected.get("source_before")==actual["source_sha256"])
    issues = []
    if actual["dirty"] is not False:
        issues.append("dirty" if actual["dirty"] else "git_unknown")
    if not actual["manifest_sha256"]:
        issues.append("manifest_missing")
    elif not built or expected.get("dirty") is not False:
        issues.append("manifest_invalid")
    if expected and not match:
        issues.append("identity_mismatch")
    if not actual["index_sha256"] or not any(dist.glob("assets/*.js")):
        issues.append("frontend_missing")
    actual.update(issues=issues, expected_commit=expected.get("commit"),built_at=expected.get("built_at"),
                  verified=bool(not issues and match),
                  hashes_match=bool(match), build_provenance=built)
    return actual


def check_running(root, dist, started, started_files=None):
    """Never promote an old or unverified process by replacing files on disk."""
    files = {}
    now = startup(root, dist, files)
    if not started:
        return dict(now, verified=False, runtime_match=False, changed=["startup"])
    changed = [key for key in (*IDENTITY, "dirty", "built_at", "build_provenance", "manifest_sha256")
               if started.get(key) != now.get(key)]
    differences = []
    if started_files is not None:
        for name in sorted(set(started_files) | set(files)):
            if started_files.get(name) != files.get(name):
                kind = "added" if name not in started_files else "removed" if name not in files else "modified"
                differences.append({"file": name, "kind": kind})
    issues = list(now["issues"])
    if changed:
        issues.append("runtime_drift")
    if not started.get("verified"):
        issues.append("startup_unverified")
    return dict(started, runtime_match=not changed, changed=changed, issues=issues,
                changed_files=differences[:25], changed_file_count=len(differences),
                hashes_match=bool(not changed and now["hashes_match"]),
                verified=bool(not changed and started.get("verified") and now["verified"]))
