"""Freeze the local workstation sources into a NEW sibling repository.

Only copies the allowlisted code, build inputs, tests and protocol resources.
Runtime directories and credentials must stay outside the version commit.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ("certalpha_runs", "data", "data_csmar", "external_data", "external_factor_registry",
           "external", "accepted_factor_library", ".venv", ".holdout_seals", ".locks",
           "cloud_pku", "webapp-ui/node_modules")
UI = ("package.json", "package-lock.json", "index.html", "vite.config.ts", ".oxlintrc.json")
EXCLUDED = {"__pycache__", ".pytest_cache", ".git", ".venv", "node_modules", "_dbg_gate"}


def inputs():
    for name in ("pyproject.toml", "requirements.lock", "uv.lock", "AGENTS.md", "README.md",
                 "factor_diversity.py", "langgraph_pilot.py", "streamlit_app.py", "write_folds_script.py"):
        path = ROOT / name
        if path.is_file():
            yield path
    ui = ROOT / "webapp-ui"
    for name in UI:
        yield ui / name
    for pattern in ("tsconfig*.json", "*.test.mjs", "check_workspace.py"):
        yield from ui.glob(pattern)
    for name in ("main.cjs","loading.html","package.json","package-lock.json","start.cmd","tests/lifecycle.test.cjs"):
        yield ROOT / "desktop" / name
    for folder, suffixes in {
        "certalpha": {".py", ".json"}, "scripts": {".py", ".ps1", ".md", ".sh", ".html"},
        "webapp-ui/src": None, "webapp-ui/public": None,
        "profiles": {".json", ".md"}, "skills": {".md", ".json", ".yaml"},
        "tests": {".py", ".json", ".md", ".tsv", ".parquet"},
        "docs": {".md", ".json", ".txt", ".csv", ".sha256", ".parquet", ".py", ".yaml"},
    }.items():
        for p in (ROOT / folder).rglob("*"):
            if not p.is_file() or EXCLUDED.intersection(p.parts):
                continue
            if suffixes is None or p.suffix in suffixes:
                yield p


def inventory():
    result = {}
    for src in sorted(inputs()):
        path = src.relative_to(ROOT).as_posix()
        if src.is_symlink() or not src.resolve().is_relative_to(ROOT) or src.name.startswith(".env"):
            raise ValueError("Unexpected input " + path)
        raw = src.read_bytes()
        if (b"sk-" in raw or b"PRIVATE KEY" in raw) and re.search(rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|(?<![a-zA-Z0-9])sk-[A-Za-z0-9_-]{30,}", raw):
            raise ValueError("Review possible credential in " + path)
        result[path] = hashlib.sha256(raw).hexdigest()
    return result


def freeze(name):
    if not re.fullmatch(r"certalpha_release_[a-zA-Z0-9_-]+", name):
        raise ValueError("Use a fresh certalpha_release_* sibling")
    dst = ROOT.parent / name
    before = inventory()
    dst.mkdir(exist_ok=False)
    def git(*args, **kwargs):
        return subprocess.check_output(["git","-c","core.autocrlf=false",*args],cwd=dst,**kwargs)

    for rel, digest in before.items():
        content = (ROOT/rel).read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("Concurrent change " + rel)
        target = dst / rel
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(content)
    if inventory() != before:
        raise ValueError("Snapshot changed while copying")
    info = dict(created=datetime.now(timezone.utc).isoformat(),
                parent_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT).decode().strip(),
                inputs=before, runtime_paths=RUNTIME)
    (dst/"release-inputs.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    ignored = ["/"+x for x in RUNTIME] + ["__pycache__/", ".pytest_cache/", ".vite/",
        "/webapp-ui/dist/", "/.runtime/", "*.pyc", "*.tsbuildinfo", "*.log"]
    (dst/".gitignore").write_text("\n".join(ignored)+"\n", encoding="utf8")
    git("init","-b","release/"+name)
    names = [*before, ".gitignore", "release-inputs.json"]
    git("--literal-pathspecs","add","-f","--pathspec-from-file=-","--pathspec-file-nul",
        input=b"".join(n.encode()+b"\0" for n in names))
    actual = set(git("ls-files","-z").decode().strip("\0").split("\0"))
    if actual != set(names):
        raise ValueError("Unexpected staged files")
    git("-c","user.name=CertAlpha Local Release","-c","user.email=local-release@localhost",
        "commit","-m","Freeze verified workspace inputs for cold-start and resilience checks")
    if git("status","--porcelain"):
        raise ValueError("Uncommitted release changes")
    print(name,len(before),git("rev-parse","HEAD").decode().strip())


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("name")
    freeze(parser.parse_args().name)
