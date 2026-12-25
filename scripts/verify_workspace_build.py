"""Build and verify a workspace checkout, optionally comparing a local service."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import quote
from urllib.request import build_opener, ProxyHandler, HTTPRedirectHandler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.build_identity import BUILD_SCHEMA, IDENTITY, manifest, startup
from certalpha.task_control import atomic_write_text


class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def build(root, dist):
    before = manifest(root, dist)
    if before["dirty"] is not False or not before["commit"] or not before["branch"]:
        raise SystemExit("Build requires a clean release checkout on a named branch")
    subprocess.run([shutil.which("npm.cmd") or "npm", "run", "build"],
                   cwd=root / "webapp-ui", check=True)
    after = manifest(root, dist)
    if any(before[k] != after[k] for k in ("commit", "source_sha256", "dirty", "branch")):
        raise SystemExit("Source changed during build")
    if not (dist / "index.html").is_file() or not list(dist.glob("assets/*.js")):
        raise SystemExit("Missing frontend build")
    after.update(schema=BUILD_SCHEMA, source_before=before["source_sha256"])
    atomic_write_text(dist / "build-manifest.json", json.dumps(after, indent=2))


def check_live(root, dist, state, port, diagnostics=None, *, compare_assets=False):
    if diagnostics is None:
        diagnostics = {}
    fields = (*IDENTITY, "built_at", "manifest_sha256")
    opener = build_opener(ProxyHandler({}), LocalOnly())

    def fetch(path):
        with opener.open(f"http://127.0.0.1:{port}/{path}", timeout=30) as response:
            return response.read()

    def matching_service():
        health = json.loads(fetch("api/workspace/health?verify=1"))
        live = health.get("build") or {}
        project = sha256(root.resolve().as_posix().lower().encode()).hexdigest()
        diagnostics.update(
            project_match=health.get("project_id") == project,
            verified=live.get("verified") is True,
            runtime_match=live.get("runtime_match") is True,
            issues=live.get("issues", []),
            changed=live.get("changed", []),
            changed_files=live.get("changed_files", []),
            differing_fields=[k for k in fields if live.get(k) != state[k]],
        )
        return (diagnostics["project_match"] and diagnostics["verified"]
                and diagnostics["runtime_match"] and state["verified"]
                and not diagnostics["differing_fields"])

    diagnostics["checked_files"] = 0
    initial_match = matching_service()
    if not initial_match and not (compare_assets and diagnostics["project_match"]):
        return False
    diagnostics["assets_match"] = False
    if not state.get("index_sha256") or not any(dist.glob("assets/*.js")):
        return False
    for path in sorted(dist.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(dist).as_posix()
        if path.is_symlink() or fetch(quote(rel)) != path.read_bytes():
            diagnostics["mismatched_asset"] = rel
            return False
        diagnostics["checked_files"] += 1
    current = startup(root, dist)
    diagnostics["stable_during_check"] = all(current[k] == state[k] for k in (*fields, "dirty"))
    diagnostics["assets_match"] = all(current[k] == state[k] for k in ("frontend_sha256", "index_sha256", "manifest_sha256"))
    final_match = matching_service()
    return bool(initial_match and final_match and current["verified"] and diagnostics["stable_during_check"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stamp", action="store_true", help="requires --build")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--port", type=int)
    parser.add_argument("--compare-assets", action="store_true",
                        help="Compare served files even if the local release is unverified")
    args = parser.parse_args()
    if args.compare_assets and args.port is None:
        parser.error("--compare-assets requires --port")
    if args.stamp and not args.build:
        parser.error("Standalone stamping disabled. Use --build to produce a verified manifest")
    dist = ROOT / "webapp-ui/dist"
    if args.build:
        build(ROOT, dist)
    state = startup(ROOT, dist)
    if args.port is not None:
        try:
            state["live"] = {}
            state["live_match"] = check_live(ROOT, dist, state, args.port, state["live"],
                                             compare_assets=args.compare_assets)
        except (OSError, ValueError, AttributeError) as exc:
            state.update(live_match=False, live_error=str(exc))
    print(json.dumps(state))
    return 0 if state["verified"] and state.get("live_match", True) else 1


if __name__ == "__main__":
    sys.exit(main())
