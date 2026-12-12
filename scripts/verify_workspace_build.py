"""Run after npm build. Verification reads actual files and the running local API."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import subprocess
import shutil
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from certalpha.build_identity import manifest, startup

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--stamp",action="store_true")
    parser.add_argument("--build",action="store_true")
    parser.add_argument("--port",type=int)
    args=parser.parse_args()
    dist=ROOT/"webapp-ui/dist"
    if args.build:
        before=manifest(ROOT,dist)
        if before["dirty"] is not False or not before["commit"]:
            sys.exit("Build requires a clean release checkout")
        subprocess.run([shutil.which("npm.cmd") or "npm","run","build"],cwd=ROOT/"webapp-ui",check=True)
        after=manifest(ROOT,dist)
        if any(before[k]!=after[k] for k in ("commit","source_sha256","dirty","branch")):
            sys.exit("Source changed during build")
        args.stamp=True
    if not (dist/"index.html").is_file() or not list(dist.glob("assets/*.js")):
        sys.exit("Missing frontend build")
    if args.stamp:
        (dist/"build-manifest.json").write_text(json.dumps(manifest(ROOT,dist),indent=2),"utf8")
    state=startup(ROOT,dist)
    if args.port:
        base=f"http://127.0.0.1:{args.port}"
        live=json.load(urlopen(base+"/api/workspace/health",timeout=15))["build"]
        state["live_match"]=all(live[k]==state[k] for k in ("source_sha256","frontend_sha256","commit","verified"))
        for path in [dist/"index.html",*dist.glob("assets/*.js"),*dist.glob("assets/*.css")]:
            remote=urlopen(base+"/"+path.relative_to(dist).as_posix(),timeout=12).read()
            if sha256(remote).digest()!=sha256(path.read_bytes()).digest():
                state["live_match"]=False
    print(json.dumps(state))
    if not state["verified"] or not state.get("live_match",True):
        sys.exit(1)
