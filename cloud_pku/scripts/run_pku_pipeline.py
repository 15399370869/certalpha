#!/usr/bin/env python3
"""Cloud entrypoint for the frozen PKU four-fold ML protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/workspace/source")
INPUT = Path(os.environ.get("CERTALPHA_PKU_CSMAR_DATA", "/workspace/input/pku_csmar"))
OUT = Path(os.environ.get("CERTALPHA_CLOUD_OUTPUT", "/workspace/output"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_input() -> dict:
    manifest_path = INPUT / "cloud_input_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("missing cloud_input_manifest.json")
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    body = {k: v for k, v in doc.items() if k != "manifest_sha256"}
    got = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    if got != doc.get("manifest_sha256"):
        raise RuntimeError("input manifest self-hash mismatch")
    for ent in doc.get("files", []):
        p = INPUT / ent["rel"]
        if not p.is_file() or sha256(p) != ent["sha256"]:
            raise RuntimeError(f"input data mismatch: {ent['rel']}")
    return doc


def run(cmd: list[str], events: list[dict]) -> None:
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=os.environ.copy())
    events.append({"command": cmd, "exit_code": proc.returncode, "elapsed_s": round(time.time() - t0, 2), "stdout": proc.stdout[-5000:], "stderr": proc.stderr[-3000:]})
    if proc.returncode != 0:
        raise RuntimeError(f"cloud stage failed: {cmd[-1]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=("ml",), default="ml")
    ap.add_argument("--exp", default="pku_oof_v1")
    ap.add_argument("--folds", default="1,2,3,4")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    input_doc = verify_input()
    os.environ["CERTALPHA_PKU_CSMAR_DATA"] = str(INPUT)
    os.environ["CERTALPHA_BATCH_DATA_MANIFEST"] = str(INPUT / "cloud_input_manifest.json")
    events: list[dict] = []
    try:
        run([sys.executable, "scripts/pku_alpha_select.py", "--exp", args.exp, "--folds", args.folds], events)
        run([sys.executable, "scripts/pku_ml.py", "--exp", args.exp, "--folds", args.folds], events)
        run([sys.executable, "scripts/pku_manifests.py", "--exp", args.exp], events)
        status, error = "success", ""
    except Exception as exc:  # preserve complete evidence when a cloud stage fails
        status, error = "failed", f"{type(exc).__name__}: {exc}"
    result = {"schema": "certalpha-pku-csmar-cloud-return-v2", "status": status, "error": error, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "input_manifest_sha256": input_doc["manifest_sha256"], "events": events}
    (OUT / "cloud_events.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if status != "success":
        raise SystemExit(error)


if __name__ == "__main__":
    main()
