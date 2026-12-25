#!/usr/bin/env python3
"""Build a fail-closed v7 replay return package; performs no scoring."""
from __future__ import annotations

import argparse
import json
import platform
import socket
import os
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from certalpha.replay_package import (ReplayPackageError, build_manifest,
                                      write_deterministic_zip)  # noqa: E402
from certalpha.run_identity import (canonical_json_sha256,
                                    validate_run_identity)  # noqa: E402

REQUIRED_ROOT = (
    "protocol_manifest.json", "nested_score_once.jsonl", "environment.json",
    "batch_data_manifest.json", "source_snapshot.zip", "launch_receipt.json",
)
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400


def _unsafe_link(path: Path) -> bool:
    st = path.lstat()
    return stat.S_ISLNK(st.st_mode) or bool(
        getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)


def _fold_files(batch: Path, fold_dir: Path) -> list[str]:
    rels: list[str] = []
    for root, dirs, files in os.walk(fold_dir, topdown=True, followlinks=False):
        root_path = Path(root)
        if _unsafe_link(root_path):
            raise ReplayPackageError(f"symlink/reparse directory forbidden: {root_path}")
        for name in list(dirs):
            p = root_path / name
            if _unsafe_link(p):
                raise ReplayPackageError(f"symlink/reparse directory forbidden: {p}")
        for name in files:
            p = root_path / name
            st = p.lstat()
            if _unsafe_link(p) or not stat.S_ISREG(st.st_mode):
                raise ReplayPackageError(f"non-regular/reparse file forbidden: {p}")
            resolved = p.resolve(strict=True)
            if not resolved.is_relative_to(batch):
                raise ReplayPackageError(f"fold member escapes batch root: {p}")
            rels.append(p.relative_to(batch).as_posix())
    return sorted(rels)


def collect(batch: Path, fold: int, output_dir: Path) -> tuple[Path, Path]:
    requested_batch = Path(batch)
    if _unsafe_link(requested_batch):
        raise ReplayPackageError("batch root may not be a symlink/reparse point")
    batch = requested_batch.resolve(strict=True)
    fold_dir = batch / f"fold{fold}"
    if not fold_dir.is_dir():
        raise ReplayPackageError(f"fold directory missing: {fold_dir}")
    fold_required = ("outer_result.json", "fold_summary.json", ".score_lock")
    fold_missing = [name for name in fold_required if not (fold_dir / name).is_file()]
    if fold_missing:
        raise ReplayPackageError(f"required fold evidence missing: {fold_missing}")
    missing = [name for name in REQUIRED_ROOT if not (batch / name).is_file()]
    if missing:
        raise ReplayPackageError(f"required v7 evidence missing: {missing}")
    for name in REQUIRED_ROOT:
        p = batch / name
        if _unsafe_link(p) or not stat.S_ISREG(p.lstat().st_mode):
            raise ReplayPackageError(f"required evidence is not a regular local file: {name}")
    protocol = json.loads((batch / "protocol_manifest.json").read_text(encoding="utf-8"))
    protocol_sha = canonical_json_sha256(protocol)
    if batch.name != protocol_sha[:12]:
        raise ReplayPackageError("batch directory id does not match protocol digest")
    receipt = json.loads((batch / "launch_receipt.json").read_text(encoding="utf-8"))
    identity = receipt.get("identity", receipt)
    validate_run_identity(identity)
    if identity["protocol_sha256"] != protocol_sha or identity["directory_id"] != batch.name:
        raise ReplayPackageError("launch receipt identity does not bind this protocol/directory")

    rels = list(REQUIRED_ROOT)
    rels.extend(_fold_files(batch, fold_dir))
    if any("RENDER_" in x for x in rels):
        raise ReplayPackageError("unresolved RENDER_ placeholder in collection tree")
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"replay_fold{fold}_{batch.name}_return_v7"
    zip_path = output_dir / f"{stem}.zip"
    manifest_path = output_dir / f"{stem}.MANIFEST.json"
    if zip_path.exists() or manifest_path.exists():
        raise ReplayPackageError(f"refusing to overwrite existing v7 output: {stem}")
    manifest = build_manifest(
        batch, rels, collected_at=datetime.now(timezone.utc).isoformat(),
        collector="collect_replay_v7.py",
        host={"hostname": socket.gethostname(), "platform": platform.platform()},
        fold=fold, protocol_sha256=protocol_sha,
        protocol_short_id=protocol_sha[:12], directory_id=batch.name,
        run_id=identity["run_id"], legacy_trial_id=identity["legacy_trial_id"],
    )
    zip_sha = write_deterministic_zip(batch, manifest, zip_path)
    manifest["zip_sha256"] = zip_sha
    manifest["zip_bytes"] = zip_path.stat().st_size
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return zip_path, manifest_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=Path)
    p.add_argument("fold", type=int, choices=(1, 2, 3))
    p.add_argument("output_dir", type=Path)
    args = p.parse_args(argv)
    try:
        z, m = collect(args.batch, args.fold, args.output_dir)
    except (ReplayPackageError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"COLLECT-V7-FAIL: {exc}", file=sys.stderr)
        return 2
    meta = json.loads(m.read_text(encoding="utf-8"))
    print(json.dumps({"status": "PACK-OK", "zip": str(z), "manifest": str(m),
                      "zip_sha256": meta["zip_sha256"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
