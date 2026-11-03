#!/usr/bin/env python3
"""Build a portable PKU-CertAlpha cloud bundle without sensitive labels.

It includes only the minimal source and data needed for the frozen PKU
four-fold y5 protocol. It refuses raw y_ret_1d labels, holdout/final paths,
retired data-chain artifacts and credential-like paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import pandas as pd


FORBIDDEN_DATA_PARTS = ("holdout", "final", "replay", "batch", "y_ret_1d", ".aws", "secret", "credential")
PANEL_FILES = ("close.parquet", "flag_limit_up.parquet", "flag_limit_down.parquet", "open.parquet", "high.parquet", "low.parquet", "volume.parquet", "amount.parquet", "is_tradable.parquet", "universe_member.parquet", "market_type.parquet")
SOURCE_PATHS = (
    # Keep the container source minimal and auditable.  In particular, do not
    # ship retired holdout/final/replay data or artifacts merely because they
    # share a package with the PKU research helpers.  The certalpha/ list below
    # is the complete import closure of the PKU entrypoints (computed by static
    # AST scan); it necessarily includes orchestrator.py's hard dependencies
    # such as holdout.py / fullcheck.py, which are ordinary source modules and
    # carry no data or results.
    "certalpha/__init__.py",
    "certalpha/_paths.py",
    "certalpha/cost.py",
    "certalpha/factor_contract.py",
    "certalpha/field_semantics.py",
    "certalpha/fullcheck.py",
    "certalpha/hermes_bridge.py",
    "certalpha/holdout.py",
    "certalpha/hybrid_miner.py",
    "certalpha/kb_indexer.py",
    "certalpha/kb_rag.py",
    "certalpha/liquidity.py",
    "certalpha/listing_master.py",
    "certalpha/llm_adapter.py",
    "certalpha/lookahead.py",
    "certalpha/lookahead_v2.py",
    "certalpha/manifests.py",
    "certalpha/neutralize.py",
    "certalpha/orchestrator.py",
    "certalpha/panel_loader.py",
    "certalpha/param_family.py",
    "certalpha/pipeline.py",
    "certalpha/pit_cache.py",
    "certalpha/pool.py",
    "certalpha/prescreen.py",
    "certalpha/principles.py",
    "certalpha/spec.py",
    "certalpha/spec_grid_report.py",
    "certalpha/state_machine.py",
    "certalpha/tradability.py",
    "certalpha/trial_ledger.py",
    "certalpha/value_loader.py",
    "certalpha/csmar_loader.py",
    "certalpha/pku_data.py",
    "certalpha/pku_factor_runtime.py",
    "certalpha/pku_selection.py",
    "certalpha/pku_model_kernels.py",
    "certalpha/pku_run_binding.py",
    "certalpha/pku_determinism.py",
    "cloud_pku", "profiles/pku_certalpha",
    "scripts/pku_ml.py", "scripts/pku_alpha_select.py", "scripts/pku_manifests.py",
    "requirements.lock", "pyproject.toml",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_rel(root: Path, path: Path, *, data: bool) -> str:
    rel = path.resolve().relative_to(root.resolve()).as_posix()
    if data and any(part in rel.lower() for part in FORBIDDEN_DATA_PARTS):
        raise RuntimeError(f"cloud bundle refuses forbidden path: {rel}")
    return rel


def copy_file(src: Path, root: Path, dest_root: Path, manifest: list[dict], *, data: bool) -> None:
    rel = safe_rel(root, src, data=data)
    dst = dest_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    manifest.append({"rel": rel, "bytes": src.stat().st_size, "sha256": sha256(src)})


def copy_tree(src: Path, root: Path, dest_root: Path, manifest: list[dict], *, data: bool) -> None:
    for item in sorted(src.rglob("*")):
        if item.is_file() and "__pycache__" not in item.parts and item.suffix != ".pyc":
            copy_file(item, root, dest_root, manifest, data=data)


def _sealed(body: dict) -> dict:
    body = dict(body)
    body["manifest_sha256"] = hashlib.sha256(json.dumps(
        body, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    return body


def build_development_data(data_root: Path, input_out: Path, cutoff: str = "2023-08-08") -> list[dict]:
    """Create a new registered dataset with only rows before the cutoff.

    Verify every source against its original manifest before copying or
    transforming it. The resulting manifest describes the transformed files.
    """
    original = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    body = {k: v for k, v in original.items() if k != "manifest_sha256"}
    if _sealed(body)["manifest_sha256"] != original.get("manifest_sha256"):
        raise RuntimeError("source prepared-data manifest checksum mismatch")
    registered = {}
    for entry in original.get("files", []):
        rel = entry["rel"]
        if rel in registered:
            raise RuntimeError(f"duplicate source entry: {rel}")
        registered[rel] = entry

    def verify(src: Path) -> str:
        rel = safe_rel(data_root, src, data=True)
        ent = registered.get(rel)
        if ent is None or not src.is_file() or src.stat().st_size != ent.get("bytes") or sha256(src) != ent.get("sha256"):
            raise RuntimeError(f"source data unregistered or changed: {rel}")
        return rel

    feature_path = data_root / "feature_manifest.json"
    verify(feature_path)
    provenance_path = data_root / "provenance.json"
    verify(provenance_path)
    scope = json.loads(provenance_path.read_text(encoding="utf-8")).get("security_scope") or {}
    if (scope.get("source") != "CSMAR TRD_Dalyr.Markettype"
            or set(scope.get("included_codes", [])) != {1, 4, 16, 32, 64}
            or scope.get("unknown_or_missing") != "excluded for that date"):
        raise RuntimeError("source dataset lacks verified daily A-share scope metadata")
    fields = json.loads(feature_path.read_text(encoding="utf-8"))
    names = sorted(sum(fields["families"].values(), []))
    if len(names) != len(set(names)) or len(names) != fields.get("feature_count"):
        raise RuntimeError("invalid feature manifest")
    sources = [*[data_root / "panel_train" / n for n in PANEL_FILES],
               *[data_root / "features" / f"{name}.parquet" for name in names],
               feature_path, data_root / "provenance.json",
               data_root / "factory" / "candidates.parquet",
               *[data_root / "nested" / f"fold{k}" / "factory" / "candidates.parquet" for k in (1, 2, 3)]]
    entries = []
    boundary = pd.Timestamp(cutoff)
    for src in sources:
        rel = verify(src)
        dst = input_out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel.startswith(("panel_train/", "features/")):
            frame = pd.read_parquet(src)
            if not isinstance(frame.index, pd.DatetimeIndex) or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
                raise RuntimeError(f"invalid chronological index: {rel}")
            frame = frame.loc[frame.index < boundary]
            if frame.empty:
                raise RuntimeError(f"no development data: {rel}")
            frame.to_parquet(dst)
        elif rel == "provenance.json":
            provenance = json.loads(src.read_text(encoding="utf-8"))
            provenance["development_boundary_exclusive"] = cutoff
            provenance["derived_from_prepared_manifest_sha256"] = original["manifest_sha256"]
            provenance["date_range"][1] = (boundary - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            dst.write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            shutil.copy2(src, dst)
        entries.append({"rel": rel, "bytes": dst.stat().st_size, "sha256": sha256(dst)})
    derived = _sealed({"schema": "certalpha-pku-csmar-manifest-v1",
                       "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "derived_from_prepared_manifest_sha256": original["manifest_sha256"],
                       "development_boundary_exclusive": cutoff,
                       "files": sorted(entries, key=lambda x: x["rel"])})
    mp = input_out / "manifest.json"
    mp.write_text(json.dumps(derived, ensure_ascii=False, indent=2), encoding="utf-8")
    entries.append({"rel": "manifest.json", "bytes": mp.stat().st_size, "sha256": sha256(mp)})
    return entries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--out", required=True, help="new or empty output directory")
    ap.add_argument("--source-data", help="registered A-share development data directory")
    args = ap.parse_args()
    repo, out = Path(args.repo).resolve(), Path(args.out).resolve()
    if not repo.is_dir():
        raise SystemExit(f"repo not found: {repo}")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output must be absent or empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    source_out, input_out = out / "source", out / "input" / "pku_csmar"
    source_out.mkdir(parents=True); input_out.mkdir(parents=True)

    source_manifest: list[dict] = []
    for rel in SOURCE_PATHS:
        src = repo / rel
        if not src.exists():
            raise SystemExit(f"required source missing: {src}")
        if src.is_dir():
            copy_tree(src, repo, source_out, source_manifest, data=False)
        else:
            copy_file(src, repo, source_out, source_manifest, data=False)

    data_root = Path(args.source_data).resolve() if args.source_data else repo / "data" / "pku_csmar_after_close_dev_v6"
    if not data_root.is_dir():
        raise SystemExit(f"PKU source data missing: {data_root}")
    data_manifest = build_development_data(data_root, input_out)

    body = {
        "schema": "certalpha-pku-csmar-cloud-input-v2",
        "purpose": "PKU CertAlpha frozen four-fold y5 ML protocol only",
        "data_root": "/workspace/input/pku_csmar",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": sorted(data_manifest, key=lambda x: x["rel"]),
        "denials": ["no raw y_ret_1d labels", "no holdout/final", "no Shenzhen replay", "no credentials"],
    }
    encoded = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    body["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    (input_out / "cloud_input_manifest.json").write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")

    source_doc = {"schema": "certalpha-pku-csmar-cloud-source-v2", "files": sorted(source_manifest, key=lambda x: x["rel"])}
    source_doc["manifest_sha256"] = hashlib.sha256(json.dumps(source_doc, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    (out / "source_manifest.json").write_text(json.dumps(source_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "ok", "out": str(out), "source_files": len(source_manifest), "data_files": len(data_manifest), "data_manifest": body["manifest_sha256"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
