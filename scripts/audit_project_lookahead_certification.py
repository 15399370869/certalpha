"""Project-scope evidence inventory, not a blanket no-lookahead certificate.

No market values/labels are decoded and no training/holdout evaluation runs.
File bytes (including registered test files) are read only to compute hashes.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.full_pipeline_lookahead import scan_python_source


def digest(path):
    before = path.stat()
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("file changed during hashing")
    return h.hexdigest()


def verify_entry(base, entry):
    row = {"rel": entry.get("rel"), "status": "NOT_VERIFIED"}
    try:
        rel = entry["rel"]
        if not isinstance(rel, str) or not rel:
            raise ValueError("invalid manifest path")
        lexical = Path(rel)
        if lexical.is_absolute() or ".." in lexical.parts:
            raise ValueError("manifest path escapes dataset root")
        target = base / lexical
        resolved = target.resolve()
        row["resolved_path"] = str(resolved)
        row["via_directory_link"] = not resolved.is_relative_to(base.resolve())
        row["actual_sha256"] = digest(target)
        row["bytes"] = target.stat().st_size
        row["status"] = "MATCH" if row["actual_sha256"] == entry["sha256"] and row["bytes"] == entry["bytes"] else "MISMATCH"
    except Exception as exc:
        row.update(status="ERROR", error=f"{type(exc).__name__}: {exc}")
    return row


def inspect_dataset(manifest):
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    entries = doc.get("files", [])
    if not isinstance(entries, list) or not entries:
        raise ValueError("empty/invalid manifest files")
    row = {"manifest": str(manifest.relative_to(ROOT)), "manifest_sha256": digest(manifest),
           "vintage_certification": "NOT_ESTABLISHED", "no_lookahead_certified": False}
    rels = [e.get("rel") for e in entries]
    row["duplicate_entries"] = len(rels) - len(set(rels))
    if "manifest_sha256" in doc:
        body = {k: v for k, v in doc.items() if k != "manifest_sha256"}
        calculated = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True,
                                              separators=(",", ":")).encode()).hexdigest()
        row["manifest_self_hash_matches"] = calculated == doc["manifest_sha256"]
    else:
        row["manifest_self_hash_matches"] = None
    with ThreadPoolExecutor(max_workers=4) as pool:
        row["files"] = list(pool.map(lambda e: verify_entry(manifest.parent, e), entries))
    row["directory_link_file_count"] = sum(bool(e.get("via_directory_link")) for e in row["files"])
    actual = {p.relative_to(manifest.parent).as_posix() for p in manifest.parent.rglob("*.parquet")}
    row["unregistered_parquet"] = sorted(actual - set(rels))
    row["content_integrity"] = "MATCH" if (
        all(e["status"] == "MATCH" for e in row["files"]) and not row["duplicate_entries"]
        and not row["unregistered_parquet"] and row["manifest_self_hash_matches"] is not False
    ) else "INCOMPLETE_OR_MISMATCH"
    provenance = manifest.parent / "provenance.json"
    if provenance.exists():
        source = json.loads(provenance.read_text(encoding="utf-8"))
        row["date_range"] = source.get("date_range")
        row["pit_known_limits"] = source.get("pit_known_limits", [])
        snapshot = source.get("raw_snapshot")
        if isinstance(snapshot, dict):
            raw_root = Path(source.get("raw_root", ""))
            legacy_manifest = raw_root / "manifest.json"
            full_manifest = raw_root / "file_manifest.json"
            try:
                legacy = json.loads(legacy_manifest.read_text(encoding="utf-8"))
                full = json.loads(full_manifest.read_text(encoding="utf-8"))
                rels = {entry["file"] for table in legacy["tables"].values()
                        for entry in table.get("files", [])}
                hashes = {entry["rel"]: entry["sha256"] for entry in full["files"]
                          if entry["rel"] in rels}
                aggregate = hashlib.sha256(json.dumps(
                    hashes, sort_keys=True, separators=(",", ":")
                ).encode()).hexdigest()
                row["source_snapshot_integrity"] = (
                    "MATCH" if snapshot.get("manifest_sha256") == digest(legacy_manifest)
                    and snapshot.get("full_file_hashes_sha256") == aggregate
                    and snapshot.get("file_count") == len(rels) == len(hashes)
                    else "MISMATCH")
                row["source_snapshot_file_count"] = len(rels)
                row["source_snapshot_sha256"] = aggregate
            except Exception as exc:
                row["source_snapshot_integrity"] = "ERROR"
                row["source_snapshot_error"] = f"{type(exc).__name__}: {exc}"
    return row


def source_inventory(paths):
    rows = []
    training_names = {"fit", "fit_transform", "train", "backward", "step",
                      "solve", "lstsq", "svd", "pinv", "from_pretrained",
                      "ridge_fit_predict", "fit_available_pipeline", "select_available_pipeline"}
    for path in paths:
        row = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
        try:
            source = path.read_text(encoding="utf-8-sig")
            tree = ast.parse(source)
            sites = []
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                name = node.func.attr if isinstance(node.func, ast.Attribute) else (
                    node.func.id if isinstance(node.func, ast.Name) else "")
                if name in training_names:
                    sites.append({"line": node.lineno, "call": ast.unparse(node.func)})
            row.update(training_or_linear_algebra_sites=sorted(sites, key=lambda s: s["line"]),
                       findings=[f.__dict__ for f in scan_python_source(source, row["path"])])
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


MODEL_CHAINS = {
    "D2_Ridge_LightGBM_CatBoost_R_and_RA": ["scripts/pku_ml.py", "certalpha/pku_model_kernels.py"],
    "D2_robustness_and_selection": ["scripts/pku_robust.py"],
    "D3_surrogate_tree": ["scripts/pku_distill.py"],
    "AE": ["scripts/pku_ae.py"],
    "Kronos": ["scripts/pku_kronos_run.py", "certalpha/kronos_bridge.py"],
    "dual_isolation_Ridge": ["scripts/run_dual_isolation_ridge.py"],
    "candidate_selection": ["scripts/run_ordered_validation.py", "scripts/run_candidate_isolation_campaign.py"],
    "formula_confirmation": ["certalpha/orchestrator.py", "scripts/_ws_run_factor.py"],
    "financial_NLI_non_trading": ["certalpha/finance_nli.py"],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    paths = sorted(set((ROOT / "certalpha").rglob("*.py")) | set((ROOT / "scripts").rglob("*.py")))
    sources = source_inventory(paths)
    datasets = []
    manifests = sorted((ROOT / "data").glob("*/manifest.json")) + [ROOT / "data_csmar/file_manifest.json"]
    for manifest in manifests:
        print(f"hashing {manifest.relative_to(ROOT)}", flush=True)
        try:
            datasets.append(inspect_dataset(manifest))
        except Exception as exc:
            datasets.append({"manifest": str(manifest.relative_to(ROOT)), "content_integrity": "ERROR",
                             "error": f"{type(exc).__name__}: {exc}", "no_lookahead_certified": False})
    incomplete = []
    for folder in sorted((ROOT / "data").iterdir()):
        if folder.is_dir() and not (folder / "manifest.json").exists() and any(folder.rglob("*.parquet")):
            incomplete.append({"directory": str(folder.relative_to(ROOT)), "status": "MANIFEST_MISSING"})
    models = [{"chain": key, "entrypoints": [{"path": p, "sha256": digest(ROOT / p) if (ROOT / p).exists() else None} for p in ps],
               "status": "NOT_CERTIFIED", "reason": "No current manifest-bound end-to-end replay plus independently verified historical vintages and execution isolation has been established for this chain."}
              for key, ps in MODEL_CHAINS.items()]
    report = {
        "schema": "certalpha.project-lookahead-certification-inventory/v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "NOT_CERTIFIED", "all_project_no_lookahead_certified": False,
        "scope": {"source_roots": ["certalpha/**/*.py", "scripts/**/*.py"],
                  "data_manifests": [str(p.relative_to(ROOT)) for p in manifests],
                  "outside_scope": ["legacy_revoked", "unregistered external inputs", "external model pretraining datasets", "UI code", "dynamic imports not inferable by static scan"],
                  "all_training_sites_are_review_candidates_not_proven_model_usage": True},
        "holdout": {"values_decoded": False, "models_or_metrics_evaluated": False,
                    "registered_file_bytes_read_for_hashes_only": True},
        "sources": sources, "datasets": datasets, "missing_manifests": incomplete,
        "model_chains": models,
        "required_before_certification": ["enumerated entrypoints and actual dependency closure",
            "full raw-to-portfolio replay per chain and version, with adversarial controls",
            "authenticated historical availability and revision chain",
            "external IO/cache isolation and research selection/exposure audit",
            "content-matching run, protocol, code, inputs and report manifests"],
    }
    report["inventory_sha256"] = hashlib.sha256(json.dumps(
        report, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    with (out / "inventory.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    summary = {"status": report["status"], "source_files": len(sources),
               "source_parse_errors": sum("error" in r for r in sources),
               "training_site_files": sum(bool(r.get("training_or_linear_algebra_sites")) for r in sources),
               "dataset_manifests": len(datasets),
               "verified_files": sum(sum(e["status"] == "MATCH" for e in d.get("files", [])) for d in datasets),
               "bad_files": sum(sum(e["status"] != "MATCH" for e in d.get("files", [])) for d in datasets),
               "incomplete_manifests": [d["manifest"] for d in datasets if d["content_integrity"] != "MATCH"],
               "missing_manifests": incomplete, "model_chains": len(models)}
    summary["inventory_sha256"] = report["inventory_sha256"]
    with (out / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 2  # Audit completed, certification admission denied.


if __name__ == "__main__":
    raise SystemExit(main())
