"""Rebuild every registered base feature on fixed development prefixes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from certalpha import pku_data
from certalpha.full_pipeline_lookahead import _compare_value
from scripts.build_pku_csmar_data import feature_frames


FIELDS = ("open", "high", "low", "close", "volume", "amount")


def build(frames):
    return {name: value.astype("float32") for name, value in feature_frames(
        *(frames[name] for name in FIELDS))}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("use a new evidence path")
    provenance = pku_data.provenance()
    if pd.Timestamp(provenance["date_range"][1]) >= pd.Timestamp(pku_data.FINAL_VAL_START):
        raise RuntimeError("development-only dataset required")
    source = {name: pku_data.load_panel("train", name) for name in FIELDS}
    codes = sorted(source["close"].columns)[:32]
    source = {name: value.iloc[:160].loc[:, codes] for name, value in source.items()}
    full = build(source)
    manifest = pku_data.load_feature_manifest()
    expected = {item for group in manifest["families"].values() for item in group}
    if set(full) != expected:
        raise RuntimeError("actual feature generator differs from registered feature manifest")
    stored = {}
    for name in sorted(full):
        stored[name] = pku_data.load_registered_parquet(
            pku_data.DATA / "features" / f"{name}.parquet").reindex_like(full[name])
    stored_comparison = {name: _compare_value(full[name], stored[name]) for name in sorted(full)}
    points = []
    for position in (80, 120, 159):
        date = source["close"].index[position]
        cut = build({name: value.loc[:date] for name, value in source.items()})
        comparisons = {name: _compare_value(full[name].loc[:date], cut[name]) for name in sorted(full)}
        points.append({"as_of": date.isoformat(), "equal": all(x["equal"] for x in comparisons.values()),
                       "comparisons": comparisons})
    report = {
        "schema": "certalpha.pku-feature-prefix-replay/v1",
        "verdict": "passed" if all(x["equal"] for x in stored_comparison.values())
                   and all(x["equal"] for x in points) else "failed",
        "feature_count": len(full), "probe_count": len(points),
        "stored_feature_bytes_match_rebuild": all(x["equal"] for x in stored_comparison.values()),
        "stored_comparison": stored_comparison, "points": points,
        "sample_date_range": [source["close"].index[0].isoformat(), source["close"].index[-1].isoformat()],
        "security_count": len(codes), "selection_rule": "first 160 dates; lexical first 32 codes",
        "prepared_manifest_sha256": pku_data.batch_data_manifest_hash(),
        "holdout_values_read": False, "labels_read": False,
        "data_layer_no_lookahead_certified": False,
        "claim_boundary": "Proves the 30 registered base-feature formulas reproduce stored development bytes on this fixed sample and are prefix invariant at three probes. It does not authenticate raw historical vintages, prepared panels, universe membership, labels or model fitting.",
        "code_sha256": {p: digest(ROOT / p) for p in (
            "scripts/build_pku_csmar_data.py", "scripts/audit_pku_feature_prefix.py",
            "certalpha/pku_data.py", "certalpha/full_pipeline_lookahead.py")},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({"verdict": report["verdict"], "features": len(full),
                      "probes": len(points), "out": str(out)}, ensure_ascii=False))
    return 0 if report["verdict"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
