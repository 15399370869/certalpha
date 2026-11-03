"""Exercise cloud packaging on synthetic data, never on evaluation results."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from certalpha import pku_data

path = Path(__file__).resolve().parents[1] / "cloud_pku/scripts/build_cloud_bundle.py"
spec = importlib.util.spec_from_file_location("cloud_bundle_boundary", path)
cloud = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cloud)


def make_source(root):
    dates = pd.to_datetime(["2023-08-07", "2023-08-08", "2023-08-09"])
    for name in cloud.PANEL_FILES:
        p = root / "panel_train" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"A": [1., 2., 3.]}, index=dates).to_parquet(p)
    p = root / "features" / "test.parquet"
    p.parent.mkdir()
    pd.DataFrame({"A": [1., 2., 3.]}, index=dates).to_parquet(p)
    (root / "feature_manifest.json").write_text(json.dumps({"families": {"x": ["test"]}, "feature_count": 1}))
    (root / "provenance.json").write_text(json.dumps({"schema": "certalpha-pku-csmar-v1",
        "source_provider": "CSMAR", "raw_root": r"D:\source\data_csmar", "retired_inputs": [],
        "date_range": ["2018-01-01", "2024-12-31"],
        "security_scope": {"source": "CSMAR TRD_Dalyr.Markettype", "included_codes": [1,4,16,32,64],
                           "unknown_or_missing": "excluded for that date"}}))
    for rel in ("factory/candidates.parquet", *[f"nested/fold{i}/factory/candidates.parquet" for i in (1, 2, 3)]):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"expression": ["close"]}).to_parquet(p)
    entries = [{"rel": p.relative_to(root).as_posix(), "bytes": p.stat().st_size,
                "sha256": cloud.sha256(p)} for p in root.rglob("*") if p.is_file()]
    (root / "manifest.json").write_text(json.dumps(cloud._sealed({"files": entries})))


def test_cloud_excludes_reserved_rows_and_binds_new_manifest(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    make_source(source)
    out = tmp_path / "out"
    out.mkdir()
    cloud.build_development_data(source, out)
    for p in [out / "panel_train/close.parquet", out / "features/test.parquet"]:
        frame = pd.read_parquet(p)
        assert frame.index.tolist() == [pd.Timestamp("2023-08-07")]
    monkeypatch.setattr(pku_data, "DATA", out)
    monkeypatch.setattr(pku_data, "PROVENANCE_FILE", out / "provenance.json")
    monkeypatch.setattr(pku_data, "MANIFEST_FILE", out / "manifest.json")
    monkeypatch.delenv("CERTALPHA_BATCH_DATA_MANIFEST", raising=False)
    pku_data._VERIFIED.clear()
    assert len(pku_data.load_panel("train", "close")) == 1
    assert pku_data.provenance()["development_boundary_exclusive"] == "2023-08-08"


def test_cloud_rejects_changed_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    make_source(source)
    (source / "feature_manifest.json").write_text("{}")
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(RuntimeError, match="unregistered or changed"):
        cloud.build_development_data(source, out)
