"""Known-answer tests for build-time raw CSMAR inventory binding."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_pku_csmar_data import raw_store_snapshot


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "data_csmar"
    (root / "TRD_Dalyr").mkdir(parents=True)
    data = root / "TRD_Dalyr" / "2022_p000.parquet"
    data.write_bytes(b"synthetic bytes")
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    manifest = {"tables": {"TRD_Dalyr": {"files": [
        {"file": "TRD_Dalyr/2022_p000.parquet", "sha256": digest[:16]}]}}}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root, data, manifest


def test_raw_snapshot_rejects_unregistered_missing_and_changed_data(store):
    root, data, _ = store
    first = raw_store_snapshot(root)
    assert first["file_count"] == 1
    extra = data.with_name("extra.parquet")
    extra.write_bytes(b"extra")
    with pytest.raises(RuntimeError, match="文件集"):
        raw_store_snapshot(root)
    extra.unlink()
    data.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="指纹不一致"):
        raw_store_snapshot(root)
    data.unlink()
    with pytest.raises(RuntimeError, match="文件集"):
        raw_store_snapshot(root)


def test_raw_snapshot_detects_path_traversal_and_duplicate_entries(store):
    root, _, manifest = store
    entry = manifest["tables"]["TRD_Dalyr"]["files"][0]
    manifest["tables"]["TRD_Dalyr"]["files"].append(dict(entry))
    p = root / "manifest.json"
    p.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="重复"):
        raw_store_snapshot(root)
    entry["file"] = "../outside.parquet"
    p.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="路径无效"):
        raw_store_snapshot(root)
