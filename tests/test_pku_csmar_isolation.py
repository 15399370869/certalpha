# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path


REPO = Path(__file__).resolve().parent.parent


def test_active_pku_code_has_no_task5_dependency():
    offenders = []
    for path in sorted((REPO / "scripts").glob("pku_*.py")):
        text = path.read_text(encoding="utf-8", errors="replace").lower()
        if "task5_data" in text or "task5_" in text or "certalpha_task5_data" in text:
            offenders.append(path.name)
    assert offenders == []


def test_pku_profiles_are_csmar_only():
    offenders = []
    for path in sorted((REPO / "profiles" / "pku_certalpha").glob("*.json")):
        if path.name == "active_evidence_registry_v1.json":
            doc = json.loads(path.read_text(encoding="utf-8"))
            for entry in doc.get("entries", []):
                if "task5" in json.dumps(entry, ensure_ascii=False).lower():
                    assert entry.get("status") == "REVOKED"
                    assert all(entry.get(flag) is False for flag in (
                        "counts_toward_completion", "include_in_model_leaderboard",
                        "include_in_homepage", "include_in_defense"))
            continue
        text = path.read_text(encoding="utf-8", errors="replace").lower()
        if "task5_data" in text or "task5_" in text or '"wind"' in text:
            offenders.append(path.name)
    assert offenders == []


def test_csmar_provenance_and_manifest():
    from certalpha import pku_data
    doc = pku_data.provenance()
    assert doc["source_provider"] == "CSMAR"
    assert doc["retired_inputs"] == []
    assert pku_data.batch_data_manifest_hash()
    close = pku_data.load_panel("train", "close")
    assert len(close) > 0 and close.shape[1] > 0


def test_cloud_and_ui_use_csmar_names():
    cfg = json.loads((REPO / "cloud_pku" / "config" / "cloud_jobs.json").read_text(encoding="utf-8"))
    env = cfg["mandatory_env"]
    assert env["CERTALPHA_PKU_CSMAR_DATA"] == "/workspace/input/pku_csmar"
    assert "CERTALPHA_TASK5_DATA" not in env
    for rel in (
        "cloud_pku/scripts/build_cloud_bundle.py",
        "cloud_pku/scripts/run_pku_pipeline.py",
        "webapp-ui/src/components/AIGenPanel.tsx",
        "webapp-ui/src/pages/Runs.tsx",
        "webapp-ui/src/lib/api.ts",
    ):
        text = (REPO / rel).read_text(encoding="utf-8", errors="replace").lower()
        assert "data_wind" not in text
        assert "wind_loader" not in text
        assert "certalpha_task5_data" not in text
        assert 'value="wind"' not in text
        assert "wind_installed" not in text


def test_retired_task5_assets_absent():
    assert not (REPO.parent / "task5_data").exists()
    assert not (REPO / "task5_data_dev_v6.zip").exists()
    assert list((REPO / "scripts").glob("task5_*.py")) == []
    assert list((REPO / "certalpha").glob("task5_*.py")) == []
    assert list(REPO.rglob("task5_*.pyc")) == []



def _run_direct():
    tests = [
        test_active_pku_code_has_no_task5_dependency,
        test_pku_profiles_are_csmar_only,
        test_csmar_provenance_and_manifest,
        test_cloud_and_ui_use_csmar_names,
        test_retired_task5_assets_absent,
    ]
    passed = 0
    for test in tests:
        try:
            test()
            passed += 1
            print(f"[OK] {test.__name__}")
        except Exception as exc:
            print(f"[FAIL] {test.__name__}: {exc}")
    print(json.dumps({"passed": passed, "total": len(tests),
                      "status": "pass" if passed == len(tests) else "fail"},
                     ensure_ascii=False))
    raise SystemExit(0 if passed == len(tests) else 1)


if __name__ == "__main__":
    _run_direct()

