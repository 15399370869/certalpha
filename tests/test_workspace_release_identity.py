from hashlib import sha256
import io
import json
import sys

import pytest

from certalpha import build_identity as identity
from scripts import verify_workspace_build as release


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    ui = tmp_path / "webapp-ui"
    dist = ui / "dist"
    (ui / "public").mkdir(parents=True)
    (ui / "public/icon.svg").write_bytes(b"svg")
    (dist / "assets").mkdir(parents=True)
    (dist / "assets/app.js").write_bytes(b"app")
    (dist / "index.html").write_bytes(b"page\r\n")
    monkeypatch.setattr(identity, "git_state", lambda root: dict(
        commit="a" * 40, branch="release", dirty=False))
    monkeypatch.setattr(release.subprocess, "run", lambda *args, **kwargs: None)
    return tmp_path, dist


def test_startup_cannot_be_promoted_by_disk_replacement(checkout):
    root, dist = checkout
    (dist / "build-manifest.json").write_text(json.dumps(identity.manifest(root, dist)))
    initial = identity.startup(root, dist)
    assert initial["hashes_match"] and not initial["verified"]
    release.build(root, dist)
    assert not identity.check_running(root, dist, initial)["verified"]
    started = identity.startup(root, dist)
    assert identity.check_running(root, dist, started)["verified"]
    (dist / "index.html").write_bytes(b"page\n")
    changed = identity.check_running(root, dist, started)
    assert not changed["verified"] and not changed["runtime_match"]
    assert {"index_sha256", "frontend_sha256"} <= set(changed["changed"])


def test_changed_source_during_build(checkout, monkeypatch):
    root, dist = checkout
    def change(*args, **kwargs):
        (root / "webapp-ui/public/icon.svg").write_bytes(b"change")
    monkeypatch.setattr(release.subprocess, "run", change)
    with pytest.raises(SystemExit, match="changed"):
        release.build(root, dist)
    assert not (dist / "build-manifest.json").exists()


def test_dirty_source_or_manual_stamp_rejected(checkout, monkeypatch):
    root, dist = checkout
    monkeypatch.setattr(identity, "git_state", lambda root: dict(commit="c", branch="b", dirty=True))
    with pytest.raises(SystemExit, match="clean"):
        release.build(root, dist)
    monkeypatch.setattr(sys, "argv", ["verify_workspace_build.py", "--stamp"])
    with pytest.raises(SystemExit) as caught:
        release.main()
    assert caught.value.code == 2


def test_remote_project_and_every_asset_required(checkout, monkeypatch):
    root, dist = checkout
    (dist / "icon.svg").write_bytes(b"icon")
    release.build(root, dist)
    state = identity.startup(root, dist)
    live = identity.check_running(root, dist, state)
    payload = dict(build=live, project_id=sha256(root.resolve().as_posix().lower().encode()).hexdigest())
    remote = {p.relative_to(dist).as_posix(): p.read_bytes() for p in dist.rglob("*") if p.is_file()}

    class Server:
        def open(self, url, timeout):
            path = url.split("/", 3)[-1]
            if path == "api/workspace/health?verify=1":
                return io.BytesIO(json.dumps(payload).encode())
            return io.BytesIO(remote[path])
    monkeypatch.setattr(release, "build_opener", lambda *args: Server())
    assert release.check_live(root, dist, state, 8600)
    live["runtime_match"] = False
    assert not release.check_live(root, dist, state, 8600)
    report = {}
    assert not release.check_live(root, dist, state, 8600, report, compare_assets=True)
    assert report["assets_match"] and report["checked_files"] == len(remote)
    live["runtime_match"] = True
    remote["icon.svg"] = b"stale"
    assert not release.check_live(root, dist, state, 8600)
    remote["icon.svg"] = b"icon"
    payload["project_id"] = "other"
    report = {}
    assert not release.check_live(root, dist, state, 8600, report, compare_assets=True)
    assert report["checked_files"] == 0


def test_file_drift_reports_relative_paths_only(checkout):
    root, dist = checkout
    release.build(root, dist)
    files = {}
    started = identity.startup(root, dist, files)
    assert "webapp-ui/public/icon.svg" in files
    (root / "webapp-ui/public/icon.svg").unlink()
    (root / "webapp-ui/public/next.svg").write_bytes(b"new")
    (dist / "assets/app.js").write_bytes(b"modified")
    state = identity.check_running(root, dist, started, files)
    assert not state["verified"] and "runtime_drift" in state["issues"]
    assert state["changed_file_count"] == 3
    assert {r["kind"] for r in state["changed_files"]} == {"modified","added","removed"}
    assert str(root) not in str(state)


def test_manifest_replacement_and_escaped_source(checkout):
    root, dist = checkout
    source = root / "webapp-ui/public/code.ts"
    source.write_bytes(br"a\r\nb")
    release.build(root, dist)
    started = identity.startup(root, dist)
    source.write_bytes(br"a\nb")
    assert "source_sha256" in identity.check_running(root, dist, started)["changed"]
    source.write_bytes(br"a\r\nb")
    manifest = dist / "build-manifest.json"
    manifest.write_bytes(manifest.read_bytes()+b" ")
    state = identity.check_running(root, dist, started)
    assert not state["verified"] and "manifest_sha256" in state["changed"]


def test_no_manifest_diagnostic(checkout):
    root, dist = checkout
    assert "manifest_missing" in identity.startup(root, dist)["issues"]
