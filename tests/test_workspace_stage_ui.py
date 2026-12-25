import json

import pytest

from scripts import stage_workspace_ui as stage


def test_atomic_entry_and_concurrent_publish(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    ui = root / "webapp-ui"
    dist = ui / "dist"
    dist.mkdir(parents=True)
    for key, path in (("ROOT", root), ("UI", ui), ("LIVE", dist)):
        monkeypatch.setattr(stage, key, path)
    entry = dist / "index.html"
    entry.write_text("old")
    folder = tmp_path / "release"
    build = folder / "build"
    (build / "assets").mkdir(parents=True)
    (build / "index.html").write_text("new")
    (build / "assets" / "bundle.js").write_text("new asset")
    (folder / "previous.html").write_text("old")
    before = stage.identity()
    (folder / "stage.json").write_text(json.dumps({"before":before,"files":stage.files(build)}))
    (ui / "index.html").write_text("concurrent")
    with pytest.raises(RuntimeError, match="Stale"):
        stage.publish(folder, False)
    assert entry.read_text() == "old"
    (ui / "index.html").unlink()
    stage.publish(folder, False)
    assert entry.read_text() == "new"
    stage.publish(folder, True)
    assert entry.read_text() == "old"
    entry.write_text("another version")
    with pytest.raises(RuntimeError, match="Another deployment"):
        stage.publish(folder, True)
    assert entry.read_text() == "another version"
    with pytest.raises(RuntimeError):
        with stage.exclusive():
            raise RuntimeError("simulate interrupted build")
    with stage.exclusive():
        assert (ui / ".stage-ui.lock").exists()
