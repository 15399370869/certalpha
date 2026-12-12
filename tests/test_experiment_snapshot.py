"""Reproducibility and fail-closed checks with no data, ledger or holdout reads."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from certalpha import experiment_runtime as runtime, experiment_snapshot as snap
from certalpha.run_fingerprint import build_fileset_fingerprint, default_code_scopes


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")
    return path


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    write(root / "certalpha/__init__.py", "")
    write(root / "certalpha/late.py", "VERSION = 'first'")
    write(root / "scripts/_ws_run_factor.py", "print('worker')")
    write(root / "profiles/params.json", '{"lookback": 20}')
    write(root / "requirements.lock", "sample==1")
    write(root / ".env", "local config")
    write(root / "certalpha_runs/history.jsonl", "do not include")
    monkeypatch.delenv("CERTALPHA_EVAL_PROTOCOL_REGISTRY", raising=False)
    return root


@pytest.fixture
def capture(source, tmp_path, monkeypatch):
    # A tiny, non-executable environment exercises real copies, indices and hashes.
    base, site = tmp_path / "base", tmp_path / "site"
    version = "3.12.1"
    exe = write(base / runtime.PYTHON, "interpreter")
    write(base / ("Lib" if os.name == "nt" else "lib/python3.12") / "os.py", "stdlib")
    (base / "DLLs").mkdir()
    write(site / "sample.py", "lib-1")
    write(site / "sample-1.dist-info/METADATA", "Name: sample\nVersion: 1\n")
    write(site / "install.pth", "import live_checkout")
    write(site / "__editable___redirect.py", "pass")
    write(site / "sample-1.dist-info/direct_url.json", "private")
    write(site / "certalpha/__init__.py", "import live_checkout")
    monkeypatch.setattr(runtime, "_layout", lambda _: [
        str(base), str(exe), str(site), str(site), version, sys.platform, "machine", "abi"])

    def take(name):
        folder = tmp_path / "runs/workspace" / name
        folder.mkdir(parents=True, exist_ok=True)
        return snap.freeze_experiment(folder, source, str(exe), tmp_path / "runs/registry",
                                      store=tmp_path / "store")
    return take


def test_matches_certificate_binds_environment_and_no_credentials(capture, source, monkeypatch, tmp_path):
    for key in ("PYTHONPATH", "PYTHONHOME", "CERTALPHA_HOLDOUT_TOKEN", "OPENAI_API_KEY"):
        monkeypatch.setenv(key, "private-sentinel")
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    a = capture("one")
    worker = source / "scripts/_ws_run_factor.py"
    cmd, env, cwd = a.launch([sys.executable, str(worker), "--demo"])
    assert cwd == a.root and Path(cmd[0]) == a.runtime.python
    assert cmd[-2:] == [str(cwd / "scripts/_ws_run_factor.py"), "--demo"]
    assert {"-B", "-S", "-P"} <= set(cmd)
    assert env["OMP_NUM_THREADS"] == "3"
    assert "private-sentinel" not in str(env) + a.receipt.read_text("utf-8")
    assert not (cwd / ".env").exists() and not (cwd / "certalpha_runs").exists()
    assert Path(env["CERTALPHA_EXPERIMENT_RUNS"]) == tmp_path / "runs"
    assert not any((a.runtime.home / "packages" / key).exists() for key in (
        "install.pth", "__editable___redirect.py", "sample-1.dist-info/direct_url.json", "certalpha"))
    fp = build_fileset_fingerprint(source, section="code", scopes=default_code_scopes(source))
    assert fp["root_sha256"] == a.reference["code_sha256"]
    assert snap.verify_receipt(a.receipt, store=tmp_path / "store",
                               expected_sha256=a.reference["receipt_sha256"])["packages"] == ["sample==1"]
    assert not worker.samefile(cwd / "scripts/_ws_run_factor.py")
    with pytest.raises(FileExistsError):
        capture("one")
    with pytest.raises(ValueError, match="unsupported"):
        a.launch(["python", "some_other_script.py"])


def test_change_after_queue_and_next_run(capture, source, tmp_path, monkeypatch):
    a, b = capture("a"), capture("b")
    assert a.root == b.root and a.runtime == b.runtime
    assert a.reference["receipt_sha256"] != b.reference["receipt_sha256"]
    write(source / "certalpha/late.py", "VERSION = 'second'")
    write(tmp_path / "site/sample.py", "lib-2-new")
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    c = capture("c")
    assert a.root != c.root and a.runtime.home != c.runtime.home
    assert a.reference["environment_sha256"] != c.reference["environment_sha256"]
    assert (a.runtime.home / "packages/sample.py").read_text() == "lib-1"
    assert "first" in (a.root / "certalpha/late.py").read_text()
    assert "second" in (c.root / "certalpha/late.py").read_text()
    a.accept({"fingerprints": {"code": a.reference["code_sha256"]}})
    with pytest.raises(ValueError, match="fingerprint"):
        a.accept({"fingerprints": {"code": c.reference["code_sha256"]}})
    with pytest.raises(ValueError, match="binding"):
        a.accept({"experiment_snapshot": c.reference})


@pytest.mark.parametrize("target", ["receipt", "code", "runtime", "injected"])
def test_tamper_before_start_and_before_publication(capture, target):
    a = capture("a")
    write({"receipt": a.receipt, "code": a.root / "certalpha/late.py",
           "runtime": a.runtime.python, "injected": a.root / "scripts/injected.py"}[target], "changed")
    with pytest.raises(ValueError, match="changed"):
        a.launch(["python", "_ws_run_factor.py"])
    with pytest.raises(ValueError, match="changed"):
        a.accept({"evaluated": True})


def test_external_registry_is_frozen_without_changing_code(capture, tmp_path, monkeypatch):
    override = write(tmp_path / "custom.json", '{"version":1}')
    monkeypatch.setenv("CERTALPHA_EVAL_PROTOCOL_REGISTRY", str(override))
    a = capture("external")
    write(override, '{"version":2}')
    b = capture("changed")
    assert a.reference["code_sha256"] == b.reference["code_sha256"]
    assert a.reference["source_sha256"] != b.reference["source_sha256"]
    assert json.loads(Path(a.env["CERTALPHA_EVAL_PROTOCOL_REGISTRY"]).read_bytes())["version"] == 1


def test_unstable_source_rejected(capture, monkeypatch, source):
    publish = snap.publish

    def editing(stage, target):
        publish(stage, target)
        write(source / "profiles/params.json", "{}")
    monkeypatch.setattr(snap, "publish", editing)
    with pytest.raises(ValueError, match="during capture"):
        capture("changing")


def test_snapshot_failure_does_not_debit_or_dispatch(tmp_path, monkeypatch):
    from scripts import workspace_server as ws
    from certalpha import dual_track, _paths
    from certalpha.research_chat import _Tools

    registry = tmp_path / "registry.jsonl"
    monkeypatch.setattr(_paths, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(ws, "WORKDIR", tmp_path / "workspace")
    monkeypatch.setattr(ws, "HISTORY_FILE", tmp_path / "workspace/history.jsonl")
    monkeypatch.setattr(dual_track, "resolve_registry", lambda *a, **kw: registry)

    def broken(*args, **kwargs):
        raise ValueError("capture interrupted")
    monkeypatch.setattr(snap, "freeze_experiment", broken)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("worker started"))
    runner = ws.ResearchRunner()
    runner.mode = "python_script"
    factor = dict(name="test", hypothesis="test", data_source="csmar", universe="hs300",
                  expression="rank(delay(close,20))")
    with pytest.raises(ValueError, match="capture interrupted"):
        runner.start("prescreen", factor)
    tools = _Tools.__new__(_Tools)
    tools.sources, tools.demo_fallback = [], False
    receipt = tools.mine_factor(**factor)
    assert "capture interrupted" in receipt.message and receipt.execution_status == "not_executed"
    assert not registry.exists() and not runner.runs


def test_running_worker_late_import_is_independent_of_checkout(source, tmp_path, monkeypatch):
    """Real CPython subprocess. The module is first imported after a coordinated edit."""
    write(source / "scripts/_ws_run_factor.py", """
import json, sys
print('ready', flush=True)
input()
from certalpha import late
import numpy
print(json.dumps([late.VERSION, late.__file__, sys.executable, sys.prefix, numpy.__file__]))
""")
    # Share the existing Python replica, keeping this fixture's code store temporary.
    replica = runtime.freeze_runtime(snap.STORE / "runtime", sys.executable)
    monkeypatch.setattr(snap, "freeze_runtime", lambda *args: replica)

    def start(name):
        run = tmp_path / "runs/workspace" / name
        run.mkdir(parents=True)
        experiment = snap.freeze_experiment(run, source, sys.executable, tmp_path / "registry",
                                            store=tmp_path / "artifacts")
        cmd, env, cwd = experiment.launch([sys.executable, "_ws_run_factor.py"])
        with subprocess.Popen(cmd, cwd=cwd, env=env, text=True, encoding="utf-8",
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as child:
            try:
                assert child.stdout.readline().strip() == "ready"
                if name == "old":
                    write(source / "certalpha/late.py", "VERSION = 'second'")
                out, err = child.communicate("\n", timeout=90)
            finally:
                if child.poll() is None:
                    child.kill()
        assert child.returncode == 0, err
        value, location, exe, prefix, numpy = json.loads(out)
        assert Path(location).is_relative_to(experiment.root)
        assert Path(exe) == replica.python and Path(prefix) == replica.home
        assert Path(numpy).is_relative_to(replica.home)
        experiment.verify()
        return value

    assert start("old") == "first"
    assert start("new") == "second"


def test_mismatched_final_identity_cannot_be_accepted(capture):
    experiment = capture("proof")
    code = experiment.reference["code_sha256"]
    bound = {"code_hash": code, "data_hash": "f" * 64}
    result = {"evaluated": True, "evaluation_protocol": {"runtime": bound},
              "fingerprints": {"code": code, "data": "f" * 64}}
    experiment.accept(result)
    bound["code_hash"] = "b" * 64
    with pytest.raises(ValueError, match="protocol code"):
        experiment.accept(result)
    bound["code_hash"] = code
    bound["data_hash"] = "d" * 64
    with pytest.raises(ValueError, match="protocol data"):
        experiment.accept(result)
    with pytest.raises(ValueError, match="missing experiment code"):
        experiment.accept({"evaluated": True})


def test_research_memory_rechecks_new_receipts_and_keeps_legacy_compatibility(tmp_path):
    from certalpha import kb_indexer as kb
    from test_memory_protocol import bound_pair, write_history

    row, report = bound_pair(tmp_path)
    history = tmp_path / "history.jsonl"
    write_history(history, [(row, report)])
    assert kb._checked_snapshot(row, history)[1] == ""
    identity = dict(schema=snap.SCHEMA, run_id=row["runId"], code_sha256=report["fingerprints"]["code"],
                    source_sha256="a" * 64, runtime_sha256="b" * 64, environment_sha256="c" * 64)
    receipt = write(tmp_path / row["runId"] / snap.RECEIPT, json.dumps(identity))
    ref = dict(identity, receipt_sha256=runtime.file_hash(receipt))
    row["experiment_snapshot"] = report["experiment_snapshot"] = ref
    write_history(history, [(row, report)])
    assert kb._checked_snapshot(row, history)[1] == ""
    assert kb.record_denial(dict(row, experiment_snapshot={}), report) == "INVALID_EXPERIMENT_SNAPSHOT"
    write(receipt, "{}")
    assert kb._checked_snapshot(row, history)[1] == "INVALID_EXPERIMENT_SNAPSHOT"
    assert kb._snapshot(row, history) == {}
