"""Bind one workspace experiment to immutable code and Python file copies."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .evidence_integrity import _relative
from .experiment_runtime import Runtime, _linked, _tree, digest, file_hash, freeze_runtime, publish
from .run_fingerprint import _section_root, default_code_scopes

RECEIPT = "experiment_snapshot.json"
SCHEMA = "certalpha-experiment-snapshot-v1"
STORE = Path(__file__).resolve().parents[1] / ".runtime" / "experiments"
_FLAGS = ["-B", "-S", "-P", "-X", "utf8"]
_WORKERS = {"_ws_run_factor.py", "confirmation_worker.py"}
_DEFAULT_PROTOCOL = "profiles/pku_certalpha/evaluation_protocol_registry_v1.json"


def _source(root, registry):
    """Read once, retaining the exact bytes we hashed, including uncommitted edits."""
    scopes = default_code_scopes(root)
    paths = {p for pattern in scopes for p in root.glob(pattern) if p.is_file()}
    calendars = set(root.glob("certalpha/strategy_calendars/*.json"))
    seen = {root}
    blobs, files = {}, []
    for path in sorted(paths | calendars, key=lambda p: p.as_posix()):
        key = _relative(path.relative_to(root).as_posix())
        component = path
        while component not in seen:
            if _linked(component.lstat()):
                raise ValueError(f"experiment source link refused: {key}")
            seen.add(component)
            component = component.parent
        blob = blobs[key] = path.read_bytes()
        if path in paths:
            files.append(dict(path=key, size_bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest()))
    if len({key.casefold() for key in blobs}) != len(blobs):
        raise ValueError("case-insensitive source collision")
    if registry:
        path = Path(registry).absolute()
        if path != root / _DEFAULT_PROTOCOL:
            if _linked(path.lstat()):
                raise ValueError("evaluation registry link refused")
            blobs["experiment_protocol.json"] = path.read_bytes()
    code = _section_root("code", {"scopes": scopes, "files": files})
    return blobs, code


def _code_digest(blobs):
    return digest({key: hashlib.sha256(data).hexdigest() for key, data in blobs.items()})


def _verify_code(root, sha):
    if root.resolve() != root or digest({k: file_hash(p) for k, p, _ in _tree(root)}) != sha:
        raise ValueError("experiment code snapshot changed")


def _capture_code(root, store, registry):
    blobs, code = _source(root, registry)
    sha = _code_digest(blobs)
    destination = store / sha[:24]
    if not destination.exists():
        store.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix="new-", dir=store))
        try:
            for name, data in blobs.items():
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            publish(stage, destination)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    _verify_code(destination, sha)
    if _source(root, registry) != (blobs, code):
        raise ValueError("experiment source changed during capture")
    return destination, dict(source_sha256=sha, code_sha256=code, files=len(blobs),
                             lock_sha256=hashlib.sha256(blobs["requirements.lock"]).hexdigest()
                             if "requirements.lock" in blobs else None)


def _environment(root, origin, runtime, runs, registry):
    from ._paths import DATA_DIR, LOCKS_DIR

    # Never inherit credentials, PYTHONHOME, PYTHONPATH, user site or an ambient
    # confirmation capability. The parent hands a token only to the outer worker.
    env = {key: os.environ[key] for key in
           ("SYSTEMROOT", "WINDIR", "COMSPEC", "OS", "TEMP", "TMP", "TMPDIR",
            "SYSTEMDRIVE", "LANG", "LC_ALL", "TZ") if key in os.environ}
    csmar = origin / "data_csmar"
    if not csmar.is_dir():
        csmar = origin.parent / "data_csmar"
    paths = [str(runtime.python.parent)]
    if os.name == "nt":
        paths += [str(Path(env["SYSTEMROOT"]) / "System32"), env["SYSTEMROOT"]]
    else:
        paths += os.defpath.split(os.pathsep)
    env.update(
        PATH=os.pathsep.join(paths), PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
        PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
        PYTHONPATH=os.pathsep.join(map(str, (root, runtime.home / "packages"))),
        CERTALPHA_EXPERIMENT_ORIGIN=str(origin), CERTALPHA_EXPERIMENT_RUNS=str(runs),
        CERTALPHA_DATA=str(Path(os.environ.get("CERTALPHA_DATA") or DATA_DIR).resolve()),
        CERTALPHA_LOCKS=str(Path(os.environ.get("CERTALPHA_LOCKS") or LOCKS_DIR).resolve()),
        CERTALPHA_CSMAR_DIR=str(Path(os.environ.get("CERTALPHA_CSMAR_DIR") or csmar).resolve()),
        CERTALPHA_HYP_REGISTRY=str(registry),
        CERTALPHA_EVAL_PROTOCOL_REGISTRY=str(root / ("experiment_protocol.json"
            if (root / "experiment_protocol.json").is_file() else _DEFAULT_PROTOCOL)),
        CERTALPHA_NO_WEB="1",
    )
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(max(1, int(os.environ.get(key) or "1")))
    if os.environ.get("CERTALPHA_NO_IMPACT"):
        env["CERTALPHA_NO_IMPACT"] = "1"
    return env


@dataclass(frozen=True)
class Experiment:
    root: Path
    runtime: Runtime
    receipt: Path
    reference: dict
    env: dict

    def verify(self):
        if file_hash(self.receipt) != self.reference["receipt_sha256"]:
            raise ValueError("experiment receipt changed")
        _verify_code(self.root, self.reference["source_sha256"])
        self.runtime.verify()

    def launch(self, cmd):
        script = Path(cmd[1]).name
        if script not in _WORKERS or not (self.root / "scripts" / script).is_file():
            raise ValueError("missing or unsupported experiment worker")
        self.verify()
        return [str(self.runtime.python), *_FLAGS, str(self.root / "scripts" / script),
                *cmd[2:]], self.env.copy(), self.root

    def accept(self, result):
        self.verify()
        check_result(result, self.reference)


def check_result(result, reference):
    fp = result.get("fingerprints") or {}
    if (fp.get("code") or fp.get("real_byte_verified")) and fp.get("code") != reference["code_sha256"]:
        raise ValueError("worker code fingerprint differs from experiment snapshot")
    bound = (result.get("evaluation_protocol") or {}).get("runtime") or {}
    if bound.get("code_hash") and bound["code_hash"] != reference["code_sha256"]:
        raise ValueError("evaluation protocol code differs from experiment snapshot")
    if result.get("evaluated") is True and not result.get("demo"):
        if not fp.get("code") or bound.get("code_hash") != fp["code"]:
            raise ValueError("missing experiment code binding")
        if not fp.get("data") or bound.get("data_hash") != fp["data"]:
            raise ValueError("evaluation protocol data differs from worker fingerprint")
    if result.get("experiment_snapshot", reference) != reference:
        raise ValueError("worker experiment binding mismatch")
    result["experiment_snapshot"] = reference.copy()


def freeze_experiment(run_dir, origin, python, registry, *, store=STORE, runs=None):
    """Prepare before admission. Live ledgers, data and authorizations stay external."""
    run_dir, origin, store = Path(run_dir).resolve(), Path(origin).resolve(), Path(store).resolve()
    root, source = _capture_code(origin, store / "code", os.environ.get("CERTALPHA_EVAL_PROTOCOL_REGISTRY"))
    runtime = freeze_runtime(store / "runtime", python)
    env = _environment(root, origin, runtime, runs or run_dir.parent.parent, Path(registry).resolve())
    settings = {k: v for k, v in env.items() if k.endswith("_NUM_THREADS") or k in
                ("LANG", "LC_ALL", "TZ", "PYTHONHASHSEED", "CERTALPHA_NO_IMPACT")}
    ref = dict(schema=SCHEMA, run_id=run_dir.name, **source, runtime_sha256=runtime.sha256,
               environment_sha256=digest([runtime.sha256, settings, _FLAGS]))
    data = dict(**ref, interpreter=runtime.details, settings=settings, flags=_FLAGS,
                runtime_inventory=runtime.stamp, packages=runtime.packages())
    receipt = run_dir / RECEIPT
    with receipt.open("x", encoding="utf-8") as f:
        json.dump(data, f, sort_keys=True, ensure_ascii=False, indent=2)
    ref["receipt_sha256"] = file_hash(receipt)
    env["CERTALPHA_EXPERIMENT_RECEIPT"] = str(receipt)
    env["CERTALPHA_EXPERIMENT_REF"] = json.dumps(ref, sort_keys=True)
    return Experiment(root, runtime, receipt, ref, env)


def current_experiment(run_dir):
    """Rebind the nested confirmation process to the exact parent snapshot."""
    value = os.environ.get("CERTALPHA_EXPERIMENT_REF")
    if not value:
        if os.environ.get("CERTALPHA_EXPERIMENT_ORIGIN"):
            raise ValueError("missing experiment reference")
        return None
    ref = json.loads(value)
    receipt = Path(os.environ["CERTALPHA_EXPERIMENT_RECEIPT"])
    root = Path(__file__).resolve().parents[1]
    home = Path(sys.executable).resolve().parent
    if os.name != "nt":
        home = home.parent
    if (ref["schema"] != SCHEMA or ref["run_id"] != Path(run_dir).name
            or receipt.resolve() != Path(run_dir).resolve() / RECEIPT
            or root.name != ref["source_sha256"][:24] or home.name != ref["runtime_sha256"][:24]
            or not (sys.flags.no_site and sys.flags.safe_path and sys.flags.dont_write_bytecode)):
        raise ValueError("worker did not start from its assigned snapshot")
    data = json.loads(receipt.read_text("utf-8"))
    runtime = Runtime(home, ref["runtime_sha256"], data["runtime_inventory"], data["interpreter"])
    expected_path = os.pathsep.join(map(str, (root, home / "packages")))
    if (Path(sys.executable).resolve() != runtime.python or Path(sys.prefix).resolve() != home
            or os.environ.get("PYTHONPATH") != expected_path
            or any(os.environ.get(key) != value for key, value in data["settings"].items())
            or any(data.get(key) != value for key, value in ref.items() if key != "receipt_sha256")):
        raise ValueError("worker environment differs from snapshot")
    experiment = Experiment(root, runtime, receipt, ref, dict(os.environ))
    experiment.verify()
    return experiment


def verify_receipt(receipt, *, store=STORE, expected_sha256=None):
    """Offline full audit. Does not import captured code or execute a backtest."""
    receipt = Path(receipt)
    if expected_sha256 and file_hash(receipt) != expected_sha256:
        raise ValueError("experiment receipt digest mismatch")
    data = json.loads(receipt.read_text("utf-8"))
    if data.get("schema") != SCHEMA or receipt.parent.name != data.get("run_id"):
        raise ValueError("invalid experiment receipt")
    for name in ("source_sha256", "runtime_sha256", "code_sha256"):
        value = data[name]
        if len(value) != 64 or set(value) - set("0123456789abcdef"):
            raise ValueError("invalid experiment digest")
    store = Path(store).resolve()
    root = store / "code" / data["source_sha256"][:24]
    _verify_code(root, data["source_sha256"])
    if _source(root, None)[1] != data["code_sha256"]:
        raise ValueError("experiment code certificate mismatch")
    sha = data["runtime_sha256"]
    runtime = Runtime(store / "runtime" / sha[:24], sha, data["runtime_inventory"], data["interpreter"])
    runtime.verify(deep=True)
    if (digest([sha, data["settings"], data["flags"]]) != data["environment_sha256"]
            or runtime.packages() != data["packages"]):
        raise ValueError("experiment environment mismatch")
    return data


def launch_direct(script, run_dir, argv, *, token=None):
    """Route a standalone command through the same isolation boundary."""
    import subprocess
    from ._paths import RUNS_DIR
    from .dual_track import resolve_registry

    script = Path(script).resolve()
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    experiment = freeze_experiment(run_dir, script.parents[1], sys.executable,
                                   resolve_registry(), runs=RUNS_DIR)
    cmd, env, cwd = experiment.launch([sys.executable, script, *argv])
    if token and script.name == "confirmation_worker.py":
        env["CERTALPHA_HOLDOUT_TOKEN"] = token
    proc = subprocess.run(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, encoding="utf-8")
    experiment.verify()
    for line in proc.stdout.splitlines():
        if line.startswith("##WS_RESULT## "):
            result = json.loads(line[len("##WS_RESULT## "):])
            check_result(result, experiment.reference)
            line = "##WS_RESULT## " + json.dumps(result, ensure_ascii=False)
        print(line)
    return proc.returncode
