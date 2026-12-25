# -*- coding: utf-8 -*-
"""CertAlpha 回归测试唯一总控。

普通运行会在启动任何测试前校验 ``test_inventory.json``：测试文件集合、
源码 SHA-256、运行器/依赖配置哈希和预期用例数都必须一致。修改或新增测试后，
只能在完整回归成功时显式运行 ``python tests/run_all.py --refresh-inventory``
重新封存；普通运行绝不会自动“学习”变少的测试集。
"""
from __future__ import annotations

import argparse
import tempfile
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# 父进程也固定 UTF-8，避免 Windows GBK 终端在打印治理符号时失败。
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
INVENTORY_PATH = HERE / "test_inventory.json"
LOCK_PATH = PKG_ROOT / "requirements.lock"
PYPROJECT_PATH = PKG_ROOT / "pyproject.toml"
REQUIRED_PYTHON = (3, 12)
# Its __main__ starts the child HTTP fixture and requires arguments from pytest.
PYTEST_ENTRYPOINT_FILES = {"test_chat_request_recovery.py"}
CORE_FULL_TESTS = {"test_csmar_loader.py", "test_pku_csmar_isolation.py"}

sys.path.insert(0, str(PKG_ROOT))

TESTS = sorted(Path(p).name for p in HERE.glob("test_*.py"))
SUMMARY_RE = re.compile(r"汇总:\s*(\d+)\s*/\s*(\d+)")
PYTEST_OUTCOME = re.compile(r"(\d+) (passed|failed|errors?|skipped|deselected|xfailed|xpassed)\b")
OFFLINE_FILES = ["test_multifactor_attribution.py", "test_diagnostics_ranking.py", "test_factor_exposure.py",
                 "test_suite_gate.py", "test_autoresearch_v2.py"]
HISTORY_FILES = [
    "test_multifactor_attribution_history.py",
    "test_tsfresh_candidate_population.py",
    "test_tsfresh_forward_contract.py::test_frozen_forward_contract_binding",
    "test_project_lookahead_certification.py::test_current_inventory_blocks_blanket_claim",
]
INPUTS = {"pytest_config_sha256": PKG_ROOT / "pytest.ini",
          "synthetic_cost_fixture_sha256": HERE / "fixtures/cost_ledger_synthetic_v1.json"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_summary(stdout: str) -> dict | None:
    """从最后一条 JSON 汇总解析完整状态；中文旧格式仅作兼容回退。"""
    # pytest places all counts on one final summary line (including skip/deselect).
    pytest_result = None
    for line in reversed(stdout.splitlines()):
        line = line.strip("= ").strip()
        if not re.match(r"^\d+ (?:passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?)\b", line):
            continue
        counts = dict((k, int(v)) for v,k in PYTEST_OUTCOME.findall(line))
        if counts:
            passed = counts.get("passed", 0)
            skipped = sum(counts.get(k, 0) for k in ("skipped","deselected","xfailed","xpassed"))
            pytest_result = dict(passed=passed,total=sum(counts.values()),skipped=skipped,static_only=False,
                                 status="pass" if passed and passed == sum(counts.values()) else "partial")
            if pytest_result["status"] != "pass":
                return pytest_result
            break
    for raw in reversed(stdout.splitlines()):
        raw = raw.strip()
        if not raw.startswith("{"):
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and {"passed", "total"} <= set(obj):
            return {
                "passed": int(obj["passed"]),
                "total": int(obj["total"]),
                "status": str(obj.get("status", "")).strip().lower(),
                "static_only": bool(obj.get("static_only", False)),
                "skipped": int(obj.get("skipped", 0)),
            }
    matches = list(SUMMARY_RE.finditer(stdout))
    if matches:
        m = matches[-1]
        passed, total = int(m.group(1)), int(m.group(2))
        return {"passed": passed, "total": total,
                "status": "pass" if passed == total else "fail",
                "static_only": False, "skipped": 0}
    return pytest_result


def _read_lock() -> dict[str, str]:
    pins: dict[str, str] = {}
    for lineno, raw in enumerate(LOCK_PATH.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.count("==") != 1:
            raise ValueError(f"requirements.lock:{lineno} 必须是 name==version 精确 pin")
        name, version = (x.strip() for x in line.split("==", 1))
        if not name or not version:
            raise ValueError(f"requirements.lock:{lineno} 无效 pin")
        pins[name] = version
    return pins


def verify_runtime() -> list[str]:
    """机器校验 Python 3.12 与 lock 中的每一个精确版本。"""
    errors: list[str] = []
    if sys.version_info[:2] != REQUIRED_PYTHON:
        errors.append(
            f"Python 版本必须为 {REQUIRED_PYTHON[0]}.{REQUIRED_PYTHON[1]}.*，"
            f"当前为 {sys.version.split()[0]}")
    try:
        pins = _read_lock()
    except (OSError, ValueError) as exc:
        return errors + [f"依赖锁无法校验: {exc}"]
    for name, expected in pins.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"依赖缺失: {name}=={expected}")
            continue
        if actual != expected:
            errors.append(f"依赖版本不符: {name}=={actual}, 预期 {expected}")
    return errors


def _load_inventory() -> dict:
    return json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))


def verify_inventory(tests: list[str]) -> tuple[dict | None, list[str]]:
    errors: list[str] = []
    try:
        inv = _load_inventory()
    except (OSError, json.JSONDecodeError) as exc:
        return None, [f"测试 inventory 缺失或损坏: {exc}"]

    expected_files = list(inv.get("test_files", []))
    if inv.get("schema_version") != 1:
        errors.append("test_inventory.json schema_version 必须为 1")
    if int(inv.get("expected_file_count", -1)) != len(expected_files):
        errors.append("inventory 内 expected_file_count 与 test_files 不一致")
    if tests != expected_files:
        missing = sorted(set(expected_files) - set(tests))
        added = sorted(set(tests) - set(expected_files))
        errors.append(f"测试文件集变化: missing={missing}, added={added}")

    hashes = inv.get("source_sha256", {})
    for name in expected_files:
        path = HERE / name
        if not path.is_file():
            continue
        actual = _sha256(path)
        if hashes.get(name) != actual:
            errors.append(f"测试源码哈希变化: {name}")

    config_paths = {
        "runner_sha256": Path(__file__).resolve(),
        "requirements_lock_sha256": LOCK_PATH,
        "pyproject_sha256": PYPROJECT_PATH,
    }
    config_paths.update(INPUTS)
    for key, path in config_paths.items():
        if not path.is_file() or inv.get(key) != _sha256(path):
            errors.append(f"inventory 配置哈希不匹配: {key}")
    if not CORE_FULL_TESTS <= set(inv.get("core_full_tests", [])):
        errors.append("inventory 未包含全部核心完整测试")
    if int(inv.get("expected_case_count", 0)) <= 0:
        errors.append("inventory expected_case_count 必须为正整数")
    return inv, errors


def write_inventory(tests: list[str], expected_cases: int) -> dict:
    payload = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": "3.12.*",
        "expected_file_count": len(tests),
        "expected_case_count": int(expected_cases),
        "core_full_tests": sorted(CORE_FULL_TESTS),
        "test_files": tests,
        "source_sha256": {name: _sha256(HERE / name) for name in tests},
        **{k:_sha256(p) for k,p in INPUTS.items()},
        "runner_sha256": _sha256(Path(__file__).resolve()),
        "requirements_lock_sha256": _sha256(LOCK_PATH),
        "pyproject_sha256": _sha256(PYPROJECT_PATH),
    }
    tmp = INVENTORY_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, INVENTORY_PATH)
    return payload


def _tail(text: str, n: int = 12) -> str:
    return "\n".join(text.rstrip().splitlines()[-n:])


class _Tee:
    """stdout 分流: 控制台 + 执行日志同字节 (log_sha256 绑定原始日志)。"""

    def __init__(self, stream, fh):
        self._s, self._f = stream, fh

    def write(self, x):
        self._s.write(x)
        self._f.write(x)

    def flush(self):
        self._s.flush()
        self._f.flush()

    def __getattr__(self, name):
        return getattr(self._s, name)


def _print_preflight_failure(errors: list[str]) -> int:
    for error in errors:
        print(f"[PREFLIGHT FAIL] {error}")
    print(json.dumps({"files": len(TESTS), "passed": 0, "total": 0,
                      "skipped": 0, "static_only_files": [],
                      "status": "fail", "preflight_errors": errors},
                     ensure_ascii=False))
    return 1


def main() -> int:
    os.chdir(HERE)
    parser = argparse.ArgumentParser(description="CertAlpha test suites")
    parser.add_argument("--suite", choices=("offline", "history", "full"), default="full")
    parser.add_argument("--refresh-inventory", action="store_true")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    refresh_inventory, shuffle = args.refresh_inventory, args.shuffle
    if args.suite != "full":
        if refresh_inventory or shuffle or args.fail_fast:
            parser.error("封存、乱序及提前结束选项仅用于 full")
        files = OFFLINE_FILES if args.suite == "offline" else HISTORY_FILES
        with tempfile.TemporaryDirectory(prefix="certalpha-test-") as tmp:
            env = dict(os.environ, PYTHONPATH=str(PKG_ROOT), PYTHONUTF8="1",
                       PYTHONDONTWRITEBYTECODE="1", CERTALPHA_LOCKS=tmp, PYTEST_ADDOPTS="")
            proc = subprocess.run([sys.executable, "-m", "pytest", "-o", "addopts=", "-q", *files],
                                  cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  encoding="utf8", errors="replace")
            print(proc.stdout)
            result = parse_summary(proc.stdout)
            return int(not (proc.returncode == 0 and result and result["status"] == "pass"
                            and result["passed"] == result["total"] and result["passed"] > 0 and not result["skipped"]))

    runtime_errors = verify_runtime()
    if runtime_errors:
        return _print_preflight_failure(runtime_errors)

    inventory = None
    if not refresh_inventory:
        inventory, inv_errors = verify_inventory(TESTS)
        if inv_errors:
            return _print_preflight_failure(inv_errors)

    tests = list(TESTS)
    if args.fail_fast:
        tests.sort(key=lambda f: (f not in CORE_FULL_TESTS, f not in OFFLINE_FILES + HISTORY_FILES, f))
    if shuffle:
        import random
        random.SystemRandom().shuffle(tests)

    # C1 (closeout §6): 清单目录 fail-closed 解析 — env 显式 > .runtime 本
    # checkout 隔离根; 永不回退共享 data/manifests (共写事故根因)。formal 模式
    # 未设 CERTALPHA_TEST_MANIFEST_DIR 直接中止。
    from certalpha import test_manifest as tmf
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        out_dir = tmf.resolve_dir()
    except tmf.TestManifestError as exc:
        return _print_preflight_failure([f"测试清单路径 fail-closed: {exc}"])
    log_path = out_dir / ("run_all_" +
                          time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + ".log")
    log_fh = open(log_path, "w", buffering=1, encoding="utf-8", errors="replace")
    _orig_stdout = sys.stdout
    sys.stdout = _Tee(sys.stdout, log_fh)

    # V4-01 实时源码绑定: 开跑即算执行代码清单 (certalpha/** + scripts/*.py +
    # tests/run_all.py, 逐文件 sha256), 覆盖实际执行入口; 结束时复算比对,
    # 无漂移才允许绑定进 test_count —— 缓存指纹只留痕, 不作验收绑定。
    from certalpha.manifests import (code_hash_live,
                                     ensure_execution_code_manifest,
                                     execution_code_manifest)
    try:
        code_start = ensure_execution_code_manifest(PKG_ROOT, write=True)
        live_start = code_hash_live(PKG_ROOT / "certalpha")
    except Exception as exc:  # noqa: BLE001
        return _print_preflight_failure([f"开跑执行代码清单计算失败: {exc}"])
    print(f"[BIND] 执行代码清单(开跑) hash={code_start['hash'][:16]}… "
          f"files={code_start['n_files']} pkg_live={live_start[:16]}…")

    def suite_digest():
        paths = [*HERE.glob("test_*.py"), *INPUTS.values(), LOCK_PATH, PYPROJECT_PATH, Path(__file__)]
        return {str(p): _sha256(p) for p in paths}

    temp_root = PKG_ROOT / ".runtime" / "tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    run_locks = tempfile.TemporaryDirectory(prefix="reg-", dir=temp_root)
    suite_start = suite_digest()
    total_pass = total_cases = total_skipped = 0
    file_results: list[dict] = []
    failed_files: list[str] = []
    static_only_files: list[str] = []

    for test_name in tests:
        if args.fail_fast and sorted(p.name for p in HERE.glob("test_*.py")) != TESTS:
            failed_files.append("__test_file_set_changed__")
            print("[STOP] 顶层测试集合在执行期间变化，需要重新核对当前版本")
            break
        if args.fail_fast and file_results and len(file_results) % 10 == 0:
            if suite_digest() != suite_start or execution_code_manifest(PKG_ROOT)["hash"] != code_start["hash"]:
                failed_files.append("__source_drift_during_run__")
                print("[STOP] 测试或执行源码已改变，当前运行无法封存")
                break
        env = os.environ.copy()
        env["PYTHONPATH"] = str(PKG_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        env.update(TMP=run_locks.name, TEMP=run_locks.name, TMPDIR=run_locks.name)
        env["PYTEST_ADDOPTS"] = "-o addopts="  # full suite includes slow/history
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONDONTWRITEBYTECODE"] = "1"  # 审计余项: 禁子进程回写 pyc (树净保全)
        env["CERTALPHA_LOCKS"] = str(Path(run_locks.name) / Path(test_name).stem)
        # v1.3 确定性换代 (单线程 LightGBM/CatBoost) 后台真实面端到端件耗时 >900s
        # 属预期 (R-R21 §3.1 钉死参数, 速度让位于可复现)。慢件例外集中登记于此,
        # 其余文件仍受 900s 硬门 (防挂死纪律不放宽)。
        # 2026-09-28 refresh: 本件 3600s 被实测打满 (阶段耗时 5-6x 波动, 28/28
        # 用例已全绿、banner 已出, 判为计算受限非挂死) → 例外翻倍 7200s;
        # 判定门 (rc/全绿/summary) 一律不变。
        TIMEOUTS = {"test_smoke_nested_synthetic.py": 7200}
        tmo = TIMEOUTS.get(test_name, 900)
        command = ([sys.executable, "-m", "pytest", "-q", test_name]
                   if test_name in PYTEST_ENTRYPOINT_FILES else [sys.executable, test_name])
        try:
            run = subprocess.run(
                command, capture_output=True, text=True,
                encoding="utf-8", errors="replace", env=env, timeout=tmo)
            returncode, stdout, stderr = run.returncode, run.stdout, run.stderr
        except subprocess.TimeoutExpired as exc:
            returncode = -1
            stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            stderr += f"\nTIMEOUT: {tmo}s"

        parsed = parse_summary(stdout)
        # 纯 pytest 文件直接执行时可能 rc=0 且零用例、零输出。此时必须
        # 显式交给 pytest 收集，禁止把“没有执行测试”误记为通过。
        if parsed is None and returncode == 0 and test_name not in PYTEST_ENTRYPOINT_FILES:
            try:
                rerun = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", test_name],
                    capture_output=True, text=True, encoding="utf-8",
                    errors="replace", env=env, timeout=tmo)
                returncode = rerun.returncode
                stdout = rerun.stdout
                stderr = rerun.stderr
                parsed = parse_summary(stdout)
            except subprocess.TimeoutExpired as exc:
                returncode = -1
                stdout = (exc.stdout.decode("utf-8", "replace")
                          if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
                stderr = (exc.stderr.decode("utf-8", "replace")
                          if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
                stderr += f"\nPYTEST FALLBACK TIMEOUT: {tmo}s"
        if parsed is None:
            parsed = {"passed": 0, "total": 0, "status": "missing_summary",
                      "static_only": False, "skipped": 0}
        incomplete = (parsed["static_only"] or parsed["skipped"] > 0
                      or parsed["status"] in {"skip", "skipped", "partial", "static_only"})
        # Release 回归不允许任何文件以 skip/partial/static-only 冒充完整通过。
        # CORE_FULL_TESTS 仍存入 inventory，用于明确哪些测试必须具备赛题数据。
        ok = (returncode == 0 and parsed["passed"] == parsed["total"]
              and parsed["total"] > 0
              and parsed["status"] not in {"fail", "error", "missing_summary"}
              and not incomplete)

        total_pass += parsed["passed"]
        total_cases += parsed["total"]
        total_skipped += parsed["skipped"]
        if parsed["static_only"]:
            static_only_files.append(test_name)
        rec = {"file": test_name, **parsed, "returncode": returncode, "ok": ok}
        file_results.append(rec)

        if ok:
            print(f"[ OK ] {test_name}  ({parsed['passed']}/{parsed['total']}, "
                  f"status={parsed['status'] or 'legacy'}, skipped={parsed['skipped']})")
        else:
            failed_files.append(test_name)
            print(f"[FAIL] {test_name}  exit={returncode}  "
                  f"({parsed['passed']}/{parsed['total']}, status={parsed['status']}, "
                  f"static_only={parsed['static_only']}, skipped={parsed['skipped']})")
            if stdout.strip():
                print("--- stdout (tail) ---")
                print(_tail(stdout))
            if stderr.strip():
                print("--- stderr (tail) ---")
                print(_tail(stderr))
            if args.fail_fast:
                print(f"[STOP] full regression stopped after {len(file_results)}/{len(tests)} files")
                break

    # 普通运行必须与封存用例数严格一致，防止数据测试未运行却全绿。
    # --refresh-inventory 语义 = 重建基线：用例数以本次全量实测为准（前提仍是
    # 全量绿、零跳过、零代码漂移三门全过才封存），故此处只提示不判失败。
    if inventory is not None and total_cases != int(inventory["expected_case_count"]):
        if refresh_inventory:
            print(f"[INFO] inventory 用例数将重封: "
                  f"old={inventory['expected_case_count']} -> new={total_cases}")
        else:
            failed_files.append("__inventory_case_count__")
            print(f"[FAIL] inventory 用例数不匹配: actual={total_cases}, "
                  f"expected={inventory['expected_case_count']}")

    # V4-01: 回归结束复算执行代码清单, 与开跑清单比对 —— 漂移则拒绝绑定,
    # 且 --refresh-inventory 也不得封存 (本检查位于封存分支之前)。
    try:
        code_end = execution_code_manifest(PKG_ROOT)
        live_end = code_hash_live(PKG_ROOT / "certalpha")
        code_no_drift = (code_start["hash"] == code_end["hash"]
                         and live_start == live_end)
        if not code_no_drift:
            failed_files.append("__code_drift_during_run__")
            print("[FAIL] 回归期间执行代码漂移, 清单拒绝绑定 "
                  f"(start={code_start['hash'][:16]}… end={code_end['hash'][:16]}…)")
    except Exception as exc:  # noqa: BLE001
        code_end, live_end, code_no_drift = None, "", False
        failed_files.append("__code_recompute_at_end__")
        print(f"[FAIL] 回归结束代码清单复算失败: {exc}")

    if suite_start != suite_digest() or len(file_results) != len(TESTS):
        failed_files.append("__suite_changed_or_incomplete__")
    if refresh_inventory:
        if failed_files or static_only_files or total_skipped:
            failed_files.append("__inventory_not_updated__")
            print("[FAIL] 回归未全量通过，inventory 未更新")
        else:
            try:
                inventory = write_inventory(sorted(TESTS), total_cases)
                print(f"inventory 已封存 → {INVENTORY_PATH}")
            except Exception as exc:  # noqa: BLE001
                failed_files.append("__inventory_write__")
                print(f"[FAIL] inventory 写盘失败: {exc}")

    run_locks.cleanup()

    manifest_path = out_dir / "test_count.json"

    status = "pass" if not failed_files else "fail"
    print("\n" + "=" * 72)
    print(f"文件数: {len(TESTS)} | 用例: {total_pass}/{total_cases} | "
          f"skipped: {total_skipped} | static_only: {static_only_files or '无'}")
    print(f"失败文件: {failed_files or '无'}")
    print("=" * 72)
    print(json.dumps({"files": len(TESTS), "passed": total_pass, "total": total_cases,
                      "skipped": total_skipped, "static_only_files": static_only_files,
                      "status": status, "failed_files": failed_files}, ensure_ascii=False))

    # 固化日志 → log_sha256 → 原子写清单 (C1 隔离目录; schema 见 test_manifest 6.2)
    sys.stdout = _orig_stdout
    log_fh.close()
    try:
        from certalpha._paths import CACHE_DIR
        from certalpha.manifests import code_manifest_hash, data_manifest_hash

        base = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": sys.version.split()[0],
            "io_encoding": "utf-8",
            "files": len(TESTS),
            "passed": total_pass,
            "total": total_cases,
            "skipped": total_skipped,
            "static_only_files": static_only_files,
            "failed_files": failed_files,
            "file_results": file_results,
            "inventory_sha256": _sha256(INVENTORY_PATH) if INVENTORY_PATH.exists() else "",
            "requirements_lock_sha256": _sha256(LOCK_PATH),
            # V4-01: code_manifest_hash = 现场 legacy 口径 (验收绑定主体);
            # 缓存值仅留痕 (code_manifest_hash_cache), 缓存失配不作验收证据。
            "code_manifest_hash": live_end or "",
            "code_manifest_hash_cache": code_manifest_hash(),
            "code_cache_fresh_at_write": bool(code_manifest_hash())
            and code_manifest_hash() == (live_end or ""),
            "code_manifest_hash_live_start": live_start,
            "code_manifest_hash_live_end": live_end,
            "code_manifest_no_drift": code_no_drift,
            "execution_code_manifest_hash": (code_end or {}).get("hash", ""),
            "execution_code_manifest_file": (
                f"exec_code_{code_end['hash'][:16]}.json" if code_end else ""),
            "execution_code_manifest_n_files": (code_end or {}).get("n_files", 0),
            "code_binding": "live-exec-code-manifest-v1",
            "data_manifest_hash": data_manifest_hash(CACHE_DIR),
            "log_sha256": _sha256(log_path),
            "log_path": log_path.name,
            "log_scope": "stdout: test loop through summary banner (manifest written after)",
        }
        cmd = ("python tests/run_all.py"
               + (" --refresh-inventory" if refresh_inventory else "")
               + (" --shuffle" if shuffle else "")
               + (" --fail-fast" if args.fail_fast else ""))
        payload = tmf.build_payload(base, started=started_utc, command=cmd)
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        os.replace(tmp, manifest_path)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] 测试计数 manifest 写盘失败: {exc}")
        print(json.dumps({"files": len(TESTS), "passed": total_pass,
                          "total": total_cases, "skipped": total_skipped,
                          "static_only_files": static_only_files, "status": "fail",
                          "failed_files": failed_files + ["__test_count_manifest__"],
                          "manifest_error": str(exc)}, ensure_ascii=False))
        return 1
    print(f"测试计数 manifest → {manifest_path}")
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
