"""阶段2 工程可靠性回归(方案 §6): 并发闸/任务取消/超时/进程树清理/
活动任务持久化/重启核对/台账并发写入。"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha import _paths  # noqa: E402
from certalpha import task_control as tc  # noqa: E402
from scripts import workspace_server as ws  # noqa: E402


def _isolate(td, monkeypatch):
    """隔离 WORKDIR/HISTORY/RUNS, 每测试互不污染生产台账。"""
    root = Path(td)
    monkeypatch.setattr(ws, "PKG_ROOT", root)  # also isolate the exploration registry
    monkeypatch.setattr(ws, "WORKDIR", root)
    monkeypatch.setattr(ws, "HISTORY_FILE", root / "history.jsonl")
    monkeypatch.setattr(_paths, "RUNS_DIR", root / "runs")
    (root / "runs").mkdir(parents=True, exist_ok=True)
    return root


def _hist(root):
    p = root / "history.jsonl"
    if not p.exists():
        return []
    return [json.loads(x) for x in
            p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _quiet(monkeypatch):
    """掐掉收尾链真实副作用(学习沉淀/知识卡/KB索引/故障库)。"""
    monkeypatch.setattr(ws, "_log_learning", lambda *a, **k: None)
    monkeypatch.setattr(ws, "_save_knowledge_card", lambda *a, **k: None)
    import certalpha.kb_indexer as kb
    monkeypatch.setattr(kb, "update_and_render", lambda *a, **k: None)
    import certalpha.incident as inc
    monkeypatch.setattr(inc, "log_incident", lambda *a, **k: None)


def _rec(rid):
    return {"runId": rid, "kind": "prescreen", "status": "running",
            "startedAt": ws._now(), "finishedAt": None,
            "stdout": "", "stderr": "", "exitCode": None,
            "executionMode": "测试", "demo": True, "result": None,
            "factor": {"id": "f", "name": "T", "family": "reversal",
                       "expression": "rank(close)", "hypothesis": "h",
                       "mechanism": "m"},
            "dateRange": {}}


def test_max_concurrent_default_and_clamp(monkeypatch):
    monkeypatch.delenv("CERTALPHA_MAX_CONCURRENT_RUNS", raising=False)
    assert tc.max_concurrent() == 2          # 方案: 先小并发
    monkeypatch.setenv("CERTALPHA_MAX_CONCURRENT_RUNS", "99")
    assert tc.max_concurrent() == 16         # 封顶
    monkeypatch.setenv("CERTALPHA_MAX_CONCURRENT_RUNS", "0")
    assert tc.max_concurrent() == 1          # 至少 1
    monkeypatch.setenv("CERTALPHA_MAX_CONCURRENT_RUNS", "abc")
    assert tc.max_concurrent() == 2          # 脏值回默认


def test_atomic_write_and_active_roundtrip(tmp_path):
    p = tmp_path / "active.json"
    tc.save_active(p, {"r1": {"status": "queued"}})
    tc.active_update(p, "r1", patch={"status": "running"})
    tc.active_update(p, "r2", patch={"status": "queued"})
    data = tc.load_active(p)
    assert data["r1"]["status"] == "running" and "r2" in data
    tc.active_update(p, "r1", remove=True)
    assert "r1" not in tc.load_active(p) and "r2" in tc.load_active(p)
    # 半截文件防御: 备份并空表起步, 不抛异常
    p.write_text("{broken", encoding="utf-8")
    assert tc.load_active(p) == {}


def test_active_update_concurrent_threads_no_lost_keys(tmp_path):
    p = tmp_path / "a.json"

    def w(i):
        tc.active_update(p, f"r{i}", patch={"status": "queued"})

    ths = [threading.Thread(target=w, args=(i,)) for i in range(10)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    assert len(tc.load_active(p)) == 10  # 读-改-写整段持锁, 无丢写


def test_kill_tree_expect_guard():
    cmd = [sys.executable, "-c", "import time; time.sleep(60)"]
    p = subprocess.Popen(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0))
    try:
        # cmdline 不含 _ws_run_factor → 拒绝动手(防 pid 复用误杀)
        assert tc.kill_tree(p.pid, expect="_ws_run_factor") is False
        assert p.poll() is None
        assert tc.kill_tree(p.pid) is True
        p.wait(timeout=10)
        assert p.poll() is not None
    finally:
        if p.poll() is None:
            tc.kill_tree(p.pid)


def test_queued_cancel_no_child_lands_history(monkeypatch, tmp_path):
    root = _isolate(tmp_path, monkeypatch)
    _quiet(monkeypatch)
    runner = ws.ResearchRunner()
    assert runner.sem.acquire(blocking=False)
    assert runner.sem.acquire(blocking=False)  # 占满并发闸 → 排队
    try:
        rec = runner.start("prescreen", {"expression": "rank(delay(close,20)/close)",
                                         "name": "T", "family": "reversal",
                                         "hypothesis": "h", "mechanism": "m"})
        assert rec["status"] == "queued"
        assert rec["runId"] in tc.load_active(runner.active_path)
        res = runner.cancel_run(rec["runId"])
        assert res and res["ok"] and res["state"] == "cancelling_queued"
        for _ in range(80):
            if rec["status"] == "cancelled":
                break
            time.sleep(0.1)
        assert rec["status"] == "cancelled"
        assert rec["execution_state"] == "cancelled"
        assert [e["to"] for e in rec["state_history"]] == ["queued", "cancelled"]
        rows = []
        for _ in range(150):  # 状态先落、追账异步: 等行进账再断言
            rows = _hist(root)
            if rows and rows[-1]["runId"] == rec["runId"]:
                break
            time.sleep(0.1)
        assert rows and rows[-1]["runId"] == rec["runId"]
        assert rows[-1]["status"] == "cancelled"
        assert rows[-1]["research_verdict"] == "not_evaluated"
        # 验收⑤关联: 取消后活动表清空, 无子进程残留登记
        assert rec["runId"] not in tc.load_active(runner.active_path)
    finally:
        runner.sem.release()
        runner.sem.release()


def test_registration_equal_clock_tick_waits_for_actual_later_time(monkeypatch):
    from certalpha import dual_track as dt
    registered = "2026-10-26T18:52:58.447717"
    later = "2026-10-26T18:52:58.448717"
    ticks = iter([registered, registered, later])
    monkeypatch.setattr(dt, "_now", lambda: next(ticks))
    assert ws._after_registration(registered) == later


def test_registration_stalled_clock_does_not_forge_entry_timestamp(monkeypatch):
    from certalpha import dual_track as dt
    registered = "2026-10-26T18:52:58.447717"
    monkeypatch.setattr(dt, "_now", lambda: registered)
    with pytest.raises(dt.GateBlocked, match="clock_not_advancing"):
        ws._after_registration(registered, timeout_s=0)


def test_running_cancel_kills_child_tree(monkeypatch, tmp_path):
    root = _isolate(tmp_path, monkeypatch)
    _quiet(monkeypatch)
    runner = ws.ResearchRunner()
    rid = "ws_cancel_t1"
    rec = _rec(rid)
    runner.runs[rid] = rec
    runner.cancel_events[rid] = threading.Event()
    run_dir = root / rid
    cmd = [sys.executable, "-c", "import time; time.sleep(120)"]
    th = threading.Thread(target=runner._run, args=(rec, cmd, run_dir),
                          daemon=True)
    th.start()
    for _ in range(80):
        if rid in runner.child_pids:
            break
        time.sleep(0.1)
    assert rid in runner.child_pids, "子进程未登记, 无法取消"
    cpid = runner.child_pids[rid]
    res = runner.cancel_run(rid)
    assert res and res["ok"]
    th.join(timeout=30)
    assert not th.is_alive()
    assert rec["status"] == "cancelled"
    assert rec["execution_state"] == "cancelled"
    assert "子进程树已清理" in rec["stderr"]
    assert (run_dir / "child_stdout.log").exists()  # 日志走文件
    try:
        import psutil
        for _ in range(50):
            if not psutil.pid_exists(cpid):
                break
            time.sleep(0.1)
        assert not psutil.pid_exists(cpid), "取消后子进程残留"
    except ImportError:
        pass  # 无 psutil 时以状态断言为准
    rows = _hist(root)
    assert rows and rows[-1]["status"] == "cancelled"


def test_timeout_marks_failed_and_kills(monkeypatch, tmp_path):
    root = _isolate(tmp_path, monkeypatch)
    _quiet(monkeypatch)
    monkeypatch.setattr(ws, "_RUN_TIMEOUT_S", 2)  # 可配置超时(测试缩时)
    runner = ws.ResearchRunner()
    rid = "ws_to_t1"
    rec = _rec(rid)
    runner.runs[rid] = rec
    runner.cancel_events[rid] = threading.Event()
    t0 = time.time()
    runner._run(rec, [sys.executable, "-c", "import time; time.sleep(60)"],
                root / rid)
    elapsed = time.time() - t0
    assert elapsed < 30, f"超时清理未生效, 耗时 {elapsed:.1f}s"
    assert rec["status"] == "failed" and rec.get("timed_out") is True
    assert rec["execution_state"] == "timed_out"
    assert rec["error_class"] == "WORKER_TIMEOUT"
    assert "运行超时" in rec["stderr"]
    rows = _hist(root)
    assert rows and rows[-1]["status"] == "failed"
    assert rows[-1]["research_verdict"] == "not_evaluated"


def test_restart_recovery_marks_interrupted(monkeypatch, tmp_path):
    root = _isolate(tmp_path, monkeypatch)
    _quiet(monkeypatch)
    active = root / "active_tasks.json"
    tc.save_active(active, {
        "ws_old_1": {"kind": "prescreen", "status": "running",
                     "child_pid": 999999991,  # 不存在的 pid: kill 安全空操作
                     "rec": {"runId": "ws_old_1", "kind": "prescreen",
                             "status": "running",
                             "startedAt": "2026-10-15 09:00:00",
                             "executionMode": "既有 Python 脚本",
                             "factor": {"expression": "rank(close)"}}}})
    ws.ResearchRunner()  # __init__ 触发重启核对
    rows = _hist(root)
    assert rows and rows[-1]["runId"] == "ws_old_1"
    assert rows[-1]["status"] == "interrupted"
    assert rows[-1]["execution_state"] == "interrupted"
    assert rows[-1]["state_history"][-1]["event"] == "service_restarted"
    assert "未恢复执行权" in rows[-1].get("stderr_tail", "")
    assert rows[-1]["research_verdict"] == "not_evaluated"
    assert tc.load_active(active) == {}  # 活动表清空, 不留幽灵任务


def test_live_owner_and_finished_history_survive_another_runner(tmp_path, monkeypatch):
    root = _isolate(tmp_path, monkeypatch)
    runner = ws.ResearchRunner()
    item = _rec("live_job")
    runner._active_put(item)
    calls = []
    monkeypatch.setattr(tc, "kill_tree", lambda *a, **k: calls.append(a))
    runner._active_update("live_job", {"child_pid": 456})
    done = dict(_rec("done_job"), status="failed", finishedAt=ws._now())
    runner._append_history(done)
    runner._active_update("done_job", {"kind":"prescreen", "child_pid":123})
    ws.ResearchRunner()
    assert not calls and list(tc.load_active(runner.active_path)) == ["live_job"]
    assert [r["status"] for r in _hist(root)] == ["failed"]


def test_empty_logs_and_snapshot_recovery(tmp_path, monkeypatch):
    root = _isolate(tmp_path, monkeypatch)
    _quiet(monkeypatch)
    runner = ws.ResearchRunner()
    rid = "silent_exit"
    folder = root / rid
    folder.mkdir()
    (folder/"live.json").write_text(json.dumps({"stage":"计算收益"}))
    rec = dict(_rec(rid), hyp_id="h", exploration_trial={
        "kind":"exploration_trial", "hyp_id":"h", "run_id":rid, "seq":7})
    runner._active_put(rec)
    # Crash window after snapshot publication but before the history commit.
    monkeypatch.setattr(runner, "_append_history", lambda r: None)
    runner._run(rec, [sys.executable, "-c", "import os; os._exit(1)"], folder)
    runner._active_update(rid, {"pid_host":None})
    before = (folder/"report_snapshot.json").read_bytes()
    assert "错误日志均为空" in json.loads(before)["reason"]
    ws.ResearchRunner()
    ws.ResearchRunner()
    row, = _hist(root)
    assert row["status"] == "failed" and row["exitCode"] == 1
    assert row["failure_trace"]["stage"] == "计算收益"
    assert row["failure_trace"]["reservation_seq"] == 7
    assert row["failure_trace"]["budget"] == "reserved"
    assert row["failure_trace"]["evaluated"] is False and row["trial_id"] is None
    assert (folder/"report_snapshot.json").read_bytes() == before
    assert tc.load_active(runner.active_path) == {}


def test_concurrent_history_same_run_once(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    root = _isolate(tmp_path, monkeypatch)
    runner = ws.ResearchRunner()
    rec = dict(_rec("repeat"), status="failed", finishedAt=ws._now())
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(runner._append_history, [rec] * 8))
    assert len(_hist(root)) == 1


def test_recovery_keeps_unverified_snapshot(tmp_path, monkeypatch):
    root = _isolate(tmp_path, monkeypatch)
    folder = root/"broken"
    folder.mkdir()
    (folder/"report_snapshot.json").write_bytes(b"{")
    tc.save_active(root/"active_tasks.json", {"broken":{"kind":"prescreen"}})
    ws.ResearchRunner()
    assert not _hist(root)
    assert tc.load_active(root/"active_tasks.json")["broken"]["recovery_error"] == "JSONDecodeError"
    assert (folder/"report_snapshot.json").read_bytes() == b"{"


def test_history_concurrent_appends_intact(monkeypatch, tmp_path):
    root = _isolate(tmp_path, monkeypatch)
    runner = ws.ResearchRunner()

    def w(i):
        rec = _rec(f"cc{i}")
        rec["status"] = "rejected"
        rec["result"] = {"reason": f"r{i}"}
        rec["finishedAt"] = ws._now()
        runner._append_history(rec)

    ths = [threading.Thread(target=w, args=(i,)) for i in range(20)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    rows = _hist(root)
    assert len(rows) == 20                     # 无交错/丢行
    assert all(r.get("research_verdict") for r in rows)  # 判定全行在场


def _fake_handler(path, body=None):
    """构造免 socket 的 Handler 实例: 捕获 _json 输出。"""
    import io
    h = ws.Handler.__new__(ws.Handler)
    h.path = path
    hdrs = {"Origin": "http://127.0.0.1:8600", "Host": "127.0.0.1:8600"}
    raw = b"" if body is None else json.dumps(body).encode("utf-8")
    if body is not None:
        hdrs["Content-Length"] = str(len(raw))
    h.rfile = io.BytesIO(raw)
    h.wfile = io.BytesIO()
    h.headers = hdrs
    cap = {}
    h._json = lambda obj, code=200: cap.update(obj=obj, code=code)
    return h, cap


def test_endpoint_tasks_active_shows_disk_and_memory(monkeypatch, tmp_path):
    """§6.2 验收⑤前置: 刷新恢复看的服务端权威活动表(磁盘+内存并集)。"""
    root = _isolate(tmp_path, monkeypatch)
    runner = ws.ResearchRunner()
    tc.save_active(runner.active_path,
                   {"rX": {"kind": "prescreen", "status": "running"}})
    runner.runs["rY"] = {"kind": "confirm", "status": "running",
                         "startedAt": "2026-10-15 11:00:00"}
    h, cap = _fake_handler("/api/workspace/tasks/active")
    h.runner = runner
    h.do_GET()
    assert cap.get("code") == 200
    obj = cap.get("obj") or {}
    assert "rX" in (obj.get("active") or {})
    assert "rY" in (obj.get("inMemory") or {})


def test_endpoint_cancel_unknown_404(monkeypatch, tmp_path):
    _isolate(tmp_path, monkeypatch)
    runner = ws.ResearchRunner()
    h, cap = _fake_handler("/api/workspace/runs/cancel",
                           body={"runId": "ghost-rid"})
    h.runner = runner
    h.do_POST()
    assert cap.get("code") == 404
    assert "error" in (cap.get("obj") or {})


def test_endpoint_cancel_queued_success(monkeypatch, tmp_path):
    root = _isolate(tmp_path, monkeypatch)
    _quiet(monkeypatch)
    runner = ws.ResearchRunner()
    assert runner.sem.acquire(blocking=False)
    assert runner.sem.acquire(blocking=False)
    try:
        rec = runner.start("prescreen", {"expression": "rank(delay(close,20)/close)",
                                         "name": "T", "family": "reversal",
                                         "hypothesis": "h", "mechanism": "m"})
        h, cap = _fake_handler("/api/workspace/runs/cancel",
                               body={"runId": rec["runId"]})
        h.runner = runner
        h.do_POST()
        assert cap.get("code") == 200 and cap["obj"].get("ok") is True
        for _ in range(150):
            rows = _hist(root)
            if rows and rows[-1]["runId"] == rec["runId"]:
                break
            time.sleep(0.1)
        rows = _hist(root)
        assert rows and rows[-1]["status"] == "cancelled"
    finally:
        runner.sem.release()
        runner.sem.release()


def test_pending_append_dedupe_and_lock(tmp_path):
    """§6.5: 队列追加去重 + 文件锁互斥(同进程线程层可测的那半)。"""
    import importlib
    m = importlib.import_module("scripts._ws_run_factor")
    # _pending_file = workdir.parent(生产 workdir=WORKDIR/<rid> → 队列落 WORKDIR)
    w = str(tmp_path / "run1")
    m._append_pending(w, {"ast_hash": "h1", "runId": "a"})
    m._append_pending(w, {"ast_hash": "h1", "runId": "b"})   # 去重
    m._append_pending(w, {"ast_hash": "h2", "runId": "c"})
    p = tmp_path / "pending_confirm.jsonl"
    lines = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()
             if l.strip()]
    assert [l["ast_hash"] for l in lines] == ["h1", "h2"]
    got = []

    def contender():
        with tc.file_lock(p, timeout=0.3) as g:
            got.append(g)

    with tc.file_lock(p, timeout=2.0):
        t = threading.Thread(target=contender)
        t.start()
        t.join()
    assert got == [False]                     # 持锁期间竞争者拿不到


def test_cancel_finished_or_unknown_returns_none():
    runner = ws.ResearchRunner.__new__(ws.ResearchRunner)
    runner.runs = {"done": {"runId": "done", "status": "success"}}
    runner.lock = threading.Lock()
    runner.cancel_events = {}
    runner.child_pids = {}
    runner.tids = {}
    assert runner.cancel_run("done") is None    # 已结束
    assert runner.cancel_run("nope") is None    # 不存在


if __name__ == "__main__":
    # run_all 直跑入口: pytest 执行 + 末行 JSON 汇总 {passed,total,status}
    import json as _json
    import sys as _sys

    import pytest as _pytest

    class _Counter:
        def __init__(self):
            self.total = 0
            self.passed = 0

        def pytest_collection_finish(self, session):
            self.total = len(session.items)

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed:
                self.passed += 1

    _c = _Counter()
    _rc = _pytest.main(
        [__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
        plugins=[_c],
    )
    _ok = int(_rc) == 0 and _c.total > 0 and _c.passed == _c.total
    print(_json.dumps({"passed": _c.passed, "total": _c.total,
                       "status": "pass" if _ok else "fail"}))
    _sys.exit(0 if _ok else 1)

