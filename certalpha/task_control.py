"""§6 工程可靠性(可信审计闭环升级 2026-10-15): 并发闸 / 任务取消 / 超时 /
进程树清理 / 活动任务持久化 / 重启核对 / 台账锁与原子写入。

设计边界:
- 并发上限可配置(CERTALPHA_MAX_CONCURRENT_RUNS, 默认 2 小并发起步, 按实测峰值调);
- 活动任务表 active_tasks.json 运行前持久化, 原子写(os.replace)+文件锁(msvcrt/fcntl);
- 重启核对只把遗留任务落账 interrupted 并清理确认属于本系统的子进程,
  **不恢复任何执行权**(方案 §6.4: 不得恢复旧确认授权/未完成动作执行权);
- 子进程日志写文件不走管道, 从根上消灭句柄继承导致的 communicate 挂死。
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

IS_WIN = os.name == "nt"

# 进程内互斥: Windows 字节锁(msvcrt)同进程二次加锁会成功 —— 文件锁只护
# 跨进程, 同进程多线程(多个运行线程并发落账)须另加 threading 层。
_TLOCK_GUARD = threading.Lock()
_TLOCKS: dict[str, threading.Lock] = {}


def _tlock(key: str) -> threading.Lock:
    with _TLOCK_GUARD:
        lk = _TLOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _TLOCKS[key] = lk
        return lk


def max_concurrent(default: int = 2) -> int:
    """§6.1 可配置并发上限: 先采用小并发(默认2), 上限以实测单任务峰值决定。"""
    raw = os.environ.get("CERTALPHA_MAX_CONCURRENT_RUNS", "") or ""
    try:
        v = int(raw)
    except ValueError:
        return default
    return max(1, min(v, 16))


@contextmanager
def file_lock(target: "str | Path", timeout: float = 10.0):
    """跨进程台账锁: 锁 <target>.lock 的首字节, 非阻塞重试直到超时。

    超时不阻塞写入(单行 JSON 追加近似原子), 只放弃互斥 —— 宁可晚一拍,
    不允许死锁整条落账链。
    """
    lock_path = Path(str(target) + ".lock")
    tlk = _tlock(str(lock_path))
    got_t = tlk.acquire(timeout=timeout)  # 进程内线程层(先到先得)
    if not got_t:
        yield False
        return
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        f = open(lock_path, "a+b")
    except OSError:
        tlk.release()
        yield False
        return
    deadline = time.time() + timeout
    got = False
    try:
        if IS_WIN:
            import msvcrt

            while True:
                try:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    got = True
                    break
                except OSError:
                    if time.time() >= deadline:
                        break
                    time.sleep(0.05)
        else:
            import fcntl

            while True:
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    got = True
                    break
                except OSError:
                    if time.time() >= deadline:
                        break
                    time.sleep(0.05)
        yield got
    finally:
        try:
            if got:
                if IS_WIN:
                    import msvcrt

                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            f.close()
        except OSError:
            pass
        tlk.release()


def atomic_write_text(path: "str | Path", text: str, encoding: str = "utf-8"):
    """§6.1 原子写入: 同目录临时文件 + os.replace, 崩溃不产生半截文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, path)


def load_active(path: "str | Path") -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        # 半截文件(理论上已被原子写消灭, 防御): 备份后空表起步
        try:
            os.replace(path, path.with_name(path.name + ".corrupt"))
        except OSError:
            pass
        return {}


def save_active(path: "str | Path", data: dict) -> None:
    with file_lock(path):
        atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=1))


def active_update(path: "str | Path", run_id: str,
                  patch: dict | None = None, remove: bool = False) -> dict:
    """活动任务表 读-改-写(整段持锁, 防并发丢写)。"""
    with file_lock(path) as locked:
        if not locked:
            raise TimeoutError("活动任务锁不可用")
        data = load_active(path)
        if remove:
            data.pop(run_id, None)
        else:
            cur = data.get(run_id) or {}
            cur.update(patch or {})
            data[run_id] = cur
        atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=1))
        return data


def _cmdline_matches(pid: int, expect: str) -> bool:
    """目标命令行是否含归属标记。psutil 优先; 缺失时 Windows 走 CIM
    (powershell); 任何取不到命令行的情况一律 False —— fail-closed,
    拿不准归属就不动手(宁可留孤儿后落 interrupted, 不误杀无关进程)。"""
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        try:
            cl = " ".join(psutil.Process(pid).cmdline())
        except Exception:
            return False
        return expect in cl
    if not IS_WIN:
        return False
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command",
             "(Get-CimInstance Win32_Process -Filter "
             f"'ProcessId={pid}').CommandLine"],
            capture_output=True, timeout=20)
        cl = (out.stdout or b"").decode("utf-8", "replace")
        return expect in cl
    except Exception:
        return False


def kill_tree(pid: int, expect: str | None = None) -> bool:
    """§6.1 子进程及其子进程清理。

    expect: cmdline 必须包含该子串才动手(防 pid 复用误杀)。归属核验在
    动手前统一执行(psutil 或 powershell CIM 兜底, venv 无 psutil 时也能
    校验), 取不到命令行一律不杀; 不带 expect 的调用点只用于本地刚启动
    的子进程。
    """
    if pid <= 0:
        return False
    if expect and not _cmdline_matches(int(pid), expect):
        return False
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        try:
            p = psutil.Process(int(pid))
            victims = p.children(recursive=True) + [p]
            for v in victims:
                try:
                    v.terminate()
                except (psutil.Error, OSError):
                    pass
            gone, alive = psutil.wait_procs(victims, timeout=4)
            for v in alive:
                try:
                    v.kill()
                except (psutil.Error, OSError):
                    pass
            return True
        except Exception:  # noqa: BLE001 — 进程已不存在等
            return False
    if IS_WIN:
        try:
            result = subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"],
                                    capture_output=True, timeout=15)
            return result.returncode == 0
        except Exception:  # noqa: BLE001
            return False
    try:
        import signal

        os.kill(int(pid), signal.SIGTERM)
        return True
    except Exception:  # noqa: BLE001
        return False


def slim_rec_for_active(rec: dict) -> dict:
    """活动表内嵌 rec 的瘦身副本: 日志截断, 只留恢复/核对需要的字段。"""
    keep = ("runId", "kind", "status", "startedAt", "finishedAt",
            "executionMode", "demo", "exitCode", "execution_state",
            "error_class", "evaluated", "state_model_version",
            "state_history", "track", "hyp_id", "exploration_trial", "prescreen_selection")
    out = {k: rec.get(k) for k in keep}
    out["factor"] = rec.get("factor")
    out["dateRange"] = rec.get("dateRange")
    out["stderr"] = (rec.get("stderr") or "")[-400:]
    out["reason"] = (rec.get("result") or {}).get("reason", "")[:300]
    return out
