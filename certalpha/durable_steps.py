"""Durable subprocess evidence for bounded daily collection steps."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import uuid


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def now():
    return datetime.now(timezone.utc).isoformat()


class StepFailure(RuntimeError):
    def __init__(self, name, status):
        self.step = name
        self.status = status
        super().__init__(f'{name}: {status}; see durable step evidence')


def stop_tree(process):
    if os.name == 'nt':
        result = subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                                capture_output=True, timeout=15,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode and process.poll() is None:
            raise RuntimeError('process tree termination failed')
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait(timeout=10)


def run_step(root, run, name, command, *, timeout=1800):
    root, run = Path(root), Path(run)
    if not name or Path(name).name != name or name in ('.', '..'):
        raise ValueError('invalid step name')
    run.mkdir(parents=True, exist_ok=True)
    receipt = run / (name + '.json')
    # A failed or interrupted step is immutable evidence, never overwritten.
    if receipt.exists():
        raise ValueError('step evidence already exists')
    stdout, stderr = run / (name + '.stdout.log'), run / (name + '.stderr.log')
    value = dict(status='RUNNING', started_at=now(), ended_at=None, returncode=None,
                 stdout_path=stdout.name, stderr_path=stderr.name, timeout_seconds=timeout)
    save(receipt, value)
    process = None
    try:
        with stdout.open('xb') as out, stderr.open('xb') as err:
            process = subprocess.Popen(command, cwd=root, stdout=out, stderr=err,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                start_new_session=os.name != 'nt',
                env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUNBUFFERED': '1'})
            value['pid'] = process.pid
            save(receipt, value)
            try:
                code = process.wait(timeout=timeout)
                value.update(status='COMPLETED' if code == 0 else 'FAILED', returncode=code)
            except subprocess.TimeoutExpired:
                value['status'] = 'TIMED_OUT'
                stop_tree(process)
                value['returncode'] = process.returncode
    except BaseException as exc:
        value.update(status='INTERRUPTED' if not isinstance(exc, Exception) else 'FAILED',
                     error_type=type(exc).__name__)
        if process is not None and process.poll() is None:
            try:
                stop_tree(process)
            except Exception:
                value.update(status='CLEANUP_FAILED', cleanup_required=True)
        exc.step, exc.status, exc.run = name, value['status'], str(run)
        raise
    finally:
        value['ended_at'] = now()
        save(receipt, value)
    if value['status'] != 'COMPLETED':
        error = StepFailure(name, value['status'])
        error.run = str(run)
        raise error
    return value
