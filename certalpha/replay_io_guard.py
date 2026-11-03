"""Deny Python-audited I/O during replay. NOT an OS/native-code sandbox.

Preload dependencies and explicit inputs before entering; run in a dedicated
worker. A swallowed denial still fails the replay. Native extension syscalls
require a separate container/OS access policy before whole-chain certification.
"""
from contextlib import contextmanager
import sys
import threading

_lock = threading.Lock()
_active = None
_installed = False


def _hook(event, args):
    if _active is None:
        return
    if (event == 'open' or event.startswith(('socket.', 'subprocess.', 'ctypes.'))
            or event in ('os.system', 'os.fork', 'os.posix_spawn', 'os.exec',
                         'os.spawn', 'os.listdir', 'os.scandir')):
        _active.append(event)
        raise PermissionError('REPLAY_EXTERNAL_IO_DENIED: ' + event)


@contextmanager
def deny_external_io():
    global _active, _installed
    if not _lock.acquire(blocking=False):
        raise RuntimeError('replay I/O guard requires a dedicated non-nested worker')
    denied = []
    try:
        if not _installed:
            sys.addaudithook(_hook)
            _installed = True
        _active = denied
        yield
        if denied:
            raise PermissionError('REPLAY_EXTERNAL_IO_DENIED (caught by runner): ' + ','.join(denied))
    finally:
        _active = None
        _lock.release()
