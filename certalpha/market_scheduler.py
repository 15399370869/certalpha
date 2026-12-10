"""Run website market updates independently of an open browser or Codex chat."""
import os
from pathlib import Path
import subprocess
import sys
import threading
from datetime import datetime, timedelta

from .market_tools import TZ, VERSION, folder, read


class MarketScheduler:
    def __init__(self, root):
        self.root = Path(root)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, name='market-close-scheduler', daemon=True)
        self.worker = None

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=2)

    def tick(self, clock):
        if clock.weekday() >= 5 or (clock.hour, clock.minute) < (18, 30):
            return
        if self.worker and self.worker.poll() is None:
            return
        base = folder(self.root)
        status = read(base / 'status.json', {})
        started = status.get('started_at')
        if started:
            started_at = datetime.fromisoformat(started)
            if started_at.date() == clock.date():
                state = status.get('state')
                if state == 'skipped':
                    return
                if state in ('success', 'unchanged'):
                    pointer = read(base / 'active.json', {})
                    dashboard = read(base / 'runs' / pointer.get('run_id', 'none') / 'dashboard.json', {})
                    if dashboard.get('target_date') == clock.date().isoformat() and dashboard.get('calculation_version') == VERSION and not dashboard.get('errors'):
                        return
                if clock - started_at < timedelta(minutes=15):
                    return
        base.mkdir(parents=True, exist_ok=True)
        with (base / 'scheduler.log').open('a', encoding='utf-8') as log:
            self.worker = subprocess.Popen(
                [sys.executable, '-X', 'utf8', '-B', '-m', 'certalpha.market_tools', '--scheduled'],
                cwd=self.root, stdout=log, stderr=log,
                env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )

    def _loop(self):
        while not self.stop_event.is_set():
            try:
                self.tick(datetime.now(TZ))
            except Exception:
                import logging
                logging.getLogger(__name__).exception('Market scheduler tick failed')
            self.stop_event.wait(60)
