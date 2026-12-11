"""Bounded read-only workspace status stream. Detailed records stay in existing APIs."""
from collections import deque
import hashlib
import json
import time


def _visible_items(records, active_statuses, limit=200):
    active = []
    recent = deque(maxlen=limit)
    for item in records.items():
        if item[1].get("status") in active_statuses:
            active.append(item)
        else:
            recent.append(item)
    free = max(limit - len(active), 0)
    return active + (list(recent)[-free:] if free else []), len(active)


def status_snapshot(runner, chats):
    with runner.lock:
        items, active_tasks = _visible_items(runner.runs, {"running", "queued"})
        tasks = [
            dict(id=str(key),status=value.get('status','unknown'),
                 revision=hashlib.sha256(json.dumps({
                     'state':value.get('execution_state'),'status':value.get('status'),
                     'history':value.get('state_history',[]),'live':value.get('live'),
                     'stdout_size':len(value.get('stdout') or ''),'stderr_size':len(value.get('stderr') or ''),
                 },sort_keys=True,default=str).encode()).hexdigest())
            for key,value in items
        ]
    with chats.lock:
        items, active_chats = _visible_items(chats.sessions, {"running"})
        sessions = [
            dict(id=str(key),status=value.get('status','idle'),
                 revision=f"{value.get('status')}:{len(value.get('events',[]))}:{len(value.get('messages',[]))}:{(value.get('events') or [{}])[-1].get('ts')}:{value.get('_note_revision', 0)}")
            for key,value in items
        ]
    return dict(tasks=tasks, chats=sessions, active_tasks=active_tasks, active_chats=active_chats)


def serve(handler, runner, chats):
    handler.send_response(200)
    handler.send_header('Content-Type','text/event-stream; charset=utf-8')
    handler.send_header('Cache-Control','no-store')
    handler.send_header('Connection','close')
    handler.send_header('X-Accel-Buffering','no')
    handler.end_headers()
    handler.close_connection=True
    deadline=time.monotonic()+30
    try:
        handler.connection.settimeout(5)
        while time.monotonic()<deadline:
            raw=json.dumps(status_snapshot(runner,chats),ensure_ascii=False,separators=(',',':'))
            handler.wfile.write(('event: snapshot\ndata: '+raw+'\n\n').encode('utf-8'))
            handler.wfile.flush()
            time.sleep(2)
    except (OSError,TimeoutError):
        pass


def is_busy(runner, chats):
    with runner.lock:
        running = any(row.get('status') in ('running','queued') for row in runner.runs.values())
    with chats.lock:
        return running or any(row.get('status')=='running' for row in chats.sessions.values())
