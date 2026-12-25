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


def chat_revision(session):
    events = session.get("events", [])
    return (f"{session.get('status')}:{len(events)}:{len(session.get('messages', []))}:"
            f"{(events or [{}])[-1].get('ts')}:{session.get('_note_revision', 0)}")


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
                 revision=chat_revision(value))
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
    from .mining_workbench import active as mining_active
    if mining_active():
        return True
    with runner.lock:
        running = any(row.get('status') in ('running','queued') for row in runner.runs.values())
    with chats.lock:
        return running or any(row.get('status')=='running' for row in chats.sessions.values())


def serve_turn(handler, chats, session_id, turn_id):
    """One read-only subscription. Reattach with a fresh baseline, never resubmit."""
    with chats.lock:
        session = chats.sessions.get(session_id)
        stream = session.get("_stream") if session else None
        status = session.get("status") if session else None
    if status is None:
        handler._json({"error": "会话不存在"}, 404)
        return
    if stream is None or stream.turn_id != turn_id:
        # A delayed connection must not receive the next answer in this session.
        stream = None
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Cache-Control", "no-cache, no-store, no-transform")
    handler.send_header("Connection", "close")
    handler.send_header("X-Accel-Buffering", "no")
    handler.end_headers()
    handler.close_connection = True
    cursor = None
    next_send = 0.
    try:
        handler.connection.settimeout(5)
        while True:
            if stream is None:
                data = dict(turn=turn_id, op="replace", seq=0, text="", status="stale")
            else:
                pause = next_send - time.monotonic()
                if pause > 0:
                    time.sleep(pause)
                data, cursor = stream.read(cursor)
            if data is None:
                packet = "event: ping\ndata: {}\n\n"
            else:
                packet = "data: " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n\n"
            handler.wfile.write(packet.encode("utf-8"))
            handler.wfile.flush()
            if data and data["status"] != "running":
                return
            # No extra delay before the first text. Coalesce bursts afterwards.
            if data and data["text"]:
                next_send = time.monotonic() + .06
    except (OSError, TimeoutError):
        pass  # losing a reader never cancels the model or duplicates tool effects
