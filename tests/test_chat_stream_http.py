"""Real workbench HTTP handler, provider wire format, durable state and reconnects.

Every endpoint is on loopback, supplied by this fixture. No provider settings
or user workspaces are loaded.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace

import pytest

from certalpha import llm_adapter, task_llm, workspace_usage
from certalpha.hermes_bridge import HermesBridge
from scripts import workspace_server as ws


def frame(delta=None, finish=None):
    item = {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
    return ("data: " + json.dumps(item) + "\n\n").encode()


@contextmanager
def streaming_app(tmp_path, monkeypatch, *, attempts=3):
    state = SimpleNamespace(queue=[], calls=[], tools=[], streams=[], readers=[], snapshots=0,
                            first=Event(), finish=Event(), audit=tmp_path / "audit",
                            output=tmp_path, posts=0)
    monkeypatch.setattr(ws, "WORKDIR", tmp_path)
    monkeypatch.setattr(ws, "CHAT_SESSIONS_FILE", tmp_path / "history.json")
    monkeypatch.setattr(ws, "HISTORY_FILE", tmp_path / "history.jsonl")
    monkeypatch.setattr(ws, "_notes_dir", lambda: str(tmp_path / "notes"))
    monkeypatch.setattr(workspace_usage, "DEFAULT_PATH", tmp_path / "usage.jsonl")
    monkeypatch.setattr(ws, "task_client", lambda *a, **k: task_llm.client(
        *a, **k, audit_dir=state.audit, timeout_s=12, max_retries=attempts))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setattr(HermesBridge, "load", lambda self: self)
    monkeypatch.setattr(HermesBridge, "skills_prompt", lambda self: "fixture skills")
    monkeypatch.setattr(HermesBridge, "list_skills", lambda self: state.tools.append(1) or [])
    monkeypatch.setattr(llm_adapter, "_backoff_delay", lambda *a: .02)

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            state.calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if not state.queue:
                self.send_error(400)
                return
            step = state.queue.pop(0)
            if isinstance(step, int):
                self.send_response(step)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for item in step:
                    if callable(item):
                        item()
                    else:
                        self.wfile.write(item)
                        self.wfile.flush()
            except OSError:
                pass

    class Handler(ws.Handler):
        chats = ws.ChatManager()

        def _api_get(self, path, qs):
            if "/stream/" in path:
                state.streams.append(path)
                state.readers.append(self.connection)
            elif path.startswith("/api/workspace/chat/"):
                state.snapshots += 1
            # Keep unrelated workspace widgets and provider discovery offline.
            elif path == "/api/workspace/chat-models":
                return self._json({"models": ["deepseek-v4.1-flash"], "current": "deepseek-v4.1-flash"})
            elif path == "/api/workspace/llm-settings":
                return self._json({"provider":"local","model":"deepseek-v4.1-flash","has_key":True,"models":[]})
            elif path not in ("/api/workspace/events", "/api/workspace/chat-sessions"):
                return self._json({})
            return super()._api_get(path, qs)

        def do_POST(self):
            if self.path == "/api/workspace/chat":
                state.posts += 1
            return super().do_POST()

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as model, \
            ThreadingHTTPServer(("127.0.0.1", 0), Handler) as app:
        settings = dict(provider="local", model="deepseek-v4.1-flash", models=[],
                        api_key="test-local-only", endpoint=f"http://127.0.0.1:{model.server_port}/v1")
        monkeypatch.setattr(ws, "_llm_snapshot", lambda: dict(settings))
        for server in (model, app):
            Thread(target=server.serve_forever, kwargs={"poll_interval": .035}, daemon=True).start()
        state.app = app
        state.cm = Handler.chats
        state.url = f"http://127.0.0.1:{app.server_port}"
        try:
            yield state
        finally:
            state.finish.set()
            app.shutdown()
            model.shutdown()


def send(state, *, sid="", rid="same-request", text="解释一个概念", cancel=False):
    conn = HTTPConnection("127.0.0.1", state.app.server_port, timeout=10)
    try:
        conn.request("POST", "/api/workspace/chat" + ("/cancel" if cancel else ""),
                     body=json.dumps(dict(sessionId=sid, message=text, requestId=rid)),
                     headers={"Content-Type":"application/json", "Origin":state.url})
        res = conn.getresponse()
        result = json.loads(res.read())
        assert res.status == 200, result
        return result
    finally:
        conn.close()


def attach(state, snapshot):
    conn = HTTPConnection("127.0.0.1", state.app.server_port, timeout=4)
    conn.request("GET", "/api/workspace/chat/" + snapshot["id"] + "/stream/" + snapshot["streamTurnId"])
    response = conn.getresponse()
    assert response.status == 200 and response.getheader("Content-Type").startswith("text/event-stream")
    return response


def read_event(response):
    while True:
        line = response.readline()
        assert line, "early EOF"
        if line.startswith(b"data: "):
            return json.loads(line[6:])


def final(state, sid):
    end = monotonic() + 8
    while monotonic() < end:
        snap = state.cm.snapshot(sid)
        if snap["status"] != "running":
            return snap
        sleep(.015)
    pytest.fail("worker did not finish")


DONE = [frame(finish="stop"), b"data: [DONE]\n\n"]


def test_reconnect_during_active_generation_without_replay(tmp_path, monkeypatch):
    with streaming_app(tmp_path, monkeypatch) as state:
        state.queue.append([
            frame({"reasoning_content": "DO_NOT_PUBLISH"}),
            frame({"content": '{"action":"reply","text":"第一段'}),
            state.first.set, lambda: state.finish.wait(6),
            frame({"content": '第二段","visual":{"kind":"none"}}'}), *DONE,
        ])
        ack = send(state)
        sid = ack["id"]
        assert state.first.wait(2)
        with attach(state, ack) as response:
            data = read_event(response)
            if data["text"] == "":
                data = read_event(response)
            assert data["text"] == "第一段" and data["status"] == "running"
        # Both a new view and a replay of the original HTTP acknowledgement
        # attach to the active turn. Neither may submit another model call.
        again = send(state)
        assert ack["streamTurnId"] == again["streamTurnId"]
        assert "第一段" not in str(state.cm.snapshot(sid))
        with attach(state, {**ack, "streamTurnId": "f"*32}) as wrong:
            stale = read_event(wrong)
            assert stale["status"] == "stale" and stale["text"] == ""
        with attach(state, again) as second:
            data = read_event(second)
            assert data["op"] == "replace" and data["text"] == "第一段"
            state.finish.set()
            for _ in range(4):
                data = read_event(second)
                if data["status"] == "done":
                    break
            assert data["status"] == "done"
        saved = final(state, sid)
        assert [m["text"] for m in saved["messages"]] == ["解释一个概念", "第一段第二段"]
        assert "streamTurnId" not in saved and "DO_NOT_PUBLISH" not in str(saved)
        assert saved["progress"][-1]["first_text_ms"] >= 0
        assert len(state.calls) == 1
        assert "第一段第二段" in str(ws.ChatManager().snapshot(sid)["messages"])


def test_provider_break_after_tool_preserves_context_and_identity(tmp_path, monkeypatch):
    with streaming_app(tmp_path, monkeypatch) as state:
        state.queue.extend([
            [frame({"content": '{"action":"list_skills"}'}), *DONE],
            [frame({"content": '{"action":"reply","text":"前缀ABC'})],
            [frame({"content": '{"action":"reply","text":"ABC完成"}'}), *DONE],
        ])
        result = final(state, send(state)["id"])
        assert result["status"] == "done", result["messages"]
        assert result["messages"][-1]["text"] == "前缀ABC完成"
        assert len(state.calls) == 3 and state.tools == [1]
        assert all(x["model"] == "deepseek-v4.1-flash" for x in state.calls)
        last = state.calls[-1]["messages"]
        assert last[:-1] == state.calls[-2]["messages"]
        assert sum(m["role"] == "system" for m in last) == 1
        assert "前缀ABC" in last[-1]["content"] and "[工具结果]" in last[-2]["content"]
        events = result["progress"][-1]["events"]
        assert len([e for e in events if e.get("status") == "resume"]) == 1
        assert "前缀ABC" not in str(events)
        assert len(list(state.audit.glob("*/task.json"))) == 1


def test_incomplete_tool_is_never_dispatched_and_retry_budget_is_shared(tmp_path, monkeypatch):
    with streaming_app(tmp_path, monkeypatch) as state:
        state.queue.extend([503, [frame({"content": '{"action":"list_skills"}'})],
                            [frame({"content": '{"action":"list_skills"'})], 500])
        result = final(state, send(state)["id"])
        assert result["status"] == "error" and len(state.calls) == 3
        assert state.tools == []
        assert state.calls[0] == state.calls[1] == state.calls[2]


@pytest.mark.parametrize("failure", ["filtered", "denied", "malicious", "once"])
def test_never_resume_refusal_or_allow_new_action(tmp_path, monkeypatch, failure):
    with streaming_app(tmp_path, monkeypatch, attempts=1 if failure == "once" else 3) as state:
        part = frame({"content": '{"action":"reply","text":"片段'})
        if failure == "denied":
            state.queue.append(401)
        elif failure == "filtered":
            state.queue.append([part, frame(finish="content_filter")])
        else:
            state.queue.append([part])
        state.queue.append([frame({"content": '{"action":"list_skills"}'}), *DONE])
        result = final(state, send(state)["id"])
        assert result["status"] == "error" and not state.tools
        assert len(state.calls) == (2 if failure == "malicious" else 1)


def test_stop_interrupts_a_blocking_stream_without_replaying(tmp_path, monkeypatch):
    with streaming_app(tmp_path, monkeypatch) as state:
        state.queue.append([frame({"content": '{"action":"reply","text":"旧内容'}),
                            state.first.set, lambda: state.finish.wait(5),
                            frame({"content": '迟到"}'}), *DONE])
        ack = send(state)
        assert state.first.wait(2)
        with attach(state, ack) as response:
            event = read_event(response)
            if not event["text"]:
                event = read_event(response)
            assert event["text"] == "旧内容"
            start = monotonic()
            send(state, sid=ack["id"], cancel=True)
            assert final(state, ack["id"])["status"] == "stopped"
            assert monotonic() - start < 1.5
            state.finish.set()
            assert "迟到" not in str(state.cm.snapshot(ack["id"]))
            assert len(state.calls) == 1


def test_live_long_history_has_one_user_turn_and_no_preliminary_summary(tmp_path, monkeypatch):
    monkeypatch.setenv("CERTALPHA_CHAT_HISTORY_MAX_TOKENS", "470")
    with streaming_app(tmp_path, monkeypatch) as state:
        session = state.cm._session("seeded-chat")
        with state.cm.lock:
            for i in range(16):
                state.cm._append_message(session, {"role":"user" if i % 2 == 0 else "assistant",
                    "text":"原始内容-" + str(i) + "长" * 84, "ts":f"2026-10-01 10:00:{i:02}"})
            state.cm._persist_locked(session)
        state.cm.summaries.add("seeded-chat", {"sections":{"任务目标":"已保存的目标"},
                               "covered_ids":[session["messages"][0]["id"]]})
        state.queue.append([frame({"content": '{"action":"reply","text":"已收到"}'}), *DONE])
        result = final(state, send(state, sid=session["id"], text="原始问题仅出现一次")["id"])
        assert result["status"] == "done" and len(state.calls) == 1
        messages = state.calls[0]["messages"]
        assert str(messages).count("原始问题仅出现一次") == 1
        assert "已保存的目标" in str(messages)
        assert "已保存的目标" not in messages[0]["content"]
        assert messages[-2]["role"] == "assistant" and "原始内容-15" in messages[-2]["content"]
        assert result["context_usage"]["sent_tokens"] <= 470
        assert len(result["messages"]) == 18


def test_response_length_resumes_only_the_missing_text(tmp_path, monkeypatch):
    with streaming_app(tmp_path, monkeypatch) as state:
        state.queue.extend([[frame({"content": '{"action":"reply","text":"先生成XYZ'}, "length")],
                            [frame({"content": '{"action":"reply","text":"XYZ，下半段"}'}), *DONE]])
        result = final(state, send(state)["id"])
        assert result["messages"][-1]["text"] == "先生成XYZ，下半段"
        assert result["status"] == "done" and len(state.calls) == 2


def test_explicit_refusal_is_not_an_empty_answer_to_retry(tmp_path, monkeypatch):
    with streaming_app(tmp_path, monkeypatch) as state:
        state.queue.extend([[frame({"refusal":"DECLINED"}), *DONE], 500])
        result = final(state, send(state)["id"])
        assert result["status"] == "error" and len(state.calls) == 1
        assert "CONTENT_REFUSED" in result["messages"][-1]["text"] and "DECLINED" not in str(result)
