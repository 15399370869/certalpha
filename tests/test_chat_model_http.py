"""Real HTTP path with an isolated, loopback-only OpenAI-compatible model."""
import json
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from certalpha import task_llm, workspace_usage
from scripts import workspace_server as ws


def test_switch_and_replay_over_http(tmp_path, monkeypatch):
    v4, v41 = "deepseek-v4-flash", "deepseek-v4.1-flash"
    captured = []
    monkeypatch.setattr(ws, "WORKDIR", tmp_path)
    monkeypatch.setattr(ws, "CHAT_SESSIONS_FILE", tmp_path / "sessions.json")
    monkeypatch.setattr(ws, "HISTORY_FILE", tmp_path / "history.jsonl")
    monkeypatch.setattr(ws, "_notes_dir", lambda: str(tmp_path / "notes"))
    monkeypatch.setattr(workspace_usage, "DEFAULT_PATH", tmp_path / "usage.jsonl")
    monkeypatch.setattr(ws, "task_client", lambda *a, **k: task_llm.client(
        *a, **k, audit_dir=tmp_path / "audit", timeout_s=8, max_retries=1))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setattr(ws.Handler, '_models_cache', {'at': 0, 'models': [], 'source': ''})

    class Model(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path == '/v1/models'
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'data': [{'id': v4}]}).encode())

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            captured.append(request)
            payload = ("OK" if request["messages"][-1]["content"] == "OK" else
                       json.dumps({"action": "reply", "text": "ack-" + str(len(captured))}))
            data = json.dumps({"model": request["model"], "choices": [
                {"message": {"content": payload}, "finish_reason": "stop"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    class Handler(ws.Handler):
        chats = ws.ChatManager()

    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as model, \
         ThreadingHTTPServer(("127.0.0.1", 0), Handler) as app:
        config = dict(provider="campus", api_key="offline-only", has_key=True,
                      endpoint=f"http://127.0.0.1:{model.server_port}/v1", model=v4, models=[v41])
        monkeypatch.setattr(ws, "_llm_snapshot", lambda: dict(config))
        for server in [model, app]:
            Thread(target=server.serve_forever, daemon=True).start()

        def send(body, route="chat", status=200):
            connection = HTTPConnection("127.0.0.1", app.server_port, timeout=12)
            try:
                connection.request("POST", "/api/workspace/" + route, body=json.dumps(body),
                                   headers={"Origin": f"http://127.0.0.1:{app.server_port}",
                                            "Content-Type": "application/json"})
                response = connection.getresponse()
                result = json.loads(response.read())
                assert response.status == status, result
                return result
            finally:
                connection.close()

        def completed(sid):
            end = time.monotonic() + 18
            while time.monotonic() < end:
                snap = Handler.chats.snapshot(sid)
                if snap["status"] != "running":
                    assert snap["status"] == "done", snap["messages"][-1]
                    return snap
                time.sleep(.02)
            raise AssertionError("chat worker did not finish")

        try:
            first = dict(message="Say one", requestId="request-one")
            sid = send(first)["id"]
            before = completed(sid)
            assert before["followsDefault"] and before["taskModel"] == v4
            send(dict(sessionId=sid, model=v41), "chat/model")
            second = dict(message="Say two", sessionId=sid, model=v41, requestId="request-two")
            send(second)
            after = completed(sid)
            assert after["taskModel"] == v41 and after["override"] == v41
            assert len(after["messages"]) == 4
            assert after["messages"][-1]["taskId"] != before["messages"][-1]["taskId"]
            assert "ack-1" in str(captured[1]["messages"])
            send(second)
            send(dict(second, model=v4), status=409)
            assert [r["model"] for r in captured] == [v4, v41]
            send(dict(sessionId=sid, model=""), "chat/model")
            send(dict(message="Say three", sessionId=sid, requestId="request-three"))
            last = completed(sid)
            assert last["followsDefault"] and last["taskModel"] == v4
            assert [r["model"] for r in captured] == [v4, v41, v4]
            assert [m["text"] for m in last["messages"] if m["role"] == "assistant"] == ["ack-1", "ack-2", "ack-3"]
            expected = dict(provider="campus", endpoint=config["endpoint"], model=v4, testModel=v41)
            assert send(dict(expected, model="stale"), "llm-test")["stale"]
            assert not send(dict(expected, testModel=[v41]), "llm-test")["ok"]
            receipt = send(expected, "llm-test")
            assert receipt["ok"] and receipt["reply_is_ok"]
            assert receipt["model"] == receipt["returned_model"] == v41
            assert [r["model"] for r in captured] == [v4, v41, v4, v41]
            assert captured[-1]['max_tokens'] == 256 and captured[-1]['stream']
            assert captured[-1]['thinking'] == {'type': 'disabled'}
            assert [m['content'] for m in captured[-1]['messages']] == ['Reply only OK.', 'OK']
            assert all('thinking' not in payload for payload in captured[:-1])
            assert v41 in Handler._selectable_models()['models']
            generic = send(dict(expected, testModel="unrelated"), "llm-test")
            assert generic["ok"] and generic["model"] == "unrelated"
            assert "thinking" not in captured[-1] and len(captured) == 5
            assert config["model"] == v4
        finally:
            app.shutdown()
            model.shutdown()
