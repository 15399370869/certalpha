"""Task-local model selection tests. Never send a request to an external provider."""
import json
from unittest.mock import Mock

import pytest

from certalpha.task_llm import freeze, client
from certalpha.llm_adapter import OpenAICompatClient
from scripts import workspace_server as ws

V4 = "deepseek-v4-flash"
V41 = "deepseek-v4.1-flash"


@pytest.fixture
def config():
    return dict(provider="campus", model=V4, models=[V41], api_key="not-a-key",
                endpoint="https://model.example.test/v1", has_key=True)


@pytest.fixture
def chats(tmp_path, monkeypatch):
    monkeypatch.setattr(ws, "CHAT_SESSIONS_FILE", tmp_path / "chat.json")
    monkeypatch.setattr(ws, "WORKDIR", tmp_path)
    manager = ws.ChatManager()
    manager._session("case")
    monkeypatch.setattr(manager, "_capture_explicit_memory", Mock())
    queued = []

    class Thread:
        def __init__(self, target, args, **kwargs):
            self.args = args

        def start(self):
            queued.append(self.args)

    monkeypatch.setattr(ws.threading, "Thread", Thread)
    return manager, queued


def test_configured_choice_is_bound_before_freeze(config):
    task = freeze(config, override=V41)
    assert task["identity"]["requested_model"] == V41
    assert config["model"] == V4
    with pytest.raises(ValueError):
        freeze(config, override=V4, previous=task)


def test_chat_request_overrides_without_mutating_global_or_history(chats, config, tmp_path, monkeypatch):
    manager, queued = chats
    sess = manager.sessions["case"]
    old = freeze(config)
    sess["llm_task"] = old
    sess["messages"] = [dict(role="user", text="earlier", id="prior", ts="old")]
    sid, err = manager.start_turn("hello", dict(config, preferred_model=V41), sid="case")
    assert err is None and sid == "case" and len(queued) == 1
    settings = queued[0][2]
    new = settings["llm_task"]
    assert new["task_id"] != old["task_id"] and old["identity"]["requested_model"] == V4
    assert new["identity"]["requested_model"] == settings["model"] == V41
    assert settings["models"] == [V41]
    assert config["model"] == V4
    assert [m["text"] for m in sess["messages"]] == ["earlier", "hello"]
    assert sess["messages"][-1]["taskId"] == new["task_id"]
    seen = []

    def transport(self, payload, tid):
        seen.append(json.loads(payload)["model"])
        return {"model": V41, "choices": [{"message": {"content": "OK"}}]}

    monkeypatch.setattr(OpenAICompatClient, "_call_racing", transport)
    assert client(settings, "research_chat", audit_dir=tmp_path / "audit").chat("a", "b") == "OK"
    assert seen == [V41]
    assert manager.set_model(sid, V4)["code"] == "MODEL_TASK_BUSY"
    assert sess["llm_task"] == new
    sess["status"] = "done"
    manager._persist_locked(sess)
    restored = ws.ChatManager()
    assert restored.sessions[sid]["llm_task"] == new
    assert restored.sessions[sid]["messages"][-1]["taskId"] == new["task_id"]
    _, err = restored.start_turn("continue", config, sid=sid)
    assert err is None and queued[-1][2]["llm_task"] == new
    assert queued[-1][2]["model"] == V41
    assert "not-a-key" not in json.dumps(restored.snapshot_locked(restored.sessions[sid]))


def test_selector_and_clear_are_next_turn_choices(chats, config):
    manager, queued = chats
    sess = manager.sessions["case"]
    sess["llm_task"] = freeze(config)
    assert manager.set_model("case", V41)["override"] == V41
    assert manager.start_turn("hello", config, sid="case")[1] is None
    assert queued[-1][2]["model"] == V41
    sess["status"] = "done"
    assert manager.set_model("case", "")["override"] == ""
    assert manager.start_turn("back", config, sid="case")[1] is None
    assert queued[-1][2]["model"] == V4
    assert queued[0][2]["llm_task"]["task_id"] != queued[1][2]["llm_task"]["task_id"]


def test_guard_against_broken_task_and_follow_only_when_requested(chats, config):
    from certalpha.task_llm import bind
    with pytest.raises(ValueError):
        bind(config, V41, previous={"invalid": True}, allow_new=True)
    manager, queued = chats
    assert manager.start_turn("first", config, sid="case")[1] is None
    session = manager.sessions["case"]
    session['status'] = 'done'
    assert manager.start_turn("follow", dict(config, model=V41), sid="case")[1] is None
    assert queued[0][2]["model"] == V4 and queued[1][2]["model"] == V41
    first_id = queued[0][2]["llm_task"]["task_id"]
    assert queued[1][2]["llm_task"]["task_id"] != first_id
    session['status'] = 'done'
    manager.set_model("case", V41)
    assert manager.start_turn("pinned", config, sid="case")[1] is None
    assert queued[-1][2]["model"] == V41
    assert queued[1][2]["llm_task"] == queued[-1][2]["llm_task"]


def test_chat_can_select_an_unlisted_custom_model(chats, config):
    manager, queued = chats
    other = "campus/qa:version-2"
    assert manager.set_model("case", other)["override"] == other
    assert manager.start_turn("go", config, sid="case")[1] is None
    assert queued[0][2]["llm_task"]["identity"]["requested_model"] == other
    assert config["model"] == V4
