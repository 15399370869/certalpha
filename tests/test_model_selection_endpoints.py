"""Check the workspace dispatch paths without using live providers or financial data."""
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from certalpha import task_llm, autoresearch_web as research, mining_workbench as mining
from certalpha.llm_adapter import OpenAICompatClient
from scripts import workspace_server as ws

DEFAULT = "deepseek-v4-flash"
PICK = "deepseek-v4.1-flash"
URL = "https://model.example.test/v1"


@pytest.fixture
def settings(tmp_path, monkeypatch):
    config = dict(provider="campus", model=DEFAULT, models=[PICK], endpoint=URL,
                  api_key="offline-only", has_key=True)
    monkeypatch.setattr(ws, "_llm_snapshot", lambda: config.copy())
    monkeypatch.setattr(ws, "CHAT_SESSIONS_FILE", tmp_path / "sessions.json")
    monkeypatch.setattr(ws, "WORKDIR", tmp_path)
    monkeypatch.setattr(ws, "task_client", lambda *args, **kw:
                        task_llm.client(*args, audit_dir=tmp_path / "audit", **kw))
    monkeypatch.setattr(OpenAICompatClient, "_call_racing",
                        Mock(side_effect=AssertionError("unexpected model request")))
    return config


def post(route, body):
    handler = Mock()
    handler.path = "/api/workspace/" + route
    handler.headers = {}
    handler.server.server_port = 8600
    handler._csrf_check.return_value = True
    handler._body.return_value = body
    handler.chats.submit_once.return_value = ({"accepted": True}, 200)
    ws.Handler.do_POST(handler)
    assert handler._json.call_count == 1
    return handler


@pytest.mark.parametrize("name", ["m,n", "m，n", ["m"], 1, "model\n", "a" * 201, "--bad"])
def test_invalid_model_is_rejected_at_entry(settings, name):
    handler = post("chat", {"message": "ok", "model": name})
    assert handler._json.call_args.args[-1] == 400
    handler.chats.submit_once.assert_not_called()
    with pytest.raises(ValueError):
        task_llm.for_model(settings, name)


def test_chat_entry_and_custom_choice(settings):
    result = post("chat", {"message": "ok", "model": PICK})
    assert result.chats.submit_once.call_args.kwargs["llm"]["preferred_model"] == PICK
    assert settings["model"] == DEFAULT
    no_choice = post("chat", {"message": "ok"})
    assert no_choice.chats.submit_once.call_args.kwargs["llm"]["preferred_model"] == ""
    assert result.chats.submit_once.call_args.args[1] != no_choice.chats.submit_once.call_args.args[1]


@pytest.mark.parametrize("route,fn,body", [
    ("factor-review", "certalpha.independent_review.review", {"family": "price"}),
    ("parent-selection", "certalpha.parent_selection.choose", {"goal": "example"}),
    ("subagents/stock-analysis", "certalpha.stock_ai_review.interpret",
     {"parentRef": "draft_123", "observation": {"taskId": "example"}}),
])
def test_transport_option_is_separate_from_evidence(settings, route, fn, body):
    with patch(fn, return_value={"ok": True}) as invoke:
        post(route, dict(body, model=PICK))
        args = invoke.call_args.args
        assert args[-2] == body
        assert args[-1]["model"] == PICK and args[-1]["models"] == [PICK]
        post(route, body)
        assert invoke.call_args.args[-1]["model"] == DEFAULT
    assert settings["model"] == DEFAULT


def test_annual_review_sends_the_selected_model(settings, monkeypatch):
    seen = []

    def transport(self, payload, tid):
        seen.append(json.loads(payload)["model"])
        return {"model": PICK, "choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(OpenAICompatClient, "_call_racing", transport)

    def review(root, body, client):
        assert body == {"code": "example"}
        return {"text": client.chat("offline", "ok")}

    with patch("certalpha.annual_chart.review", review):
        handler = post("market-tools/annual-review", {"code": "example", "model": PICK})
    handler._json.assert_called_once_with({"text": "ok"})
    assert seen == [PICK]


def test_factor_generation_and_retry(settings):
    factor = dict(model=PICK, memory_mode="branch", data_source="csmar", universe="hs300")
    handler = post("runs", {"kind": "ai_generate", "factor": factor})
    llm = handler.runner.start.call_args.kwargs["llm"]
    assert llm["llm_task"]["identity"]["requested_model"] == llm["model"] == PICK
    handler = post("subagents/factor-iteration", {"parentRef": "draft_123", "factor": factor})
    assert handler.runner.start.call_args.kwargs["llm"]["model"] == PICK
    frozen = dict(llm_task=llm['llm_task'])
    resumed = post('runs', dict(kind='ai_generate', factor=frozen))
    resumed_settings = resumed.runner.start.call_args.kwargs['llm']
    assert resumed_settings['model'] == PICK and resumed_settings['llm_task'] == llm['llm_task']
    retry = dict(factor, model=DEFAULT, llm_task=llm["llm_task"])
    handler = post("runs", {"kind": "ai_generate", "factor": retry})
    assert handler._json.call_args.args[0]["code"] == "MODEL_IDENTITY_CONFLICT"
    handler.runner.start.assert_not_called()


def test_paper_tasks_forward_selected_model(settings, tmp_path, monkeypatch):
    with patch.object(ws, "_start_ingestion_note", return_value={"running": True}) as note:
        post("rag/ingestion-note/start", {"doc": "paper.md", "model": PICK})
        assert note.call_args.args[-1]["model"] == PICK
    monkeypatch.setattr(ws, "RAG_CRAWL_STATE_FILE", tmp_path / "crawl.json")
    monkeypatch.setattr(ws, "_reader_jobs", {})
    with patch("certalpha.rag_usage.Usage", return_value=Mock(managed=False)), \
         patch.object(ws, "_rag_reader_source", return_value=({}, {"pdf_sha256": "hash"}, None)), \
         patch.object(ws.threading, "Thread") as worker:
        result = ws._rag_reader_start("paper.md", model=PICK)
        assert result["job"]["model"] == PICK and worker.call_count == 1
        assert "error" in ws._rag_reader_start("paper.md", model=DEFAULT)
        assert worker.call_count == 1
        result = ws._rag_crawl_start("local", "", "example", 1,
                                     settings=task_llm.for_model(settings, PICK))
        assert result["state"]["llm_task"]["identity"]["requested_model"] == PICK
        assert settings["api_key"] not in ws.RAG_CRAWL_STATE_FILE.read_text("utf8")


def test_note_can_use_its_own_model_without_touching_chat(settings, monkeypatch):
    manager = ws.ChatManager()
    session = manager._session("notes")
    session["llm_task"] = task_llm.freeze(settings)
    first = manager._append_message(session, dict(role="assistant", text="abc", ts=ws._now_ms()))
    req = dict(id="note-1", view="plain", quote="abc", start=0,
               question="What?", sessionId="notes", messageId=first["id"], model=PICK)
    fake = Mock(current_model=PICK)
    fake.chat.return_value = "OK"
    make = Mock(return_value=fake)
    monkeypatch.setattr(ws, "task_client", make)
    manager.ask_note(req, settings)
    assert make.call_args.args[0]["model"] == PICK
    assert session["llm_task"]["identity"]["requested_model"] == DEFAULT
    manager.set_model("notes", PICK)
    req.pop("model")
    manager.ask_note(dict(req, id="note-2"), settings)
    assert make.call_args.args[0]["model"] == PICK


@pytest.fixture
def registry(tmp_path, monkeypatch):
    from certalpha import provider_credentials
    base = tmp_path / "certalpha_runs"
    (base / "workspace").mkdir(parents=True)
    conf = dict(active=True, base_url=URL, model=DEFAULT, models=[PICK],
                credential_storage=provider_credentials.STORAGE)
    (base / "workspace/providers.json").write_text(json.dumps({"campus": conf}), encoding="utf8")
    monkeypatch.setattr(provider_credentials, "load_provider_key", lambda *args: "offline-only")
    monkeypatch.setattr(research, "RUNS", base)
    monkeypatch.setattr(mining, "RUNS", base)
    return research.provider()["fingerprint"]


def test_research_and_inquiry_pin_choice(registry, tmp_path, monkeypatch):
    from certalpha import inquiry
    monkeypatch.syspath_prepend(str(Path(ws.__file__).parent))
    from scripts import run_autoresearch_v2 as worker
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    body = dict(mode="search", families=["reversal"], seeds=[17], budget=3,
                provider=registry, model=PICK)
    args = research.plan(body)
    target = args[args.index("--expected-provider") + 1]
    assert target == research.provider(PICK)["fingerprint"] != registry
    selected = args[args.index("--model-id") + 1]
    campaign = worker.active_model(tmp_path, target, selected=selected)
    assert campaign.for_candidate("example").model == PICK
    with pytest.raises(ValueError):
        worker.active_model(tmp_path, target, selected=DEFAULT)
    for bad in [None, "stale"]:
        with pytest.raises(ValueError):
            research.plan(dict(body, provider=bad))
    assert "--model" not in research.plan(dict(body, provider=None, model=""))
    request, active = research._selection(dict(mode="inquiry", family="reversal",
        question="短期反转会随交易拥挤增强吗？", provider=registry, model=PICK))
    question = inquiry.validate(request, active)
    assert question["model"] == PICK and question["provider"] == target


def test_new_mining_registration_can_pin_choice(registry, monkeypatch):
    from scripts import mining_campaign
    monkeypatch.setattr(mining, "snapshots", lambda: [dict(id="fixture", sha="data")])
    body = dict(hypothesis="test scenario", families=["downside", "liquidity"], seed=72,
                min_bp=1.5, min_rankic=.002, snapshot="data", provider=registry, model=PICK)
    with patch.object(mining_campaign, "register", side_effect=RuntimeError("stop before writing")) as call:
        with pytest.raises(RuntimeError, match="stop before writing"):
            mining.register(body)
        web = call.call_args.kwargs["web"]
        assert web["model"] == PICK and web["provider"] == "campus"
        assert web["provider_hash"] == research.provider(PICK)["fingerprint"]
        with pytest.raises(ValueError):
            mining.register(dict(body, provider="stale"))
        assert call.call_count == 1


def test_dashboard_selector_works_for_list_and_custom(registry, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(ws.__file__).parent / "simulation_dashboard"))
    import review
    config = review.configured_settings(tmp_path)
    panel = Mock()
    panel.selectbox.return_value = PICK
    assert review.choose_model(panel, config, "account")["model"] == PICK
    panel.selectbox.return_value = "手动输入模型 ID"
    panel.text_input.return_value = "vendor/new"
    assert review.choose_model(panel, config, "economy")["model"] == "vendor/new"
    assert config["model"] == DEFAULT
