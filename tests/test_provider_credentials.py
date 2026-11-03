import copy
import json
import pytest

from certalpha.provider_credentials import credential_target, STORAGE
from scripts import workspace_server as ws


@pytest.fixture
def vault(tmp_path, monkeypatch):
    store = {}
    monkeypatch.setattr(ws, "PROVIDERS_FILE", tmp_path / "providers.json")
    monkeypatch.setattr(ws, "_PROVIDER_KEYS", {})
    monkeypatch.setattr(ws.Handler, "llm_settings", copy.deepcopy(ws.Handler.llm_settings))
    monkeypatch.setattr(ws.Handler, "llm_key", "")
    monkeypatch.setattr(ws, "store_provider_key", lambda n, u, k: store.__setitem__((n, u), k))
    monkeypatch.setattr(ws, "load_provider_key", lambda n, u: store.get((n, u), ""))
    monkeypatch.setattr(ws, "delete_provider_key", lambda n, u: store.pop((n, u), None))
    return store


def put(**kwargs):
    return ws._upsert_provider({"name": "test-provider", "base_url": "https://example.test/v1",
                               "model": "test-model", "api_key": "unit-test-credential", **kwargs})


def test_target_binds_name_origin_and_path():
    first = credential_target("财大", "https://example.test/v1/")
    assert first == credential_target("财大", "https://EXAMPLE.test/v1")
    assert first != credential_target("other", "https://example.test/v1")
    assert first != credential_target("财大", "https://example.test/v2")
    assert first != credential_target("财大", "https://other.test/v1")


def test_memory_only_is_default(vault):
    put()
    assert vault == {}
    assert "unit-test-credential" not in ws.PROVIDERS_FILE.read_text()


def test_opt_in_survives_process_restart_without_plaintext_registry(vault):
    put(remember_key=True, activate=True)
    registry = ws._load_providers()
    assert registry["test-provider"]["credential_storage"] == STORAGE
    assert "unit-test-credential" not in json.dumps(registry)
    ws._PROVIDER_KEYS.clear()
    ws.Handler.llm_key = ""
    assert ws._restore_provider_credentials(registry) == 1
    result = ws._activate_provider("test-provider")
    assert result["has_key"] and result["remember_key"]
    assert "unit-test-credential" not in json.dumps(result)


def test_endpoint_change_clears_stored_and_memory_key(vault):
    put(remember_key=True)
    ws._upsert_provider({"name": "test-provider", "base_url": "https://other.test/v1"})
    assert not vault and "test-provider" not in ws._PROVIDER_KEYS
    assert "credential_storage" not in ws._load_providers()["test-provider"]


def test_opt_out_removes_storage_but_keeps_current_session(vault):
    put(remember_key=True)
    ws._upsert_provider({"name": "test-provider", "remember_key": False})
    assert not vault and ws._PROVIDER_KEYS["test-provider"]


def test_deletion_removes_credential(vault):
    put(remember_key=True)
    assert ws._delete_provider("test-provider")
    assert not vault and "test-provider" not in ws._PROVIDER_KEYS


def test_reject_invalid_opt_in_without_side_effects(vault):
    put(remember_key=True)
    with pytest.raises(ValueError, match="remember_key"):
        ws._upsert_provider({"name": "test-provider", "remember_key": "false",
                             "base_url": "https://other.test"})
    assert vault
