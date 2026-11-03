"""Provider config and real chat probe regressions, using only loopback fixtures."""
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certalpha.llm_adapter import OpenAICompatClient
from certalpha.llm_connection import normalize_base_url, probe_connection, provider_error
from scripts import workspace_server as ws


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.calls.append(("GET", self.path, {}))
        self.send_response(self.server.models_status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": "m"}],
                                    **({"error": {"message": "list forbidden"}} if self.server.models_status != 200 else {})}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append(("POST", self.path, body))
        mode = self.server.mode
        if mode == "denied":
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"invalid key sk-test-secret"}}')
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json" if mode == "json" else "text/event-stream")
        self.end_headers()
        if mode == "json":
            self.wfile.write(b'{"choices":[{"message":{"content":"OK"}}],"model":"m"}')
            return
        if mode == "error":
            self.wfile.write(b'data: {"error":{"message":"no quota sk-test-secret"}}\n\n')
            return
        self.wfile.write(b': heartbeat\n\ndata: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n')
        if mode != "empty":
            self.wfile.write(b'data: {"choices":[{"index":0,"delta":{"content":"OK"}}],"model":"m"}\n\n')
        if mode != "partial":
            reason = "length" if mode == "length" else "stop"
            self.wfile.write(('data: ' + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}) + '\n\ndata: [DONE]\n\n').encode())


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_file = ws.PROVIDERS_FILE
        self.old_settings = dict(ws.Handler.llm_settings)
        self.old_key = ws.Handler.llm_key
        self.old_keys = dict(ws._PROVIDER_KEYS)
        self.old_cache = dict(ws.Handler._models_cache)
        ws.PROVIDERS_FILE = Path(self.temp.name) / "providers.json"
        ws.Handler.llm_settings = {"provider": "", "endpoint": "", "model": "", "models": [],
                                   "temperature": 0.0, "has_key": False, "rag_strict": False}
        ws.Handler.llm_key = ""
        ws._PROVIDER_KEYS.clear()
        ws.Handler._models_cache = {"at": 0, "models": None, "source": ""}
        self.remote = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        self.remote.mode = "sse"
        self.remote.models_status = 200
        self.remote.calls = []
        self.remote.daemon_threads = True
        self.thread = threading.Thread(target=self.remote.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.remote.server_port}/v1"
        self.cfg = {"provider": "test", "endpoint": self.base, "model": "m", "temperature": 0.0}

    def tearDown(self):
        self.remote.shutdown()
        self.remote.server_close()
        self.thread.join(2)
        ws.PROVIDERS_FILE = self.old_file
        ws.Handler.llm_settings = self.old_settings
        ws.Handler.llm_key = self.old_key
        ws._PROVIDER_KEYS.clear()
        ws._PROVIDER_KEYS.update(self.old_keys)
        ws.Handler._models_cache = self.old_cache
        self.temp.cleanup()

    def save(self, **extra):
        return ws._upsert_provider({"name": "test", "base_url": self.base + "/chat/completions/",
                                    "model": "m", "api_key": "sk-test-secret", "activate": True, **extra})

    def test_full_endpoint_normalization(self):
        for suffix in ("", "/", "/chat/completions", "/chat/completions/", "/models"):
            self.assertEqual(normalize_base_url(self.base + suffix), self.base)

    def test_invalid_url_fails_before_writing(self):
        for value in ("", "ftp://bad", "https://u:secret@host/v1", "https://host/v1?key=x", "https://host:bad/v1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.save(base_url=value)
        self.assertFalse(ws.PROVIDERS_FILE.exists())
        self.assertFalse(ws._PROVIDER_KEYS)

    def test_save_activates_same_config_without_claiming_tested(self):
        self.save()
        self.assertEqual(ws.Handler.llm_settings["endpoint"], self.base)
        self.assertEqual(ws.Handler.llm_key, "sk-test-secret")
        self.assertTrue(ws._all_providers_public()[0]["active"])
        self.assertIsNone(ws.Handler._models_cache["models"])
        self.assertNotIn("sk-test-secret", ws.PROVIDERS_FILE.read_text())

    def test_edit_active_provider_updates_runtime(self):
        self.save()
        ws._upsert_provider({"name": "test", "model": "m2", "temperature": 0})
        self.assertEqual(ws.Handler.llm_settings["model"], "m2")
        self.assertEqual(ws.Handler.llm_settings["temperature"], 0)
        self.assertEqual(ws.Handler.llm_key, "sk-test-secret")

    def test_host_change_does_not_reuse_credential(self):
        self.save()
        ws._upsert_provider({"name": "test", "base_url": "https://other.example/v1"})
        self.assertFalse(ws.Handler.llm_key)
        self.assertFalse(ws.Handler.llm_settings["has_key"])

    def test_compat_settings_route_is_not_second_source(self):
        self.save()
        ws._update_llm_settings({"model": "new-default", "temperature": 0})
        self.assertEqual(ws._load_providers()["test"]["model"], "new-default")
        self.assertEqual(ws.Handler.llm_settings["model"], "new-default")

    def test_bai_startup_key_never_bound_to_sufe(self):
        ws._bind_bai_startup_key({"sufe": {"base_url": "https://newapi.sufe.edu.cn/v1"},
                                  "bai": {"base_url": "https://api.b.ai/v1"}}, "bai-key")
        self.assertEqual(ws._PROVIDER_KEYS, {"bai": "bai-key"})

    def test_sse_test_and_production_use_same_exact_default(self):
        with patch.dict(os.environ, {"CERTALPHA_MODEL": "wrong-model", "CERTALPHA_BASE_URL": "http://invalid.test"}):
            result = probe_connection(self.cfg, "sk-test-secret")
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["transport"], "sse")
        self.assertEqual(self.remote.calls[0][1], "/v1/chat/completions")
        self.assertEqual(self.remote.calls[0][2]["model"], "m")
        self.assertTrue(self.remote.calls[0][2]["stream"])
        self.assertEqual(self.remote.calls[0][2]["temperature"], 0)

    def test_models_forbidden_does_not_fail_working_chat(self):
        self.remote.models_status = 403
        result = probe_connection(self.cfg, "sk-test-secret")
        self.assertTrue(result["ok"], result)
        self.assertIn("403", result["models_warning"])

    def test_models_ok_cannot_mask_failed_chat(self):
        self.remote.mode = "denied"
        result = probe_connection(self.cfg, "sk-test-secret")
        self.assertFalse(result["ok"])
        self.assertIn("401", result["error"])
        self.assertNotIn("sk-test-secret", json.dumps(result))
        self.assertEqual(len(self.remote.calls), 1)

    def test_partial_empty_and_error_streams_fail(self):
        for mode in ("partial", "empty", "error", "length"):
            with self.subTest(mode=mode):
                self.remote.mode = mode
                result = probe_connection(self.cfg, "sk-test-secret")
                self.assertFalse(result["ok"], result)
                self.assertNotIn("sk-test-secret", json.dumps(result))

    def test_json_response_compatibility(self):
        self.remote.mode = "json"
        client = OpenAICompatClient(api_key="k", base_url=self.base, model="m", max_retries=1)
        self.assertEqual(client.chat("s", "u"), "OK")
        self.assertEqual(client.last_transport, "json")

    def test_missing_key_or_stale_screen_never_calls_network(self):
        self.assertFalse(probe_connection(self.cfg, "")["ok"])
        self.save()
        result = ws._test_llm_connection({"model": "wrong"})
        self.assertTrue(result["stale"])
        self.assertFalse(self.remote.calls)

    def test_config_change_during_probe_invalidates_success(self):
        self.save()
        def switched(*args):
            ws._upsert_provider({"name": "test", "model": "m2"})
            return {"ok": True, "models": ["m"]}
        with patch.object(ws, "probe_connection", side_effect=switched):
            result = ws._test_llm_connection()
        self.assertFalse(result["ok"])
        self.assertTrue(result["stale"])
        self.assertIsNone(ws.Handler._models_cache["models"])

    def test_concurrent_upserts_preserve_all_providers(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda i: ws._upsert_provider({"name": f"p{i}", "base_url": self.base, "model": "m"}), range(12)))
        self.assertEqual(len(ws._load_providers()), 12)

    def test_delete_invalidates_runtime_and_cache(self):
        self.save()
        ws.Handler._models_cache["models"] = ["m"]
        self.assertTrue(ws._delete_provider("test"))
        self.assertFalse(ws.Handler.llm_key)
        self.assertIsNone(ws.Handler._models_cache["models"])

    def test_http_errors_redact_key_before_truncation(self):
        exc = HTTPError("https://example.test", 401, "Unauthorized", {},
                        io.BytesIO(b'{"error":{"message":"Bearer sk-test-secret"}}'))
        result = provider_error(exc, "sk-test-secret")
        self.assertIn("401", result)
        self.assertNotIn("sk-test-secret", result)

    def test_http_save_then_probe(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), ws.Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        origin = f"http://127.0.0.1:{server.server_port}"
        def post(path, body):
            req = Request(origin + path, data=json.dumps(body).encode(),
                          headers={"Origin": origin, "Content-Type": "application/json"})
            with urlopen(req, timeout=10) as response:
                return json.load(response)
        try:
            saved = post("/api/workspace/providers/upsert", {"name": "test", "base_url": self.base + "/chat/completions",
                        "model": "m", "api_key": "sk-test-secret", "activate": True})
            self.assertEqual(saved["connection_status"], "not_tested")
            self.assertFalse(self.remote.calls)
            tested = post("/api/workspace/llm-test", {"provider": "test", "endpoint": self.base, "model": "m"})
            self.assertTrue(tested["ok"], tested)
            self.assertNotIn("sk-test-secret", json.dumps(tested))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
