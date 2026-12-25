"""照搬 deepseek-harness 重试语义后的回归：错误分类、退避重试、永久错误不重试。"""
import urllib.error

import pytest

from certalpha import llm_adapter as la


def _body(text):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}


def _client(monkeypatch, sequence, **kwargs):
    c = la.OpenAICompatClient(api_key="k", base_url="http://x", model="m",
                              max_retries=kwargs.pop("max_retries", 3),
                              timeout_s=kwargs.pop("timeout_s", 5), **kwargs)
    calls = []

    def fake(payload, tid):
        calls.append(1)
        item = sequence.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(c, "_call_racing", fake)
    c.calls = calls
    return c


@pytest.fixture(autouse=True)
def _fast_backoff(monkeypatch):
    monkeypatch.setattr(la, "_backoff_delay", lambda *a, **k: 0.01)


def test_server_error_is_retried(monkeypatch):
    err = urllib.error.HTTPError("http://x", 500, "boom", {}, None)
    c = _client(monkeypatch, [err, _body("ok")])
    assert c.chat("s", "u") == "ok"
    assert len(c.calls) == 2


def test_timeout_gets_one_retry(monkeypatch):
    c = _client(monkeypatch, [TimeoutError("timed out"), _body("ok")])
    assert c.chat("s", "u") == "ok"
    assert len(c.calls) == 2


def test_permanent_401_is_not_retried(monkeypatch):
    err = urllib.error.HTTPError("http://x", 401, "unauthorized", {}, None)
    c = _client(monkeypatch, [err, _body("never")])
    with pytest.raises(RuntimeError):
        c.chat("s", "u")
    assert len(c.calls) == 1


def test_empty_response_is_retried(monkeypatch):
    c = _client(monkeypatch, [_body(""), _body("ok")])
    assert c.chat("s", "u") == "ok"
    assert len(c.calls) == 2


def test_truncated_reply_is_not_retried(monkeypatch):
    err = ValueError("模型回复未完整结束：输出额度不足或内容被上游截断")
    err.truncated = True
    err.finish_reason = "length"
    err.partial_content = "部分"
    c = _client(monkeypatch, [err, _body("never")])
    with pytest.raises(RuntimeError):
        c.chat("s", "u")
    assert len(c.calls) == 1


class _FakeClient:
    def __init__(self, sequence, seen):
        self.sequence = sequence
        self.seen = seen

    def chat(self, system, user):
        self.seen.append(1)
        item = self.sequence.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def test_single_model_chain_retries_transient_failure(monkeypatch):
    sequence = [urllib.error.URLError("connection reset"), "ok"]
    seen = []
    chain = la.AutoModelClient("k", ["only-model"],
                               client_factory=lambda m: _FakeClient(sequence, seen))
    assert chain.chat("s", "u") == "ok"
    assert len(seen) == 2


def test_chain_does_not_retry_permanent_failure(monkeypatch):
    sequence = [urllib.error.HTTPError("http://x", 401, "bad key", {}, None), "never"]
    seen = []
    chain = la.AutoModelClient("k", ["only-model"],
                               client_factory=lambda m: _FakeClient(sequence, seen))
    with pytest.raises(RuntimeError):
        chain.chat("s", "u")
    assert len(seen) == 1
