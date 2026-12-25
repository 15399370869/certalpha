"""Shared endpoint and wire-format handling for provider probes and real chats."""
from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit, urlunsplit


def normalize_base_url(value: str) -> str:
    """Accept a base URL or a pasted completions/models URL, without duplicating it."""
    value = str(value).strip().rstrip("/")
    parts = urlsplit(value)
    if (parts.scheme not in {"http", "https"} or not parts.hostname
            or parts.username or parts.password or parts.query or parts.fragment
            or any(c.isspace() for c in value)):
        raise ValueError("Base URL 必须是 http(s) 地址，不能包含账号、查询参数或片段")
    try:
        parts.port
    except ValueError as exc:
        raise ValueError("Base URL 端口无效") from exc
    path = parts.path.rstrip("/")
    for suffix in ("/chat/completions", "/models"):
        if path.endswith(suffix):
            path = path[:-len(suffix)]
            break
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def safe_error(error: object, api_key: str = "") -> str:
    text = str(error)
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    text = re.sub(r"(?i)Bearer\s+[^\s\"'<>]+", "Bearer [REDACTED]", text)
    text = re.sub(r"\bsk-[A-Za-z0-9_-]+", "[REDACTED]", text)
    return " ".join(text.split())[:400]


def provider_error(error: Exception, api_key: str = "") -> str:
    """Include useful upstream failure details without ever echoing credentials."""
    if isinstance(error, urllib.error.HTTPError):
        detail = ""
        try:
            body = json.loads(error.read(8192).decode("utf-8", errors="replace"))
            obj = body.get("error", body)
            detail = str(obj.get("message") or obj.get("code") or "") if isinstance(obj, dict) else str(obj)
        except (ValueError, OSError, AttributeError):
            pass
        hints = {401: "检查此 provider 的 API Key", 403: "检查模型权限或 IP 限制",
                 404: "检查 Base URL 与模型名", 429: "检查额度或稍后重试"}
        return safe_error(f"HTTP {error.code}: {detail or error.reason}。{hints.get(error.code, '上游接口请求失败')}", api_key)
    return safe_error(f"{type(error).__name__}: {error}", api_key)


def read_chat_response(response, *, on_delta=None) -> dict:
    """Consume JSON or SSE; partial/error streams must not count as a valid reply."""
    content_type = response.headers.get("Content-Type", "").lower()
    if "text/event-stream" not in content_type:
        body = json.loads(response.read().decode("utf-8"))
        if body.get("error"):
            raise ValueError(str(body["error"]))
        body["_transport"] = "json"
        return body
    usage = None
    chunks: list[str] = []
    completed = False
    dangling = False
    model = ""
    finish_reason = None
    try:
        for raw in response:
            # A cut inside the last UTF-8 code point or data frame is still an EOF.
            dangling = not raw.endswith((b"\n", b"\r"))
            line = raw.decode("utf-8").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                completed = True
                break
            item = json.loads(data)
            if item.get("error"):
                raise ValueError(str(item["error"]))
            if isinstance(item.get("usage"), dict):
                usage = item["usage"]
            model = item.get("model") or model
            for choice in item.get("choices") or []:
                if choice.get("index", 0) != 0:
                    continue
                delta = choice.get("delta") or {}
                if delta.get("refusal") or choice.get("finish_reason") == "content_filter":
                    finish_reason = "content_filter"
                    raise ValueError("模型服务拒绝返回本次内容")
                value = delta.get("content")
                if isinstance(value, str) and value:
                    chunks.append(value)
                    if on_delta is not None:
                        on_delta(value)
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
                    completed = True
    except Exception as exc:
        interrupted = isinstance(exc, (OSError, http.client.IncompleteRead)) or (
            dangling and isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)))
        # A valid terminal choice survives loss of a trailing usage frame.
        if not (completed and interrupted):
            exc.partial_response = bool(chunks)
            if finish_reason == "content_filter":
                exc.truncated = True  # no failover, retries or continuation
                exc.partial_content = ""
            else:
                exc.partial_content = "".join(chunks)
            exc.transport_interrupted = interrupted
            exc.finish_reason = finish_reason
            raise
    if not completed:
        exc = ValueError("流式响应提前断开，未收到完成标记")
        exc.partial_response = bool(chunks)
        exc.partial_content = "".join(chunks)
        exc.transport_interrupted = True
        raise exc
    return {"choices": [{"message": {"content": "".join(chunks)},
                         "finish_reason": finish_reason}],
            "model": model, "usage":usage, "_transport": "sse"}


def discover_models(base_url: str, api_key: str, timeout: int = 8) -> list[str]:
    req = urllib.request.Request(
        normalize_base_url(base_url) + "/models",
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    if body.get("error") or not isinstance(body.get("data"), list):
        raise ValueError("模型列表响应格式无效")
    return sorted({str(m["id"]) for m in body["data"] if isinstance(m, dict) and m.get("id")})


def probe_connection(settings: dict, api_key: str) -> dict:
    """Test one selected model with a single short request and no fallback."""
    from .llm_adapter import OpenAICompatClient

    t0 = time.monotonic()
    result = {"ok": False, "provider": settings.get("provider", ""),
              "endpoint": settings.get("endpoint", ""), "model": settings.get("model", ""),
              "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "check": "chat_completion", "models": [], "models_count": 0}
    try:
        if not api_key:
            raise ValueError("未配置 API Key；请为当前 provider 填写密钥")
        if not str(result["model"]).strip():
            raise ValueError("未配置默认模型")
        # Keep the connection check short without consuming the response budget
        # on reasoning tokens. Normal generation keeps the provider's defaults.
        flash = bool(re.fullmatch(r"deepseek-(?:v4(?:\.1)?-)?flash", str(result["model"]), re.I))
        client = OpenAICompatClient(
            api_key=api_key, base_url=str(result["endpoint"]), model=str(result["model"]),
            temperature=settings.get("temperature") if settings.get("temperature") is not None else 0.7,
            max_retries=1, timeout_s=60 if flash else 30, max_tokens=256, stream=True,
            disable_thinking=flash)
        result["endpoint"] = client.base_url
        reply = client.chat("Reply only OK.", "OK")
        result.update(ok=True, response_received=bool(reply.strip()),
                      reply_is_ok=reply.strip().upper() == 'OK',
                      transport=client.last_transport, returned_model=client.last_model,
                      chat_latency_ms=int((time.monotonic() - t0) * 1000))
        try:
            ids = discover_models(client.base_url, api_key)
            result.update(models=ids, models_count=len(ids))
        except Exception as exc:  # list access is optional, inference is the real test
            result["models_warning"] = provider_error(exc, api_key)
    except Exception as exc:
        result["error"] = provider_error(exc, api_key)
    result["latency_ms"] = int((time.monotonic() - t0) * 1000)
    return result
