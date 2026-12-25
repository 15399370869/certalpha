# -*- coding: utf-8 -*-
"""LLM 失败码表（移植自 deepseek-harness 的 LLM_FAILURE_CODES 语义）。

每个失败都归入一个稳定代码：界面、重试策略和审计都用同一套词表，
不再靠中文串或 HTTP 状态码各自判断。
"""
from __future__ import annotations

# 代码 -> (中文说明, 是否允许自动重试)
ERROR_CODES: dict[str, tuple[str, bool]] = {
    'AUTH': ('鉴权失败（key 无效或无权限）', False),
    'QUOTA': ('账户额度或余额不足', False),
    'NOT_FOUND': ('模型或接口不存在', False),
    'CONTEXT_WINDOW_EXCEEDED': ('请求超出上下文窗口', False),
    'CONTENT_REFUSED': ('内容被上游安全策略拒绝', False),
    'PERMANENT': ('不可重试的请求错误', False),
    'RATE_LIMIT': ('上游限流', True),
    'SERVER': ('上游服务错误', True),
    'TIMEOUT': ('请求超时', True),
    'TRANSPORT': ('连接中断或传输失败', True),
    'EMPTY_RESPONSE': ('上游返回空响应', True),
    'TRUNCATED': ('输出被额度或过滤截断', False),
    'PARTIAL': ('仅取得部分响应', False),
    'UNKNOWN': ('未归类的失败', False),
    'CHAIN_FAILED': ('模型链全部失败', False),
}

RETRYABLE = frozenset(code for code, (_, retry) in ERROR_CODES.items() if retry)

# Message fragments that identify a failure class even without a status code.
_CONTEXT_MARKERS = ('context length', 'context_length_exceeded', 'maximum context',
                    'too many tokens', 'reduce the length', '超出上下文',
                    '上下文窗口', '上下文长度')
_QUOTA_MARKERS = ('quota', 'insufficient_quota', '余额不足', '额度不足', '账户余额')
_REFUSAL_MARKERS = ('content_filter', 'content policy', 'safety system',
                    '内容审核', '安全策略')
_AUTH_MARKERS = ('invalid api key', 'incorrect api key', 'unauthorized',
                 'authentication', '鉴权', '无效的令牌')
_TRANSPORT_MARKERS = ('connection', 'reset', 'abort', 'incomplete', 'eof',
                      'broken pipe', '10054', '10060', '10061', '10065', '断开')


def classify(error) -> str:
    """把一个模型请求异常归入稳定失败码。"""
    if getattr(error, 'finish_reason', None) == 'content_filter':
        return 'CONTENT_REFUSED'
    if getattr(error, 'truncated', False):
        return 'TRUNCATED'
    if getattr(error, 'partial_response', False):
        return 'PARTIAL'
    if getattr(error, 'empty_response', False):
        return 'EMPTY_RESPONSE'

    status = getattr(error, 'http_status', None)
    if not isinstance(status, int):
        status = getattr(error, 'code', None)
    if not isinstance(status, int):
        status = getattr(error, 'response_http_status', None)

    text = str(error)
    lowered = text.lower()

    if isinstance(status, int):
        if status in (401, 403):
            return 'QUOTA' if any(m in lowered for m in _QUOTA_MARKERS) else 'AUTH'
        if status == 402:
            return 'QUOTA'
        if status == 404:
            return 'NOT_FOUND'
        if status in (408, 425):
            return 'TIMEOUT'
        if status == 413:
            return 'CONTEXT_WINDOW_EXCEEDED'
        if status == 429:
            return 'RATE_LIMIT'
        if 500 <= status < 600:
            return 'SERVER'

    if isinstance(error, TimeoutError):
        return 'TIMEOUT'
    if type(error).__name__ in ('RemoteDisconnected', 'IncompleteRead',
                                'ConnectionResetError', 'ConnectionAbortedError',
                                'URLError', 'BrokenPipeError'):
        return 'TRANSPORT'

    if '未返回可读回复' in text or 'empty response' in lowered:
        return 'EMPTY_RESPONSE'
    if any(m in lowered for m in _CONTEXT_MARKERS):
        return 'CONTEXT_WINDOW_EXCEEDED'
    if any(m in lowered for m in _QUOTA_MARKERS) or '余额不足' in text:
        return 'QUOTA'
    if any(m in lowered for m in _REFUSAL_MARKERS):
        return 'CONTENT_REFUSED'
    if any(m in lowered for m in _AUTH_MARKERS):
        return 'AUTH'
    if 'timeout' in lowered or 'timed out' in lowered or '超时' in text:
        return 'TIMEOUT'
    if '429' in lowered or 'rate' in lowered or '限流' in text:
        return 'RATE_LIMIT'
    if any(m in lowered for m in _TRANSPORT_MARKERS):
        return 'TRANSPORT'
    if isinstance(status, int) and 400 <= status < 500:
        return 'PERMANENT'
    return 'UNKNOWN'


def describe(code: str) -> str:
    """中文说明；未知代码原样返回，不编造含义。"""
    return ERROR_CODES.get(code, (f'未知失败码 {code}', False))[0]


def is_retryable(code: str) -> bool:
    return code in RETRYABLE
