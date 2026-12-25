# -*- coding: utf-8 -*-
"""LLM 失败码表（移植自 harness 的 LLM_FAILURE_CODES）。"""
import urllib.error

from certalpha.llm_errors import RETRYABLE, classify, describe, is_retryable


def _http(status):
    return urllib.error.HTTPError('http://x', status, 'boom', {}, None)


def test_status_codes_map_to_stable_codes():
    assert classify(_http(401)) == 'AUTH'
    assert classify(_http(404)) == 'NOT_FOUND'
    assert classify(_http(413)) == 'CONTEXT_WINDOW_EXCEEDED'
    assert classify(_http(429)) == 'RATE_LIMIT'
    assert classify(_http(500)) == 'SERVER'
    assert classify(_http(503)) == 'SERVER'


def test_exception_types_map_to_codes():
    assert classify(TimeoutError('timed out')) == 'TIMEOUT'
    assert classify(ConnectionResetError('reset')) == 'TRANSPORT'
    assert classify(urllib.error.URLError('connection refused')) == 'TRANSPORT'


def test_message_markers_map_to_codes():
    assert classify(RuntimeError('maximum context length exceeded')) == 'CONTEXT_WINDOW_EXCEEDED'
    assert classify(RuntimeError('insufficient_quota: 余额不足')) == 'QUOTA'
    assert classify(RuntimeError('content_filter triggered')) == 'CONTENT_REFUSED'
    assert classify(RuntimeError('Invalid API key')) == 'AUTH'


def test_empty_and_truncated_flags_win():
    empty = ValueError('模型未返回可读回复')
    empty.empty_response = True
    assert classify(empty) == 'EMPTY_RESPONSE'
    cut = ValueError('模型回复未完整结束')
    cut.truncated = True
    assert classify(cut) == 'TRUNCATED'
    refused = ValueError('模型回复未完整结束')
    refused.truncated = True
    refused.finish_reason = 'content_filter'
    assert classify(refused) == 'CONTENT_REFUSED'


def test_retryable_set_matches_harness_policy():
    assert RETRYABLE == {'TIMEOUT', 'TRANSPORT', 'SERVER', 'RATE_LIMIT', 'EMPTY_RESPONSE'}
    assert is_retryable('SERVER') and not is_retryable('AUTH')
    assert '鉴权' in describe('AUTH')
