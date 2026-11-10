import json

import pytest

from certalpha.llm_adapter import OpenAICompatClient
from certalpha.task_llm import client


@pytest.mark.parametrize('structured', [False, True])
def test_json_mode_is_explicit_and_preserves_model(monkeypatch, tmp_path, structured):
    requests = []

    def transport(self, payload, tid):
        requests.append(json.loads(payload))
        return {'model': 'fixed', 'choices': [{'message': {
            'content': '{"action":"reply","text":"ok"}'}, 'finish_reason': 'stop'}]}

    monkeypatch.setattr(OpenAICompatClient, '_call_racing', transport)
    options = {'response_format': {'type': 'json_object'}, 'max_tokens': 8192} if structured else {}
    c = client({'provider': 'test', 'endpoint': 'https://example.test/v1',
                'model': 'fixed', 'api_key': 'test-key'}, 'research_chat',
               audit_dir=tmp_path, **options)
    assert json.loads(c.chat('Return JSON.', 'hello'))['text'] == 'ok'
    assert requests[0]['model'] == 'fixed'
    if structured:
        assert requests[0]['response_format'] == {'type': 'json_object'}
        assert requests[0]['max_tokens'] == 8192
    else:
        assert 'response_format' not in requests[0]
