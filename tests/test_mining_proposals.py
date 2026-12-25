import json
import pytest
from certalpha.llm_adapter import OpenAICompatClient
from certalpha.mining_proposals import request, parse, validate


def item(s):
    return dict(expression=s, direction=1, hypothesis='test')


@pytest.mark.parametrize('s', ['downside(1)', 'downside(20.0)', 'downside(True)',
                               'downside(20,5)', 'x(30)', 'downside(20)+1', 'downside(20)#', ''])
def test_contract(s):
    with pytest.raises(ValueError):
        validate('downside', item(s))


def test_slots():
    good = item('downside(20)')
    rows = parse('downside', dict(text=json.dumps(dict(factors=[
        good, item('downside( 20 )'), dict(good, direction=True)]))))
    assert rows == [good, {'error':'duplicate'}, {'error':'direction'}]
    assert parse('downside',dict(text='{')) == [{'error':'parse'}]*3
    assert parse('downside',dict(error='timeout')) == [{'error':'timeout'}]*3


def test_replay(tmp_path):
    c = OpenAICompatClient(api_key='example-not-a-key', model='test', max_retries=1)
    calls = []
    def chat(*args):
        calls.append(1)
        if len(calls)==1:
            e = RuntimeError('private')
            e.http_status = 429
            raise e
        return '{"factors":[]}'
    c.chat = chat
    first = request(tmp_path,'downside',c,1,lambda _:None)
    assert first == request(tmp_path,'downside',c,1,lambda _:None)
    assert len(calls)==2 and first['attempt']==2
    assert not any('private' in f.read_text(encoding='utf8') for f in tmp_path.iterdir())
    c.model='changed'
    with pytest.raises(ValueError):
        request(tmp_path,'downside',c,1)


@pytest.mark.parametrize('kind', ['timeout','incomplete'])
def test_transport(tmp_path,kind):
    c = OpenAICompatClient(api_key='example-not-a-key', model='test', max_retries=1)
    def call(*args):
        if kind=='timeout':
            raise TimeoutError('secret')
        return dict(choices=[{'finish_reason':'length'}])
    c._call_racing = call
    result = request(tmp_path,'downside',c,1)
    assert result['error']==kind and 'secret' not in str(result)
    (tmp_path/'residual-2-1.start').touch()
    with pytest.raises(ValueError):
        request(tmp_path,'residual',c,2)
