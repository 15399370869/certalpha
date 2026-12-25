import json
from types import SimpleNamespace

import pytest

from certalpha import chat_subagents as chat
from certalpha.factor_revision import freeze_revision, check_window


def test_real_worker_repairs_only_requested_window(tmp_path, monkeypatch):
    parent = 'ts_mean(close,20)'
    question = '这里是研究背景。' * 180 + '只把窗口从20改为40，保留方向。'
    monkeypatch.setattr(chat.branch_memory, 'iteration_references',
                        lambda *a: ([], [], {'cutoff':'2020-01-01','cases':[]}))
    messages = [dict(role='assistant', childRole='factor-iteration', text='上一版',
                     costeer={'accepted':True,'expression':parent})]
    turn = chat.bind_factor_turn(messages, {'operation':'revise'}, question)
    current = dict(text=question, role='user', factorTurn=turn)
    current['factorMaterials'] = chat.freeze_materials(tmp_path, tmp_path/'history', messages, current)
    record = chat.replay_materials(current)['record']
    assert record['revision']['goal'] == question
    prompts = []
    outputs = iter(['ts_mean(volume,40)', 'ts_mean(close,60)', 'ts_mean(close,40)'])
    def capture(_system, user):
        prompts.append(json.loads(user))
        return json.dumps({'expression':next(outputs)})
    monkeypatch.setattr(chat.task_llm, 'client', lambda *a, **kw:SimpleNamespace(chat=capture,last_model='local'))
    result = chat.run('factor-iteration',tmp_path,tmp_path/'history','s',question,messages+[current],
                      {'api_key':'local'},lambda:False)
    attempts = result['costeer']['attempts']
    assert result['costeer']['accepted'] and [a['ok'] for a in attempts] == [False,False,True]
    assert '保留字段' in attempts[0]['reason'] and '实际为 60' in attempts[1]['reason']
    assert attempts[-1]['window_edit'] == {'operator':'ts_mean','from':20,'to':40}
    assert '窗口由 20 改为 40' in result['text']
    assert '20 日窗口改为 40 日' in record['proposal_review']['change']
    assert result['text'].index('提案前三问') < result['text'].index('候选表达式')
    assert len(prompts) == 3 and all(p['当前任务']==question and
                                 p['单窗口修订']==record['revision']['window'] for p in prompts)
    assert attempts[0]['reason'] == prompts[1]['开发反馈'][0]['reason']


@pytest.mark.parametrize('request_text', ['只改20日窗口为40日', '仅将窗口由二十日调整为四十日',
                         '把窗口从20改成40，其他不变', '只改窗口，改成40天'])
def test_explicit_window(request_text):
    window = freeze_revision(request_text,'corr(close,volume,20)')['window']
    assert window['from']==20 and window['to']==40
    assert check_window(window,'corr(close,volume,40)')['ok']
    assert not check_window(window,'corr(volume,close,40)')['ok']


def test_general_revision_and_incomplete_requests():
    assert 'window' not in freeze_revision('比较20日窗口后改进因子，允许修改字段。','rank(close)')
    assert freeze_revision('把 ts_mean(close,20) 改为40日','')['window']['parent']=='ts_mean(close,20)'
    with pytest.raises(ValueError,match='原公式'): freeze_revision('只把窗口改为40日','')
    with pytest.raises(ValueError,match='唯一定位'): freeze_revision('只把窗口改为40','ts_mean(close,20)+ts_std(close,20)')
    with pytest.raises(ValueError,match='120,000'): freeze_revision('甲'*120001,'')


def test_named_window_and_scoped_prohibition():
    q = '只把 ts_std 窗口20改为40，不要修改其他字段'
    parent = 'ts_mean(close,20)+ts_std(close,20)'
    chat.bind_factor_turn([], {'operation':'revise'}, q)
    with pytest.raises(ValueError, match='定位'):
        freeze_revision(q, 'ts_mean(close,20)')
    constraint = freeze_revision(q,parent)['window']
    assert check_window(constraint,'ts_mean(close,20)+ts_std(close,40)')['ok']
    assert not check_window(constraint,'ts_mean(close,40)+ts_std(close,20)')['ok']
    with pytest.raises(ValueError):
        chat.bind_factor_turn([], {'operation':'revise'}, '只解释，不要修改公式')
