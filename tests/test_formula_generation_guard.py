"""Real incident regression, static only: no paid LLM, data or evaluation access."""
import json
import pytest
from certalpha.formula_validation import validate_formula, ARITIES
from certalpha.orchestrator import _validate_expression_ast, _OPERATOR_FUNCS
from certalpha.export_jq import translate_expression
from certalpha.research_chat import ChatSession, _Tools

BAD = 'rank(-ts_mean(delay(close, 1), 1) / delay(close, 1) - 1, 20)'
CONSTANT = 'rank(-ts_mean(delay(close, 1), 1) / delay(close, 1) - 1)'
GOOD = 'rank(close / delay(close, 20) - 1)'


@pytest.mark.parametrize('expression,reason', [
    (BAD, '参数个数'), (CONSTANT, '常数'),
    ('rank(ts_mean(delay(close,1),1)/delay(close,1)-1)', '常数'),
    ('rank(close-close)', '常数'), ('rank(0*close)', '常数'),
    ('rank(close/(volume-volume))', '除零'),
    ('rank(close,20)', '参数个数'), ('ts_rank(close)', '参数个数'),
    ('corr(close,volume)', '参数个数'), ('rank(close, window=20)', '参数'),
    ('delay(close,-1)', '前视'), ('ts_mean(close,1.5)', '整数'),
    ('ts_rank(close,1)', '常数'), ('ts_std(close,1)', '单点'),
    ('corr(close,volume,1)', '单点'), ('rank(1e309)', '非有限'),
    ('__import__("os")', '禁用'), ('close.shift(-1)', '禁用'),
])
def test_invalid_formula_fails_early(expression, reason):
    with pytest.raises(ValueError, match=reason):
        validate_formula(expression)


@pytest.mark.parametrize('expression', [GOOD, 'ts_rank(close,20)', 'ts_mean(close,1)',
    'rank(ts_mean(close,20)/delay(close,20)-1)', 'rank(-ts_delta(close,21))',
    'rank((close-close)+volume)', 'slp(close)', 'slp(close,0.8)'])
def test_nonconstant_or_optional_signature_preserved(expression):
    assert validate_formula(expression)['ok']


def test_signatures_cover_live_dsl():
    assert set(ARITIES) == _OPERATOR_FUNCS
    with pytest.raises(ValueError, match='参数个数'):
        _validate_expression_ast(BAD)


def test_field_binding_does_not_certify_mechanism():
    with pytest.raises(ValueError, match='未引用'):
        validate_formula(GOOD, required_fields=['close', 'total_mv'])
    result = validate_formula(GOOD, required_fields=['close'])
    assert result['economic_validation'] == 'NOT_PROVEN'
    assert result['data_availability'] == 'NOT_CHECKED'


def test_export_rejects_both_incident_forms():
    for expression in (BAD, CONSTANT):
        with pytest.raises(ValueError):
            translate_expression(expression)
    assert 'rank(axis=1)' in translate_expression(GOOD)


class Bridge:
    def skills_prompt(self):
        return ''


class Client:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = 0

    def chat(self, *args):
        self.calls += 1
        return next(self.responses)


def make_session(tmp_path, texts):
    return ChatSession(Client(texts), bridge=Bridge(), notes_dir=str(tmp_path), verbose=False)


def reply(text):
    return json.dumps({'action': 'reply', 'text': text})


def test_reply_repairs_once_then_blocks_constant(tmp_path):
    session = make_session(tmp_path, [reply('公式：`'+BAD+'`'), reply('公式：`'+CONSTANT+'`')])
    result = session.send('给出候选')
    assert '未通过校验' in result and '常数' in result
    assert BAD not in result and CONSTANT not in result
    assert session.client.calls == 2


def test_reply_can_repair_with_a_different_hypothesis_draft(tmp_path):
    session = make_session(tmp_path, [reply('公式：`'+BAD+'`'),
        reply('原假设无法实现。以下是另一个待检验的动量候选：`'+GOOD+'`')])
    assert GOOD in session.send('给出候选')
    assert session.client.calls == 2


def test_plain_text_fallback_is_also_guarded(tmp_path):
    session = make_session(tmp_path, ['公式：`'+BAD+'`', '公式：`'+BAD+'`'])
    assert '未通过校验' in session.send('给出候选')


def test_explaining_an_invalid_quoted_formula_keeps_the_review(tmp_path):
    session = make_session(tmp_path, [reply('这个公式用错了参数：`'+BAD+'`')])
    result = session.send('请解释为什么这个公式无效')
    assert BAD in result and '未通过静态校验' in result
    assert session.client.calls == 1


def test_repair_cannot_start_a_real_run(tmp_path):
    session = make_session(tmp_path, [reply('公式：`'+BAD+'`'),
        json.dumps({'action': 'gen_strategy_code', 'expression': GOOD, 'name': 'test'})])
    session.tools.gen_strategy_code = lambda *a, **k: pytest.fail('unexpected export')
    assert '已阻止自动挖掘或生成代码' in session.send('给出候选')


def test_contract_is_checked_even_without_visible_formula(tmp_path):
    cmd = {'action': 'reply', 'text': '一个候选', 'contract': {
        'expression': GOOD, 'observable_fields': ['total_mv']}}
    session = make_session(tmp_path, [json.dumps(cmd)] * 2)
    assert '未引用' in session.send('给出候选')


def test_missing_observable_mapping_is_not_accepted(tmp_path):
    cmd = {'action': 'reply', 'text': '候选', 'contract': {'expression': GOOD}}
    session = make_session(tmp_path, [json.dumps(cmd)] * 2)
    assert '缺 observable_fields' in session.send('给出候选')


def test_direct_mining_is_blocked_before_data_or_subprocess(tmp_path):
    tools = _Tools(bridge=Bridge(), notes_dir=str(tmp_path))
    assert '[挖掘未执行]' in tools.mine_factor(CONSTANT, name='constant').message


def test_export_failure_is_not_a_success_event(tmp_path):
    session = make_session(tmp_path, [])
    events = []
    session.on_event = events.append
    result = session._exec_once({'action': 'gen_strategy_code', 'expression': BAD, 'save': False})
    assert '代码生成失败' in result
    assert events[-1]['ok'] is False
