"""Mechanism vs. formula regressions. Scripted chat, synthetic panels, no trials."""
import json
from types import SimpleNamespace

import pytest
from certalpha.intent_probe import require_factor
from certalpha.research_chat import ChatSession


VOL = 'rank(-ts_std(close/delay(close,1)-1, 20))'
VALUE = 'rank(1/pb)'
TASK = '剔除市值最低30%后检验账面市值比效应，给出因子表达式'


def session(tmp_path, *responses):
    prompts = []
    def chat(system, prompt):
        prompts.append(prompt)
        return json.dumps(dict(action='reply', **responses[len(prompts)-1]), ensure_ascii=False)
    s = ChatSession(SimpleNamespace(chat=chat), bridge=SimpleNamespace(skills_prompt=lambda: ''),
                    notes_dir=str(tmp_path), verbose=False)
    return s, prompts


@pytest.mark.parametrize('goal,field', [
    (TASK, 'pb'), ('小市值因子', 'total_mv'), ('经市值调整后的20日低波动因子', 'total_mv'),
    ('用20日低波动代理壳价值污染', '壳价值'),
])
def test_wrong_factor_cannot_choose_its_own_fields(goal, field):
    with pytest.raises(ValueError, match=field):
        require_factor(dict(research_intent=goal, expression=VOL, observable_fields=['close']))


@pytest.mark.parametrize('goal,expr', [
    (TASK, VALUE), ('高账面市值比优先', 'rank(-pb)'), ('小市值优先', 'rank(-total_mv)'),
    ('剔除市值底部30%后检验20日低波动', VOL), ('20日低波动', VOL),
])
def test_legitimate_signal(goal, expr):
    assert require_factor(dict(research_intent=goal, expression=expr))['allowed']


@pytest.mark.parametrize('goal,expr', [
    ('小市值优先', 'rank(total_mv)'), ('高账面市值比优先', 'rank(pb)'),
    ('高账面市值比优先', 'rank(close+0*pb)'),
])
def test_order_not_just_token_presence(goal, expr):
    with pytest.raises(ValueError):
        require_factor(dict(research_intent=goal, expression=expr))


def test_contract_cannot_relabel_an_unadjusted_signal(tmp_path):
    bad = dict(text='候选 `'+VOL+'`', contract=dict(expression=VOL, observable_fields=['close'],
               mechanism='壳价值污染驱动的规模效应失真',
               falsifiable_hypothesis='经市值调整后的日频价格波动率与未来收益负相关'))
    s, calls = session(tmp_path, bad, bad)
    out = s.send('给出候选')
    assert len(calls)==2 and '未通过校验' in out and VOL not in out
    assert 'total_mv' in calls[1] and 'pb' in calls[1]


def test_correct_on_second_reply(tmp_path):
    s, calls = session(tmp_path, dict(text='候选 `'+VOL+'`'), dict(text='候选 `'+VALUE+'`'))
    out = s.send('请根据账面市值比给出因子表达式')
    assert len(calls)==2 and VALUE in out and VOL not in out
    assert VOL not in calls[0] and 'total_mv' in calls[0] and 'pb' in calls[0]


def test_review_is_not_an_instruction_to_generate(tmp_path):
    s, calls = session(tmp_path, dict(text='没有使用账面市值比：`'+VOL+'`'))
    assert VOL in s.send('请审读这个账面市值比公式的问题')
    assert len(calls)==1


def test_missing_source_fields_no_substitution(tmp_path):
    bad = dict(text='候选 `'+VALUE+'`')
    s, calls = session(tmp_path, bad, bad)
    out = s.send('用 CSMAR 生成账面市值比因子表达式')
    assert 'pb' in out and VALUE not in out and 'csmar' in out.lower() and len(calls)==2


def test_generic_request_with_wrong_visible_claim(tmp_path):
    bad = dict(text='经市值调整后的日频价格波动率\n`'+VOL+'`')
    s, calls = session(tmp_path, bad, bad)
    assert '未通过校验' in s.send('给出候选') and len(calls)==2


def test_visible_formula_must_match_contract(tmp_path):
    bad = dict(text='4. 因子表达式\n```text\n'+VOL+'\n```',
               contract=dict(expression=VALUE, observable_fields=['pb']))
    s, calls = session(tmp_path, bad, bad)
    assert '未通过校验' in s.send(TASK) and len(calls)==2


def test_declared_but_cancelled_input():
    from certalpha.formula_validation import validate_formula
    with pytest.raises(ValueError, match='pb'):
        validate_formula('rank(close+pb-pb+0*volume+(amount-amount))',
                         required_fields=['close','pb','volume','amount'])


def test_source_guard_on_read_only_tool(tmp_path):
    s, _ = session(tmp_path)
    s.tools.research_intent = '使用 CSMAR 的账面市值比'
    for expr in [VALUE, 'rank(bps/close)']:
        result = s._exec_once(dict(action='validate_formula', expression=expr, data_source='static'))
        assert '失败' in result and 'pb' in result


def test_filter_is_not_a_score_input(tmp_path):
    s, _ = session(tmp_path)
    s.tools.research_intent = TASK
    out = s._exec_once(dict(action='validate_formula', expression=VALUE, observable_fields=['pb']))
    assert json.loads(out)['fields'] == ['pb']


def test_review_quoting_request_does_not_trigger_generation(tmp_path):
    s, calls = session(tmp_path, dict(text='该式仅为低波动 `'+VOL+'`'))
    out = s.send('审读“请生成账面市值比因子表达式”这个要求下的错误回答')
    assert VOL in out and len(calls)==1


def test_unavailable_combination_and_no_silent_source_switch():
    with pytest.raises(ValueError, match='单一数据源'):
        require_factor(dict(expression='rank(equity_parent/total_mv)',research_intent=TASK))


def test_legitimate_control_without_adjustment():
    goal = '剔除市值最低30%后，给出未经市值调整的20日低波动因子'
    assert require_factor(dict(expression=VOL, research_intent=goal))['allowed']


def test_same_value_signal_recomputed_in_filtered_universe():
    import pandas as pd
    from certalpha.orchestrator import compile_expression
    mv = pd.DataFrame([range(1, 11)])
    pb = pd.DataFrame([[.25, 1., 3., 4., .5, 2., 1., 1., 1., 5.]])
    panel = pd.concat(dict(close=mv+10, pb=pb, total_mv=mv, universe_member=mv.gt(0)),axis=1)
    score = compile_expression(SimpleNamespace(expression=VALUE), panel)
    assert score(panel).iloc[0].idxmax() == 0
    panel['universe_member'] = mv.rank(axis=1, pct=True).gt(.3)
    filtered = score(panel).iloc[0]
    assert filtered.count() == 7 and filtered.idxmax() == 4 and filtered.max() == 7
    assert filtered[6] == filtered[7] == filtered[8] == 5
