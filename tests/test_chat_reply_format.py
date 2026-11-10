"""Offline protocol regressions: no model API, mining or production writes."""
import json
import pytest

from certalpha.chat_reply import FORMAT_ERROR, recover_reply
from certalpha.research_chat import ChatSession


QUESTION = '请帮助我提出一个可证伪的因子研究假设，并说明所需数据与验证方法。'


class Bridge:
    def skills_prompt(self):
        return ''


class Client:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = 0

    def chat(self, *_args):
        self.calls += 1
        item = next(self.replies)
        return json.dumps(item, ensure_ascii=False) if isinstance(item, dict) else item


def session(tmp_path, replies, **kwargs):
    return ChatSession(Client(replies), bridge=Bridge(), notes_dir=str(tmp_path), verbose=False, **kwargs)


def test_reply_latex_and_newline_recovery():
    # Same failure class as the persisted E2EAI reply: unescaped \( and \[.
    raw = r'{"action":"reply","text":"## 假设\n\n变量 \(F_t^o\)\n\[\bar{C}=\frac{a}{b}\]"}'
    out = recover_reply(raw)
    assert out['text'] == '## 假设\n\n变量 \\(F_t^o\\)\n\\[\\bar{C}=\\frac{a}{b}\\]'


def test_valid_text_is_not_double_decoded():
    text = r'代码中的 \n 保持原样；C:\new\test；\(x\)'
    assert recover_reply(json.dumps({'action': 'reply', 'text': text}))['text'] == text


@pytest.mark.parametrize('raw', [
    '{"action":"search_papers","query":"momentum","max":5"}',
    '{"action":"mine_factor","expression":"x"}',
    '{"action":"reply","text":"cut off',
    '{"action":"reply","text":"one","text":"two"}',
    '{"action":"reply","text":"one"}{"action":"reply","text":"two"}',
    '{"action":"reply","text":42}',
])
def test_recovery_never_guesses_tools_or_ambiguous_objects(raw):
    assert recover_reply(raw) is None


def test_malformed_tool_never_becomes_a_reply(tmp_path):
    raw = '{"action":"search_papers","query":"Jegadeesh 1990","max":5"}'
    events = []
    s = session(tmp_path, [raw, raw], on_event=events.append)
    calls = []
    s.tools.search_papers = lambda *a: calls.append(a)
    assert s.send(QUESTION) == FORMAT_ERROR
    assert s.client.calls == 2 and not calls
    assert s.history[-1]['content'] == FORMAT_ERROR
    assert events[-1] == {'type': 'reply', 'text': FORMAT_ERROR}


def test_recovered_reply_still_runs_formula_gate(tmp_path):
    raw = r'{"action":"reply","text":"变量 \(x\)"}'
    events = []
    s = session(tmp_path, [raw], on_event=events.append)
    original = s._exec_once; seen = []
    def record(cmd):
        seen.append(cmd)
        return original(cmd)
    s._exec_once = record
    assert s.send('解释变量') == r'变量 \(x\)'
    assert seen[0]['action'] == 'reply'
    assert events[-1]['type'] == 'reply'


def test_recovery_cannot_bypass_pdf_gate(tmp_path):
    raw = r'{"action":"reply","text":"已读原文 \(x\)"}'
    s = session(tmp_path, [raw, raw])
    assert '未形成论文级结论' in s.send(QUESTION)
    assert s.client.calls == 2


def test_shortcut_cannot_stop_at_search_promise(tmp_path):
    s = session(tmp_path, [
        {'action': 'reply', 'text': '我先搜索文献。'},
        {'action': 'search_papers', 'query': 'reversal'},
        {'action': 'download_paper_pdf', 'source': 1},
        {'action': 'reply', 'text': '接下来提出假设。'},
        {'action': 'reply', 'text': '假设、数据与验证方法齐备', 'contract': {'mechanism': 'test'}},
    ])
    calls = []
    s.tools.search_papers = lambda *a: calls.append(a) or '来源线索'
    s.tools.download_paper_pdf = lambda *a: 'status=verified_local'
    # Isolate orchestration from provenance validation, covered in gate suites.
    s._contract_gate = lambda contract: ''
    assert s.send(QUESTION) == '假设、数据与验证方法齐备'
    assert len(calls) == 1 and s.client.calls == 5


def test_plain_prose_and_repair_success_remain_supported(tmp_path):
    s = session(tmp_path, ['普通解释，无公式。'])
    assert s.send('解释这个词') == '普通解释，无公式。'
    s = session(tmp_path, ['{"action":"reply","text":}', {'action': 'reply', 'text': '修正后的正文'}])
    assert s.send('解释这个词') == '修正后的正文'


def test_finalizer_recovers_reply_only(tmp_path):
    raw = r'{"action":"reply","text":"汇总 \(x\)"}'
    s = session(tmp_path, [{'action': 'search_papers', 'query': 'one'}, raw], max_turns=1)
    s.tools.search_papers = lambda *a: '线索'
    assert s.send('检索资料') == r'汇总 \(x\)'


def test_hypothesis_search_guides_download_without_claiming_verification(tmp_path):
    s = session(tmp_path, [])
    s._turn_hypothesis_requested = True
    s.tools.sources = [{'n': 1, 'id': 'paper', 'title': 'Paper', 'url': 'https://example.test/paper'}]
    s.tools.search_papers = lambda *args: '相关论文线索'
    out = s._exec_once({'action': 'search_papers', 'query': 'reversal'})
    assert '下一步调用 download_paper_pdf' in out
    assert not s._turn_pdf_requirement_satisfied


def test_formula_repair_identifies_the_actual_rejected_candidate(tmp_path):
    s = session(tmp_path, [])
    broken = 'factor = rank(close)'
    out = s._exec_once({'action': 'reply', 'text': '研究草稿',
                        'contract': {'expression': broken, 'observable_fields': ['close']}})
    assert broken in out
    assert '单个可执行 DSL 表达式' in out
    assert not out.startswith('__REPLY__')
    assert '未通过校验' in s._exec_once({'action': 'reply', 'text': '研究草稿',
                        'contract': {'expression': broken, 'observable_fields': ['close']}})


def test_unapproved_effect_is_blocked_but_hypothesis_can_still_be_answered(tmp_path):
    from certalpha.chat_workflow import WorkflowError
    class Workflow:
        def execute(self, *args, **kwargs):
            raise WorkflowError('执行未获当前计划批准')
    s = session(tmp_path, [])
    s.workflow = Workflow()
    s._turn_hypothesis_requested = True
    s.tools.mine_factor = lambda *a, **kw: pytest.fail('Must not execute')
    out = s._exec_once({'action': 'mine_factor'})
    assert '直接 reply' in out and not out.startswith('__REPLY__')
    # Only one recovery turn; repeated unapproved requests still terminate.
    assert s._exec_once({'action': 'mine_factor'}).startswith('__REPLY__[工作流已阻止]')
