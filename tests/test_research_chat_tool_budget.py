"""Bounded research tool orchestration; no network, model API or real mining."""
import json
from certalpha.research_chat import ChatSession


class Bridge:
    def skills_prompt(self):
        return ''


class Client:
    def __init__(self, commands):
        self.commands = iter(commands)
        self.prompts = []

    def chat(self, system, prompt):
        self.prompts.append(prompt)
        item = next(self.commands)
        return json.dumps(item, ensure_ascii=False)


def session(tmp_path, commands, **kwargs):
    s = ChatSession(Client(commands), bridge=Bridge(), notes_dir=str(tmp_path), verbose=False, **kwargs)
    s.tools.search_papers = lambda *args: '已找到来源'
    return s


def test_duplicate_search_executes_once_and_then_finishes(tmp_path):
    cmd = {'action': 'search_papers', 'query': 'A股 momentum'}
    events = []; calls = []
    s = session(tmp_path, [cmd, dict(cmd, max='5'), cmd,
                         {'action': 'reply', 'text': '已有检索结果，尚未核验原文。'}], on_event=events.append)
    s.tools.search_papers = lambda *args: calls.append(args) or '检索观察'
    out = s.send('检索A股动量资料')
    assert len(calls) == 1
    assert len(s.client.prompts) == 4
    assert '已有检索结果' in out
    assert len([e for e in events if e.get('cached')]) == 2
    # 新策略：第三次完全相同调用只给建议性提醒，是否收口由模型自己决定。
    assert '[循环提醒 3/8]' in s.client.prompts[3]


def test_paper_loop_without_pdf_stops_honestly(tmp_path):
    cmd = {'action': 'search_papers', 'query': 'A股'}
    s = session(tmp_path, [cmd] * 8)
    out = s.send('寻找关于a股的论文，提出经济假设，给出因子')
    # 3/5/8 只提醒；第 8 次重复才强制收口，所以模型拿到 8 次调用机会。
    assert len(s.client.prompts) == 8
    assert '尚未完成原文核验' in out
    assert '重复' in out


def test_new_page_offsets_are_not_duplicates(tmp_path):
    cmds = [{'action': 'read_paper_section', 'source': 1, 'page_number': 1, 'offset': o}
            for o in (0, 100, 200)]
    s = session(tmp_path, cmds + [{'action': 'reply', 'text': '完成三个分段读取'}])
    calls = []; original = s._exec_once
    def stub(cmd):
        if cmd['action'] == 'read_paper_section':
            calls.append(cmd['offset']); return '正文'
        return original(cmd)
    s._exec_once = stub
    assert '三个分段' in s.send('读取已取得的材料')
    assert calls == [0, 100, 200]


def test_eight_rounds_reserve_tool_free_summary(tmp_path):
    cmds = [{'action': 'search_papers', 'query': str(i)} for i in range(8)]
    s = session(tmp_path, cmds + [{'action': 'reply', 'text': '阶段汇总已保存于本次回复'}], max_turns=8)
    out = s.send('检索资料')
    assert len(s.client.prompts) == 9
    assert out == '阶段汇总已保存于本次回复'


def test_finalizer_cannot_execute_another_tool(tmp_path):
    cmd = {'action': 'search_papers', 'query': 'one'}
    s = session(tmp_path, [cmd, {'action': 'mine_factor', 'name': 'fake'}], max_turns=1)
    calls = []; s.tools.mine_factor = lambda *a, **k: calls.append(True)
    out = s.send('查资料')
    assert not calls and '尚未形成完整研究结论' in out


def test_cache_resets_between_user_turns(tmp_path):
    cmd = {'action': 'search_papers', 'query': 'same'}
    s = session(tmp_path, [cmd, {'action': 'reply', 'text': '一'}, cmd, {'action': 'reply', 'text': '二'}])
    calls = []; s.tools.search_papers = lambda *a: calls.append(a) or 'result'
    s.send('第一轮'); s.send('第二轮')
    assert len(calls) == 2


def test_paper_can_read_more_than_eight_segments(tmp_path):
    commands = [{'action': 'read_paper_section', 'source': 1, 'page_number': n} for n in range(1, 11)]
    s = session(tmp_path, commands + [{'action': 'reply', 'text': '分段阅读完成'}])
    original = s._exec_once
    def stub(cmd):
        if cmd['action'] == 'read_paper_section':
            s._turn_pdf_requirement_satisfied = True
            return '正文观察'
        return original(cmd)
    s._exec_once = stub
    assert s.send('精读论文') == '分段阅读完成'
    assert len(s.client.prompts) == 11


def test_failed_download_does_not_forget_previous_verified_pdf(tmp_path):
    s = session(tmp_path, [])
    s.tools.download_paper_pdf = lambda source: 'status=verified_local' if source == 1 else '下载失败'
    s._exec({'action': 'download_paper_pdf', 'source': 1})
    s._exec({'action': 'download_paper_pdf', 'source': 2})
    assert s._turn_pdf_requirement_satisfied


def test_finalizer_failure_returns_material_progress(tmp_path):
    s = session(tmp_path, [{'action': 'list_skills'}], max_turns=1)
    s.tools.bridge.list_skills = lambda: []
    out = s.send('检查可用工具')
    assert '本轮研究已暂停' in out
    assert '工具往返达上限' not in out


def test_cancel_before_finalize_does_not_make_a_model_call(tmp_path):
    s = session(tmp_path, [], cancel_check=lambda: True)
    out = s.send('继续')
    assert '已中断' in out and not s.client.prompts


def test_explicit_budget_is_not_expanded_for_papers(tmp_path):
    s = session(tmp_path, [{'action': 'search_papers', 'query': 'A股'}], max_turns=1)
    assert '尚未完成原文核验' in s.send('寻找A股论文')
    assert len(s.client.prompts) == 1


def test_failed_tool_is_not_executed_twice_or_shown_as_success(tmp_path):
    events = []; s = session(tmp_path, [], on_event=events.append)
    def fail(*args):
        raise ValueError('source unavailable')
    s.tools.search_papers = fail
    cmd = {'action': 'search_papers', 'query': 'A股'}
    s._exec(cmd); s._exec(cmd)
    assert events[-1]['cached'] and events[-1]['ok'] is False
