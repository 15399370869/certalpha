# -*- coding: utf-8 -*-
"""大结果落盘与循环提醒（移植自 harness spill-policy / repeat-tool-reminder）。"""
from pathlib import Path

from certalpha import research_chat as rc
from certalpha.output_spill import spill_if_large
from certalpha.research_chat import ChatSession


class Bridge:
    def skills_prompt(self):
        return ''


class Client:
    def chat(self, system, prompt):
        return '{}'


def session(tmp_path):
    return ChatSession(Client(), bridge=Bridge(), notes_dir=str(tmp_path), verbose=False)


def test_large_output_is_spilled_with_recovery_path(tmp_path):
    text = 'HEAD' + 'A' * 8000 + 'MIDDLE' + 'B' * 8000
    out = spill_if_large(text, 'fetch_url', root=tmp_path)
    assert '完整结果已保存' in out and 'read_project_source' in out
    rel = out.split('完整结果已保存：')[1].split('（')[0]
    assert (tmp_path / rel).read_text(encoding='utf-8') == text
    assert len(out) < len(text)


def test_small_output_is_untouched(tmp_path):
    assert spill_if_large('short', 'fetch_url', root=tmp_path) == 'short'


def test_spill_write_failure_keeps_original(tmp_path):
    blocked = tmp_path / 'blocked'
    blocked.write_text('x', encoding='utf-8')
    text = 'A' * 20000
    assert spill_if_large(text, 'fetch_url', root=blocked) == text


def test_exec_spills_large_tool_output(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(rc, 'spill_if_large',
                        lambda text, action, **kw: seen.append((action, len(text))) or 'SPILLED')
    s = session(tmp_path)
    s._exec_once = lambda cmd: 'X' * 20000
    assert s._exec({'action': 'fetch_url', 'url': 'https://example.org/a'}) == 'SPILLED'
    assert seen and seen[0][1] == 20000


def test_repeat_reminder_at_3_5_8(tmp_path):
    s = session(tmp_path)
    s._exec_once = lambda cmd: '观察结果'
    cmd = {'action': 'fetch_url', 'url': 'https://example.org/a'}
    outs = [s._exec(dict(cmd)) for _ in range(8)]
    assert '[循环提醒 3/8]' not in ''.join(outs[:2])
    assert '[循环提醒 3/8]' in outs[2]
    assert '[循环提醒 5/8]' in outs[4]
    assert '[循环提醒 8/8]' in outs[7]
    assert '[循环提醒 8/8]' not in outs[5]


def test_repeat_count_resets_when_call_changes(tmp_path):
    s = session(tmp_path)
    s._exec_once = lambda cmd: '观察结果'
    for url in ('https://example.org/a', 'https://example.org/b',
                'https://example.org/a', 'https://example.org/a'):
        out = s._exec({'action': 'fetch_url', 'url': url})
    assert '[循环提醒' not in out
