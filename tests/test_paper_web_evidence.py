"""论文门禁放宽后：全文网页可算可读原文，摘要页仍不算，且证据仅限本轮。"""
import json

from certalpha import research_chat as rc
from certalpha.research_chat import ChatSession


class Bridge:
    def skills_prompt(self):
        return ''


class Client:
    def __init__(self, commands):
        self.commands = list(commands)
        self.prompts = []

    def chat(self, system, prompt):
        self.prompts.append(prompt)
        return json.dumps(self.commands.pop(0), ensure_ascii=False)


def session(tmp_path, commands):
    s = ChatSession(Client(commands), bridge=Bridge(), notes_dir=str(tmp_path), verbose=False)
    s.tools.search_papers = lambda *a, **k: '[检索结果 1] 某论文 | https://arxiv.org/abs/2401.01234'
    return s


FULLTEXT = '正文 ' * 2000          # 6000 字符，达到可读全文标准
ABSTRACT = '摘要 ' * 200           # 600 字符，仅摘要页


def test_fulltext_page_satisfies_paper_gate(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(rc, 'fetch_url_text', lambda url, timeout=20: seen.append(url) or FULLTEXT)
    s = session(tmp_path, [
        {'action': 'search_papers', 'query': 'momentum'},
        {'action': 'fetch_url', 'url': 'https://arxiv.org/html/2401.01234v1'},
        {'action': 'reply', 'text': '论文正文报告了 12-1 动量构造，样本区间 2000-2023，结论限于美股。'},
    ])
    out = s.send('帮我读一下这篇论文的方法')
    assert seen == ['https://arxiv.org/html/2401.01234v1']
    assert s._turn_pdf_requirement_satisfied
    assert '论文原文门禁' not in out
    assert '12-1 动量' in out


def test_abstract_page_still_blocks_paper_conclusion(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, 'fetch_url_text', lambda url, timeout=20: ABSTRACT)
    s = session(tmp_path, [
        {'action': 'search_papers', 'query': 'momentum'},
        {'action': 'fetch_url', 'url': 'https://arxiv.org/abs/2401.01234'},
        {'action': 'reply', 'text': '该文提出了动量因子。'},
        {'action': 'reply', 'text': '该文提出了动量因子。'},
    ])
    out = s.send('帮我读一下这篇论文的方法')
    assert not s._turn_pdf_requirement_satisfied
    assert '该文提出了动量因子。' not in out
    assert '可读' in out or '门禁' in out


def test_previous_turn_web_text_does_not_unlock_new_turn(tmp_path):
    s = session(tmp_path, [])
    t = s.tools
    n = t._register_source('https://arxiv.org/html/old', 'https://arxiv.org/html/old', 'old')
    row = next(x for x in t.sources if x['n'] == n)
    row.update(web_text_chars=9000, paper_like=True,
               web_epoch=int(getattr(t, '_paper_epoch', 0)))
    assert t.has_readable_paper_text()
    t.begin_paper_turn('论文', fresh=True)
    assert not t.has_readable_paper_text()
