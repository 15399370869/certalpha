"""Run against a local UI build, temporary chat store and deterministic model."""
import argparse
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import Mock, patch

from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import workspace_server as ws


def check(dist):
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        ws.DIST_DIR = dist.resolve()
        ws.WORKDIR = Path(tmp)
        ws.CHAT_SESSIONS_FILE = Path(tmp) / 'sessions.json'
        chats = ws.Handler.chats = ws.ChatManager()
        sess = chats._session('note-test')
        for role, text in [('user', '两个值怎么理解？'), ('assistant', '先看 RankIC，再看 **RankIC**。')]:
            chats._append_message(sess, dict(role=role, text=text, ts=ws._now_ms()))
        ws.Handler.llm_key = 'local-fixture'
        ws.Handler.llm_settings = dict(provider='local', endpoint='http://127.0.0.1:1/v1',
                                       model='fixture-default', models=['fixture-notes'], has_key=False)
        model = Mock()
        model.chat.side_effect = [RuntimeError('test failure'), '第二处的解释。']
        server = ws.ThreadingHTTPServer(('127.0.0.1', 0), ws.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with patch.object(ws, 'task_client', return_value=model) as factory:
                browser = pw.chromium.launch(channel='chrome')
                page = browser.new_page()
                page.add_init_script("localStorage.setItem('certalpha_chat_sid','note-test')")
                def route_api(route):
                    path = route.request.url.split('/api/workspace/')[-1].split('?')[0]
                    if path in ('chat/note-test','chat/notes','chat-models','chat-sessions'):
                        return route.continue_()
                    route.fulfill(json={})
                page.route('**/api/**', route_api)
                page.goto(f'http://127.0.0.1:{server.server_port}/?page=chat')
                word = page.locator('.answer-body strong').get_by_text('RankIC', exact=True)
                word.wait_for()
                word.scroll_into_view_if_needed()
                word.hover()
                box = word.bounding_box()
                y = box['y'] + box['height'] / 2
                page.mouse.move(box['x'] + 0.3, y)
                page.mouse.down()
                page.mouse.move(box['x'] + box['width'] - 0.3, y, steps=8)
                page.mouse.up()
                assert page.evaluate('getSelection().toString()') == 'RankIC', page.evaluate(
                    '([x,y])=>[getSelection().toString(),document.elementFromPoint(x,y)?.outerHTML.slice(0,240)]',
                    [box['x'] + 4, y])
                page.get_by_role('button', name='向 AI 提问').click()
                question = page.get_by_label('关于选中文字的问题')
                question.fill('为什么看第二处？')
                page.get_by_role('combobox', name='笔记模型').select_option('fixture-notes')
                page.get_by_role('button', name='提问并保存').click()
                expect(page.get_by_role('alert').filter(has_text='生成或保存笔记失败')).to_be_visible()
                expect(question).to_have_value('为什么看第二处？')
                page.get_by_role('button', name='重试', exact=True).click()
                expect(page.get_by_role('dialog')).to_contain_text('第二处的解释。')
                assert model.chat.call_count == 2
                assert [call.args[0]['model'] for call in factory.call_args_list] == ['fixture-notes'] * 2
                page.get_by_role('dialog').get_by_text('关闭').click()
                ws.Handler.chats = ws.ChatManager()
                page.reload()
                word.wait_for()
                highlighted = page.evaluate("""() => Array.from(CSS.highlights.get('chat-note') || [])
                    .map(range => [range.toString(), !!range.startContainer.parentElement.closest('strong')])""")
                assert highlighted == [['RankIC', True]], highlighted
                word.click()
                expect(page.get_by_role('dialog')).to_contain_text('第二处的解释。')
                assert len(ws.Handler.chats.sessions['note-test']['messages']) == 2
                print('PASS: drag second occurrence, retry, persistence, exact highlight, reopen, unchanged transcript')
                browser.close()
        finally:
            server.shutdown()
            server.server_close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dist', type=Path, default=ws.DIST_DIR)
    check(parser.parse_args().dist)
