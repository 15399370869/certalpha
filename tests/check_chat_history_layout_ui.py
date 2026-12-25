"""Exercise history navigation in the built UI with two isolated session snapshots."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright


def run(dist, repeats=1):
    fault = None
    titles = {'a': '历史甲', 'b': '历史乙'}
    rows = [dict(id=sid, title=title, group='', status='done', n_msgs=1)
            for sid, title in titles.items()]
    def route_api(route):
        path = route.request.url.split('/api/workspace/')[-1].split('?')[0]
        nonlocal fault
        if path == 'events':
            return route.fulfill(content_type='text/event-stream', body='event: snapshot\ndata: {"tasks":[],"chats":[]}\n\n')
        if path == 'chat/b' and fault:
            mode, fault = fault, None
            if mode == 'invalid':
                return route.fulfill(json={'id':'b', 'status':'done'})
            return route.fulfill(status=503, json={'error':'暂不可用'})
        if path == 'chat-sessions':
            return route.fulfill(json={'sessions': rows, 'groups': []})
        if path == 'chat-models':
            return route.fulfill(json={'models': [], 'current': '', 'source': 'test'})
        if path in ('chat/a', 'chat/b'):
            sid = path[-1]
            return route.fulfill(json=dict(id=sid, status='done', events=[], messages=[
                dict(id='m-' + sid, role='assistant', text=titles[sid] + '的正文', ts='2026-12-11 10:00:00')]))
        return route.fulfill(json={})

    server = ThreadingHTTPServer(('127.0.0.1', 0), partial(SimpleHTTPRequestHandler, directory=str(dist)))
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel='chrome')
            for attempt, (width, height) in enumerate([(1440, 900)] + [(390, 844)] * repeats):
                page = browser.new_page(viewport={'width':width, 'height':height}, reduced_motion='reduce')
                failures = []
                page.on('pageerror', lambda exc: failures.append(str(exc)))
                page.on('console', lambda msg: failures.append(msg.text) if msg.type == 'error' and '503' not in msg.text else None)
                page.route('**/api/**', route_api)
                page.goto(f'http://127.0.0.1:{server.server_port}/?page=chat')
                nav = page.locator('#workspace-nav-items')
                if width < 768:
                    expect(nav).to_be_hidden()
                    page.locator('.workspace-nav-toggle').click()
                    for label in ('AI 对话', '多因子组合', 'RAG 文章库', '回测进程', '模拟交易', '行情工具', '历史结果'):
                        expect(nav.get_by_role('button', name=label, exact=True)).to_be_visible()
                    nav.get_by_role('button', name='AI 对话', exact=True).click()
                    expect(nav).to_be_hidden()
                else:
                    expect(nav).to_be_visible()
                    expect(page.locator('.workspace-nav-toggle')).to_be_hidden()
                sidebar = page.locator('#chat-sessions')
                transcript = page.locator('.chat-transcript')
                for title in ('历史甲', '历史乙', '历史乙'):
                    page.get_by_role('button', name='历史对话', exact=True).click()
                    if title == '历史乙' and width > 767:
                        assert sidebar.bounding_box()['x'] < transcript.bounding_box()['x']
                        assert transcript.bounding_box()['width'] > sidebar.bounding_box()['width']
                    sidebar.get_by_role('button', name=title, exact=True).click()
                    expect(transcript.get_by_text(title + '的正文', exact=True)).to_be_visible()
                    expect(sidebar).to_be_hidden(timeout=2500)
                    expect(page.locator('.chat-history-toggle').first).to_be_in_viewport(ratio=1)
                    assert page.locator('main').evaluate('el => el.scrollWidth <= el.clientWidth')
                    assert transcript.bounding_box()['height'] > 60
                    assert transcript.bounding_box()['width'] >= page.locator('.chat-workspace').bounding_box()['width'] * .93
                assert page.evaluate("localStorage.getItem('certalpha_chat_sid')") == 'b'
                fault = (None, 'invalid', 'unavailable')[attempt % 3]
                page.reload()
                expect(transcript.get_by_text('历史乙的正文', exact=True)).to_be_visible(timeout=7000)
                assert not failures, failures
                assert fault is None
                editor = page.get_by_role('textbox', name='对话输入框')
                editor.fill('待发送的草稿')
                page.locator('input[type=file]').set_input_files({
                    'name': 'draft.txt', 'mimeType': 'text/plain', 'buffer': b'draft attachment'})
                attachment = page.get_by_role('button', name='移除附件 draft.txt')
                expect(attachment).to_be_visible()
                close_input = page.get_by_role('button', name='收起输入区')
                footer = close_input.locator('../..')
                expanded = footer.bounding_box()['height']
                before = transcript.bounding_box()['height']
                close_input.click()
                expect(editor).to_be_hidden()
                open_input = page.get_by_role('button', name='展开输入区')
                expect(open_input).to_have_attribute('aria-expanded', 'false')
                collapsed = open_input.locator('../..').bounding_box()['height']
                gain = transcript.bounding_box()['height'] - before
                assert collapsed < 48 and expanded - collapsed > 90
                if width > 767:
                    assert gain >= expanded - collapsed - 2
                open_input.press('Enter')
                expect(editor).to_be_visible()
                expect(editor).to_have_value('待发送的草稿')
                expect(attachment).to_be_visible()
                print(f'{width}x{height}: composer {expanded:.0f} -> {collapsed:.0f} CSS px; transcript gain {gain:.0f}')
                page.close()
                print(f'PASS {width}x{height}: open, switch, reselect, reload and readable transcript')
            browser.close()
    finally:
        server.shutdown()
        server.server_close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dist', type=Path, default=Path(__file__).resolve().parents[1] / 'webapp-ui/dist')
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    run(args.dist, args.repeats)
