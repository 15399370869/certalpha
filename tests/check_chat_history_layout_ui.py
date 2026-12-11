"""Exercise history navigation in the built UI with two isolated session snapshots."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright


def run(dist):
    titles = {'a': '历史甲', 'b': '历史乙'}
    rows = [dict(id=sid, title=title, group='', status='done', n_msgs=1)
            for sid, title in titles.items()]
    def route_api(route):
        path = route.request.url.split('/api/workspace/')[-1].split('?')[0]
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
            for width, height in [(1440, 900), (390, 844)]:
                page = browser.new_page(viewport={'width':width, 'height':height}, reduced_motion='reduce')
                page.route('**/api/**', route_api)
                page.goto(f'http://127.0.0.1:{server.server_port}/?page=chat')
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
                    assert transcript.bounding_box()['height'] > 60
                    assert transcript.bounding_box()['width'] >= page.locator('.chat-workspace').bounding_box()['width'] * .93
                page.reload()
                expect(transcript.get_by_text('历史乙的正文', exact=True)).to_be_visible()
                page.close()
                print(f'PASS {width}x{height}: open, switch, reselect, reload and readable transcript')
            browser.close()
    finally:
        server.shutdown()
        server.server_close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dist', type=Path, default=Path(__file__).resolve().parents[1] / 'webapp-ui/dist')
    run(parser.parse_args().dist)
