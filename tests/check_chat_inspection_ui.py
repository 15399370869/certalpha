"""Exercise the served inspection controls with an isolated, running chat."""
import argparse
import sys
import tempfile
import threading
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.chat_side_read import freeze_boundary
from scripts import workspace_server as ws


def check(dist):
    with tempfile.TemporaryDirectory() as tmp:
        ws.CHAT_SESSIONS_FILE = Path(tmp)/'chats.json'
        ws.WORKDIR = Path(tmp)
        ws.DIST_DIR = dist
        class Isolated(ws.Handler):
            chats = ws.ChatManager()
            def do_POST(self):
                self._json({'error':'只读验收'},405)

        session = Isolated.chats._session('inspection')
        session.update(status='running', side_boundary=freeze_boundary(ROOT, [], datetime.now(timezone.utc).isoformat()))
        with ThreadingHTTPServer(('127.0.0.1',0), Isolated) as server, sync_playwright() as pw:
            worker = threading.Thread(target=server.serve_forever,daemon=True)
            worker.start()
            browser = pw.chromium.launch(channel='chrome')
            try:
                page = browser.new_page()
                page.add_init_script("localStorage.setItem('certalpha_chat_sid','inspection')")
                page.goto(f'http://127.0.0.1:{server.server_port}/?page=chat')
                page.get_by_role('button',name='工具结果回查',exact=True).click()
                page.get_by_role('button',name='读取三源对账摘要').click()
                expect(page.get_by_text('证据编号',exact=False)).to_be_visible(timeout=30000)
                ref = page.get_by_text('证据编号',exact=False).inner_text().split()[1]
                page.get_by_label('归档证据编号').fill(ref)
                page.get_by_role('button',name='读取三源对账摘要').click()
                expect(page.get_by_text(ref,exact=False)).to_be_visible(timeout=30000)
                page.get_by_label('回查证券代码').fill('000001')
                page.get_by_role('button',name='回查原始行情').click()
                for source in ('SINA','BAOSTOCK','TENCENT'):
                    expect(page.get_by_role('cell',name=source,exact=True)).to_be_visible()
                page.get_by_role('button',name='供应商调用明细',exact=True).click()
                expect(page.get_by_text('本会话暂无已登记的供应商调用。')).to_be_visible()
                page.get_by_role('button',name='运行中旁问',exact=True).click()
                page.get_by_label('旁问内容').fill('主对话进度如何？')
                page.get_by_role('button',name='查询',exact=True).click()
                expect(page.get_by_text('主对话当前状态为运行中。')).to_be_visible()
                assert session['status']=='running' and not session['messages']
                print('Browser verified evidence drill-down, supplier receipts and read-only side question.')
            finally:
                browser.close()
                server.shutdown()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dist',type=Path,default=ROOT/'webapp-ui/dist')
    check(parser.parse_args().dist.resolve())
