"""Browser acceptance check using the real workspace handler, a transient loopback port and local archive."""
import os, shutil, sys
from pathlib import Path
from http.server import ThreadingHTTPServer
from threading import Thread
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.workspace_server import Handler

def main():
    if shutil.which("node"):
        os.environ.setdefault("PLAYWRIGHT_NODEJS_PATH",shutil.which("node"))
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    Thread(target=server.serve_forever,daemon=True).start()
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch(channel="msedge",headless=True)
            tab=browser.new_page(viewport={"width":1200,"height":850})
            tab.goto(f"http://127.0.0.1:{server.server_port}/?page=market")
            tab.get_by_role("button",name="回看最近年报披露窗口").click()
            tab.get_by_text("历史窗口 · 年报披露日 2026-04-23").wait_for()
            # Real pointer drag in the SVG; identify the dates using the date controls.
            dates=tab.get_by_label("起日",exact=True).locator("option").all_text_contents()[1:]
            chart=tab.get_by_role("img",name="盛剑科技日K线、趋势信号、成交量及MACD")
            chart.scroll_into_view_if_needed()
            rect=chart.bounding_box()
            x=lambda d:rect['x']+18+(dates.index(d)+.5)*(rect['width']-76)/len(dates)
            y=rect['y']+150
            tab.mouse.move(x("2026-04-20"),y);tab.mouse.down();tab.mouse.move(x("2026-04-28"),y,steps=6);tab.mouse.up()
            assert tab.get_by_label("起日",exact=True).input_value()=="2026-04-20"
            assert tab.get_by_label("止日",exact=True).input_value()=="2026-04-28"
            tab.get_by_role("button",name="结合年报解释所选走势").click()
            ans=tab.get_by_role("region",name="所选走势解释")
            link=ans.get_by_role("link",name="查看年报原件第 22 页")
            link.wait_for()
            assert link.get_attribute("href")=="https://static.cninfo.com.cn/finalpage/2026-04-23/1225151188.PDF#page=22"
            for s in ["披露前","披露当日","披露后","没有足够证据","6,024,220","8,538,540"]:
                assert s in ans.inner_text(),s
            ans.get_by_text("查看逐日数据和复算口径").click()
            assert ans.locator("tbody tr").count()==7
            print(ans.inner_text()[:950])
            browser.close()
    finally:
        server.shutdown();server.server_close()
if __name__=="__main__":main()
