"""Exercise the built UI in Chromium with deterministic stock and chat HTTP fixtures."""
import functools
import json
import os
import shutil
import sys
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import threading
import mimetypes
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright,expect

ROOT=Path(__file__).resolve().parents[1]


def main():
    from playwright._impl._driver import compute_driver_executable
    if not Path(compute_driver_executable()[0]).exists() and shutil.which("node"):
        os.environ.setdefault("PLAYWRIGHT_NODEJS_PATH",shutil.which("node"))
    http=ThreadingHTTPServer(("127.0.0.1",0),functools.partial(SimpleHTTPRequestHandler,directory=ROOT/"webapp-ui/dist"))
    threading.Thread(target=http.serve_forever,daemon=True).start()
    sent=[]
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(channel="msedge" if os.name=="nt" else None)
            page=browser.new_page()
            page.on("console",lambda m: print("console:",m.text[:350],flush=True) if m.type=="error" else None)
            page.on("pageerror",lambda error:print("UI:",error,flush=True))
            def assets(r):
                path=urlparse(r.request.url).path.lstrip("/") or "index.html"
                f=(ROOT/"webapp-ui/dist"/path).resolve()
                if f.is_relative_to(ROOT/"webapp-ui/dist") and f.is_file():
                    r.fulfill(body=f.read_bytes(),content_type="text/javascript" if f.suffix==".js" else mimetypes.guess_type(path)[0] or "application/octet-stream")
                else:
                    r.abort()
            page.route("**/*",assets)
            def route(r):
                path=urlparse(r.request.url).path
                data={"sessions":[],"groups":[],"models":[],"current":"","source":"offline","tasks":[],"runs":[]}
                if path.endswith("stock-inquiry"):
                    body=r.request.post_data_json
                    ref=dict(parentRef=body["parentRef"],stocks=["600519"],taskId="a"*32,asOf="2026-10-12",
                        dataVersion="archive-v1",evidenceFingerprint="1"*64,snapshotSha256="2"*64)
                    data=dict(observationRef=ref,report=dict(code="600519",date=ref["asOf"],name="测试股票",
                        run="archive-v1",summary="原始观察摘要",sections=[],chart=[]))
                elif path.endswith("/chat") and r.request.method=="POST":
                    body=r.request.post_data_json
                    sent.append(body)
                    data=dict(id="ui_session",status="done",created="",model="",override="",events=[],
                        messages=[dict(role="user",text=body["message"],ts="2026-12-10T00:00:00Z",
                                       childRole=body.get("childRole"),factorTurn=({**body["factorTurn"],"previousExpression":"rank(close)"} if body.get("factorTurn") else None))])
                elif not path.endswith(("/chat-sessions","/chat-models","/llm-settings","/tasks/active")):
                    r.fulfill(status=404,json={"error":"not in browser fixture"})
                    return
                r.fulfill(json=data)
            page.route("**/api/**",route)
            page.goto(f"http://127.0.0.1:{http.server_port}/")
            editor=page.get_by_role("textbox",name="对话输入框")
            if "--main-tools" in sys.argv:
                opt = page.get_by_role("checkbox",name="本轮允许 Co-STEER 开发因子草稿")
                expect(opt).not_to_be_checked()
                opt.check()
                for question, expected in [("开发一个草稿","revise"),("解释上一版",None)]:
                    editor.fill(question)
                    with page.expect_request(lambda req:req.method=="POST" and req.url.endswith("/chat")) as captured:
                        editor.press("Enter")
                    assert captured.value.post_data_json.get("mainOperation") == expected
                    expect(opt).not_to_be_checked()
                    expect(opt).to_be_enabled()
                browser.close()
                print("PASS main tools opt-in and next-turn reset")
                return
            if "--factor-turn" in sys.argv:
                page.get_by_role("button",name="因子迭代",exact=True).click()
                expect(page.get_by_role("radio",name="只解释")).to_be_checked()
                page.get_by_role("radio",name="修改草稿").check()
                page.get_by_label("股票池",exact=True).select_option("zz1000")
                editor.fill("把窗口改为十日")
                editor.press("Enter")
                expect(page.get_by_role("radio",name="只解释")).to_be_checked()
                assert sent[-1]["factorTurn"]==dict(operation="revise",dataSource="csmar",universe="zz1000")
                page.get_by_role("button",name="问股票",exact=True).click()
                page.get_by_role("button",name="因子迭代",exact=True).click()
                expect(page.get_by_label("股票池",exact=True)).to_have_value("zz1000")
                editor.fill("解释这个因子，不要修改")
                with page.expect_request(lambda req:req.method=="POST" and req.url.endswith("/chat")) as result:
                    editor.press("Enter")
                assert result.value.post_data_json["factorTurn"]==dict(operation="explain",dataSource="csmar",universe="zz1000")
                browser.close()
                print("PASS explicit turn options, reset after submission and cross-role followup")
                return
            try:
                editor.fill("原有草稿",timeout=12000)
            except Exception:
                print(page.locator("body").inner_text()[:1000])
                raise
            page.get_by_role("button",name="问股票",exact=True).click()
            dialog=page.get_by_role("dialog")
            dialog.get_by_placeholder("例如，冰山冷热 或 000530").fill("600519")
            dialog.get_by_role("button",name="查看诊断").click()
            dialog.get_by_role("button",name="附上这次观察").click()
            expect(editor).to_have_value("原有草稿\n\n原始观察摘要")
            editor.fill("我编辑过的假设")
            page.reload()
            expect(editor).to_have_value("我编辑过的假设")
            page.get_by_text("问股观察 · 600519",exact=False).first.click()
            expect(page.get_by_role("link",name="查看当时的原始观察")).to_have_attribute("href","/api/workspace/observations/"+"a"*32+"?sha256="+"2"*64)
            page.locator("#chat-as-of").fill("2020-01-01")
            editor.press("Enter")
            expect(page.get_by_text("当前主线时点或策略范围不接受问股观察")).to_be_visible()
            assert not sent
            page.locator("#chat-as-of").fill("")
            editor.press("Enter")
            expect(editor).to_have_value("")
            page.wait_for_function("localStorage.getItem('certalpha_chat_sid')==='ui_session'")
            assert sent[-1]["message"]=="我编辑过的假设" and sent[-1]["observationRefs"]==[dict(taskId="a"*32,snapshotSha256="2"*64)]
            browser.close()
            print("PASS edit, attach, restore draft, open reference and submit structured IDs")
    finally:
        http.shutdown()
        http.server_close()

if __name__=="__main__":
    main()
