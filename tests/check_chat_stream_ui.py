"""Use a disposable browser profile and an isolated workbench. No remote model."""
import json
from pathlib import Path
from socket import SHUT_RDWR
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from playwright.sync_api import expect, sync_playwright
from pytest import MonkeyPatch
from test_chat_stream_http import frame, DONE, streaming_app


def run():
    with TemporaryDirectory() as temp, MonkeyPatch.context() as patch, \
            streaming_app(Path(temp), patch) as state, sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1390, "height": 900}, reduced_motion="reduce")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(state.url + "/?page=chat", wait_until="domcontentloaded")
        box = page.get_by_label("对话输入框", exact=True)
        live = page.get_by_label("生成中的回答", exact=True)
        expect(box).to_be_visible(timeout=10000)
        results = []
        for n in range(3):
            first = "展示测试" + str(n) + "第一段"
            last = "，第二段已完成。"
            state.queue.append([lambda: sleep(.09), frame({"reasoning_content": "PRIVATE"}),
                                frame({"content": '{"action":"reply","text":"' + first}),
                                lambda: sleep(.72), frame({"content": last + '"}'}), *DONE])
            box.fill("请解释这个概念 " + str(n))
            start = monotonic()
            box.press("Enter")
            live.wait_for(state="visible", timeout=4000)
            seen = monotonic()
            assert first in live.inner_text()
            assert "PRIVATE" not in page.locator("body").inner_text()
            page.locator("[data-mid]").filter(has_text=first + last).first.wait_for(timeout=4000)
            elapsed = monotonic() - start
            assert seen - start < elapsed - .25
            results.append({"first_ms": round((seen-start)*1000), "done_ms":round(elapsed*1000)})
        state.queue.append([frame({"content": '{"action":"reply","text":"重连前的文字'}),
                            lambda: state.finish.wait(10), frame({"content": '，重连后完整结束。"}'}), *DONE])
        box.fill("请解释下一个概念")
        box.press("Enter")
        expect(live).to_have_text("重连前的文字")
        count = len(state.streams)
        state.readers[-1].shutdown(SHUT_RDWR)
        expect(page.get_by_text("连接已中断，正在恢复本轮输出…")).to_be_visible(timeout=2000)
        expect(live).to_have_text("重连前的文字")
        expect(page.get_by_text("正在生成正文", exact=True)).to_be_visible(timeout=3500)
        assert len(state.streams) == count + 1
        assert state.streams[-1] == state.streams[-2]
        expect(live).to_have_text("重连前的文字")
        page.reload(wait_until="domcontentloaded")
        expect(live).to_have_text("重连前的文字")
        assert len(state.calls) == 4 and state.posts == 4
        assert len(state.streams) == count + 2
        state.finish.set()
        answer = page.locator("[data-mid]").filter(has_text="重连前的文字，重连后完整结束。")
        expect(answer).to_have_count(1)
        expect(live).to_have_count(0)
        assert len(state.calls) == 4 and not errors, errors
        assert len(state.cm.sessions) == 1
        result = dict(samples=results, model_calls=len(state.calls), chat_posts=state.posts,
                      views=len(state.streams), snapshots=state.snapshots, browser_errors=errors)
        print(json.dumps(result, ensure_ascii=False))
        browser.close()


if __name__ == "__main__":
    run()
