"""Browser checks for the real composer. Intercept ALL API calls, even on 8600."""
import argparse
import json
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import MagicMock

import pymupdf as fitz
from playwright.sync_api import expect, sync_playwright


def verify_model_input(post):
    """Replay the actual browser payload against a local session and a fake client."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from certalpha.research_chat import ChatSession
    client = MagicMock()
    client.chat.return_value = '{"action":"reply","text":"收到"}'
    with TemporaryDirectory() as notes:
        session = ChatSession(client, bridge=MagicMock(), notes_dir=notes, max_turns=1, verbose=False)
        session.send(post["message"], attachments=post["attachments"])
        system, prompt = client.chat.call_args.args
        assert post["message"] in prompt
        for item in post["attachments"]:
            text = json.dumps(item["text"], ensure_ascii=False)
            assert text in prompt and text not in system
            assert item["text"] not in str(session.history)
        assert not session.tools.has_verified_pdf()
        print("PASS exact extracted text reached the offline model for this turn only")


def pdf(name, text=None, encrypted=False):
    with fitz.open() as doc:
        page = doc.new_page()
        if text:
            page.insert_text((60, 80), text)
        params = dict(encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="fixture", owner_pw="owner") if encrypted else {}
        return {"name": name, "mimeType": "application/pdf", "buffer": doc.tobytes(**params)}


def long_pdf():
    with fitz.open() as doc:
        for i in range(28):
            page = doc.new_page()
            page.insert_text((30, 40), (f"Page {i:02} " + "sample " * 12 + "\n") * 48, fontsize=8)
        return {"name": "长文.pdf", "mimeType": "application/pdf", "buffer": doc.tobytes()}


def run(base, cn=None, en=None):
    posts, errors = [], []

    def mock(route):
        request = route.request
        if not request.url.startswith(base + "/"):
            errors.append("unexpected external request")
            return route.abort()
        if "/api/" not in request.url and request.method == "GET":
            return route.continue_()
        path = request.url.split("/api/workspace/")[-1].split("?")[0]
        if path == "events":
            return route.fulfill(content_type="text/event-stream",
                                 body='event: snapshot\ndata: {"tasks":[],"chats":[]}\n\n')
        if path == "chat-sessions":
            return route.fulfill(json={"sessions": [], "groups": []})
        if path == "chat-models":
            return route.fulfill(json={"models": [], "source": "fixture", "current": ""})
        if path == "chat" and request.method == "POST":
            posts.append(request.post_data_json)
            # Also exercise draft restoration, keeping the real server idle.
            return route.fulfill(status=409, json={"error": "模拟发送失败，请重试"})
        return route.fulfill(json={})

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        context = browser.new_context(service_workers="block", reduced_motion="reduce")
        context.route("**/*", mock)
        page = context.new_page()
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(base + "/?page=chat")
        picker = page.locator('input[type="file"][accept*=".txt"]')
        button = page.get_by_role("button", name="添加附件", exact=True)
        send = page.get_by_role("button", name="发送", exact=True)
        editor = page.get_by_role("textbox", name="对话输入框")
        alert = page.get_by_role("alert").filter(has_text="附件")

        def remove(name):
            return page.get_by_role("button", name="移除附件 " + name, exact=True)

        def submit():
            with page.expect_response(lambda r: r.url.endswith("/api/workspace/chat") and r.status == 409):
                send.click()
            expect(page.get_by_text("模拟发送失败", exact=False).first).to_be_visible()
            return posts[-1]

        expect(button).to_be_enabled()
        assert ".pdf" in picker.get_attribute("accept").split(",")
        page.locator("#chat-as-of").fill("2024-06-12")
        expect(button).to_be_disabled()
        page.locator("#chat-as-of").fill("")
        with page.expect_file_chooser() as event:
            button.click()
        event.value.set_files(pdf("单独发送.PDF", "PDF_LOCAL_MARKER"))
        expect(remove("单独发送.PDF")).to_be_visible(timeout=15000)
        expect(page.locator("#chat-as-of")).to_be_disabled()
        data = submit()
        assert data["message"].strip() and "PDF_LOCAL_MARKER" not in data["message"]
        att = data["attachments"][0]
        assert "PDF_LOCAL_MARKER" in att["text"] and not att["truncated"]
        assert "%PDF-" not in att["text"] and "第 1 页" in att["text"]
        verify_model_input(data)
        expect(editor).to_have_value("")
        remove("单独发送.PDF").click()
        print("PASS chooser, uppercase PDF, attachment-only request, failed send restores draft")
        for fixture, reason in [
            (pdf("空白.pdf"), "OCR"), (pdf("加密.pdf", "hidden", True), "已加密"),
            ({"name": "损坏.pdf", "mimeType": "application/pdf", "buffer": b"plain text"}, "PDF 标识"),
            ({"name": "损坏.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.7\nbad"}, "读取失败"),
        ]:
            picker.set_input_files(fixture)
            expect(alert).to_contain_text(reason)
            expect(button).to_be_enabled()
            expect(send).to_be_disabled()
        print("PASS no text, encrypted, mislabeled, corrupt and reselect")
        editor.fill("请解释这些附件")
        picker.set_input_files([pdf("损坏.pdf", "REPAIRED"),
                                {"name": "a.txt", "mimeType": "text/plain", "buffer": b"TXT_MARKER"}])
        expect(remove("a.txt")).to_be_visible()
        data = submit()
        assert data["message"] == "请解释这些附件"
        assert "REPAIRED" in data["attachments"][0]["text"] and data["attachments"][1]["text"] == "TXT_MARKER"
        remove("损坏.pdf").click()
        remove("a.txt").click()
        print("PASS mixed files and original user question")
        for extra in ("", "尾"):
            text = "甲" * 99999 + "📈"
            picker.set_input_files({"name": "长文.txt", "mimeType": "text/plain",
                                    "buffer": (text + extra).encode()})
            expect(remove("长文.txt")).to_be_visible()
            expect(button).to_be_disabled()
            data = submit()
            item = data["attachments"][0]
            assert item["text"] == text and item["truncated"] == bool(extra)
            assert item["originalChars"] == 100000 + len(extra)
            verify_model_input(data)
            remove("长文.txt").click()
        picker.set_input_files([{"name": str(i) + ".txt", "mimeType": "text/plain", "buffer": b"x" * 37000}
                                for i in range(4)])
        expect(remove("2.txt")).to_be_visible()
        expect(remove("3.txt")).to_have_count(0)
        expect(button).to_be_disabled()
        data = submit()
        assert [len(f["text"]) for f in data["attachments"]] == [37000, 37000, 26000]
        assert [f["truncated"] for f in data["attachments"]] == [False, False, True]
        verify_model_input(data)
        for i in range(3):
            remove(str(i) + ".txt").click()
        expect(button).to_be_enabled()
        print("PASS per-file and aggregate limits")
        picker.set_input_files(long_pdf())
        expect(remove("长文.pdf")).to_be_visible(timeout=30000)
        data = submit()
        item = data["attachments"][0]
        assert item["truncated"] and item["originalChars"] > 100000
        assert len(item["text"]) == 100000 and "第 20 页" in item["text"]
        verify_model_input(data)
        remove("长文.pdf").click()
        print("PASS multi-page PDF extraction reaches 100,000 characters")
        if cn and en:
            def real(path, name):
                return {"name": name, "mimeType": "application/pdf", "buffer": path.read_bytes()}
            picker.set_input_files([real(cn, "中国A股.pdf"), real(en, "Volatility.pdf")])
            expect(remove("Volatility.pdf")).to_be_visible(timeout=45000)
            data = submit()
            a, b = data["attachments"]
            assert "资本资产定价" in "".join(a["text"].split()) and "RESSET" in a["text"]
            assert "Rolloos" in b["text"] and "Volatility" in b["text"]
            remaining = 100000
            for f in (a, b):
                assert len(f["text"]) == min(remaining, f["originalChars"]) and "第 2 页" in f["text"]
                assert f["truncated"] == (f["originalChars"] > remaining)
                remaining -= len(f["text"])
                print("PASS", f["name"], len(f["text"]), "/", f["originalChars"])
            verify_model_input(data)
        assert not errors, errors
        browser.close()
    return posts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", type=Path, default=Path(__file__).resolve().parents[1] / "webapp-ui/dist")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--cn", type=Path)
    parser.add_argument("--en", type=Path)
    args = parser.parse_args()
    if args.live:
        run("http://127.0.0.1:8600", args.cn, args.en)
    else:
        with ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(args.dist))) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            try:
                run(f"http://127.0.0.1:{server.server_port}", args.cn, args.en)
            finally:
                server.shutdown()
