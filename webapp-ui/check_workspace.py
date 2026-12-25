"""Local browser checks using built assets. All API requests stay inside the fixture."""
from pathlib import Path
import argparse
import os
import shutil
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright


def check(dist):
    failures = []
    def verify(label, passed):
        print("PASS" if passed else "FAIL", label, flush=True)
        if not passed:
            failures.append(label)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 390, "height": 844}, reduced_motion="reduce")
        page.set_default_timeout(4000)
        page.on("pageerror", lambda error: failures.append(str(error)))
        disconnected = False
        writes = []
        dialogs = []
        archive_reads = []
        library_reads = []
        def dismiss(dialog):
            dialogs.append(dialog.message)
            dialog.dismiss()
        page.on("dialog",dismiss)
        def serve(route):
            url = urlsplit(route.request.url)
            if url.netloc != "localhost":
                return route.abort()
            if url.path.startswith("/api/"):
                if url.path.endswith("/runs/archived/report"):
                    return route.fulfill(json={"runId":"archived","kind":"prescreen","status":"rejected",
                                               "factor":{"name":"fixture"},"metrics":{},"reason":"fixture"})
                if url.path.endswith("/runs/archived"):
                    archive_reads.append("live")
                    return route.fulfill(status=404,json={})
                if url.path.endswith("/rag/articles"):
                    library_reads.append("read")
                    if len(library_reads)==1:
                        return route.fulfill(status=503,json={})
                    return route.fulfill(json={"articles":[]})
                if url.path.endswith("/prescreen-options"):
                    thresholds = dict(min_abs_rankic=.02,min_icir=.3,min_coverage=.8,max_turnover=3)
                    return route.fulfill(json={"presets":{"default":thresholds},
                        "ranges":{k:[0,10] for k in thresholds},"min_valid_days":20})
                if url.path.endswith("/factors"):
                    return route.fulfill(json={"rows":[{"name":"示例候选","expression":"rank(close)"}]})
                if url.path.endswith("/runs") and route.request.method=="POST":
                    writes.append("launch")
                    return route.fulfill(status=403,json={"error":"unexpected launch"})
                if url.path.endswith("/tasks/active"):
                    if disconnected:
                        return route.fulfill(status=503, json={})
                    return route.fulfill(json={"active":{"job":{}}, "inMemory":{"job":{}}})
                if url.path.endswith("/history"):
                    return route.fulfill(json={"rows":[], "runs":[]})
                if url.path.endswith("/autoresearch"):
                    return route.fulfill(json={"ids":["first","second"],"active":None,"provider":None})
                if "/autoresearch/" in url.path:
                    return route.fulfill(status=503, json={"error":"fixture unavailable"})
                if url.path.endswith("/runs/job"):
                    return route.fulfill(json={"runId":"job","status":"cancelled","factor":{}})
                if url.path.endswith("/factor-intent-check"):
                    return route.fulfill(status=503, json={"error":"fixture offline"})
                return route.fulfill(json={"rows":[], "items":[], "sessions":[], "strategies":[],
                                           "presets":{}, "ranges":{}, "favorites":{}})
            f = (dist / (url.path.lstrip("/") or "index.html")).resolve()
            if not f.is_relative_to(dist) or not f.is_file():
                return route.fulfill(status=404)
            route.fulfill(path=f, content_type={".js":"text/javascript", ".css":"text/css",
                                               ".html":"text/html; charset=utf-8"}.get(f.suffix))

        page.route("**/*", serve)
        page.goto("http://localhost/?page=runs")
        editor = page.get_by_label("策略因子代码", exact=True)
        editor.wait_for()
        toggle = page.locator(".workspace-nav-toggle")
        toggle.click()
        page.keyboard.press("Escape")
        verify("Escape closes navigation", not page.locator("#workspace-nav-items").is_visible())
        if page.locator("#workspace-nav-items").is_visible():
            toggle.click()
        badge = page.locator(".workspace-status button").first
        verify("one task present in two sources", "进行中 1" in badge.inner_text())
        page.locator(".queue-switch").click()
        verify("confirmation queue opens",page.locator("#queue-content").is_visible())
        page.locator(".queue-switch").click()
        page.get_by_label("起始日期",exact=True).fill("2024-01-01")
        page.get_by_label("结束日期",exact=True).fill("2024-04-01")
        page.get_by_role("button",name="运行首个内置候选（预筛）").click()
        page.wait_for_timeout(350)
        verify("cancel built-in trial without submission",len(dialogs)==1 and not writes)
        page.get_by_role("button",name="编辑策略",exact=False).click()
        verify("jump focuses editor",editor.evaluate('e=>e===document.activeElement'))
        editor.fill("rank(close)")
        full = page.get_by_role("button",name="完整代码",exact=True)
        full.click()
        editor.fill("# CertAlpha 因子表达式: rank(open)\n# draft")
        page.get_by_role("button",name="表达式",exact=True).click()
        verify("expression draft survives switch",editor.input_value()=="rank(close)")
        full.click()
        verify("full draft survives switch",editor.input_value().endswith("# draft"))
        disconnected = True
        page.wait_for_timeout(4300)
        verify("failed poll clears stale task count", "任务进行中" not in page.locator(".workspace-status").inner_text())
        page.get_by_role("button",name="切换深色外观").click()
        verify("dark theme",page.locator("html").get_attribute("data-theme")=="dark")
        page.set_viewport_size({"width":1280,"height":760})
        collapse = page.get_by_role("button",name="收起侧栏")
        if collapse.count():
            collapse.click()
            verify("rail preserves eight accessible destinations",
                   page.locator("#workspace-nav-items button").count()==8 and
                   page.locator("aside#workspace-navigation").bounding_box()["width"] < 100)
            page.get_by_role("button",name="展开侧栏").click()
        else:
            verify("collapsible rail",False)
        page.get_by_role("button",name="自主研究",exact=True).click()
        page.get_by_label("历史研究").select_option("second")
        verify("study selection persisted in URL","runId=second" in page.url)
        page.reload()
        page.get_by_label("历史研究").wait_for()
        # The generic incomplete catalog fixture must not tear down the study picker.
        page.get_by_role("button",name="检验新因子有没有用",exact=True).click()
        page.get_by_text("增量研究列表格式不完整", exact=False).wait_for()
        page.get_by_role("button",name="逐轮改进选股规则",exact=True).click()
        verify("incomplete mining catalog isolated", page.get_by_label("历史研究").is_visible())
        verify("reload retains selected study", page.get_by_label("历史研究").input_value()=="second")
        verify("theme survives reload",page.locator("html").get_attribute("data-theme")=="dark")
        page.go_back()
        verify("back navigates to previous study or page","runId=second" not in page.url)
        page.goto("http://localhost/?page=runs#confirmation-queue")
        page.locator("#queue-content").wait_for()
        verify("direct queue link opens",page.locator(".queue-switch").get_attribute("aria-expanded")=="true")
        page.get_by_role("button",name="AI 对话",exact=True).click()
        verify("unrelated hash removed",not urlsplit(page.url).fragment)
        page.goto("http://localhost/?page=task&runId=archived")
        diagnostics=page.get_by_label("运行诊断",exact=True)
        diagnostics.wait_for()
        verify("archived diagnostics use matching report","任务报告" in diagnostics.inner_text() and not archive_reads)
        page.get_by_role("button",name="RAG 文章库",exact=True).click()
        page.get_by_role("button",name="重新读取",exact=True).click()
        page.locator(".rag-statistics").wait_for()
        verify("library recovers after 503",len(library_reads)==2 and not page.locator(".load-error").count())
        browser.close()
    if failures:
        raise AssertionError(failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist",type=Path,default=Path(__file__).parent/"dist")
    os.environ.setdefault("PLAYWRIGHT_NODEJS_PATH",shutil.which("node") or "node")
    check(parser.parse_args().dist.resolve())
