
from playwright.sync_api import sync_playwright
import json, urllib.request
def api(p):
    with urllib.request.urlopen("http://127.0.0.1:8600"+p, timeout=20) as r:
        return json.loads(r.read().decode())
try:
    arts = api("/api/workspace/rag/articles").get("articles") or []
    print("ARTICLES:", len(arts), [ (a.get("title") or "")[:30] for a in arts[:5] ])
except Exception as e:
    print("ART ERR", e)
with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    ctx = b.new_context(viewport={"width":1920,"height":1080})
    pg = ctx.new_page()
    pg.goto("http://127.0.0.1:8600", timeout=20000); pg.wait_for_timeout(2500)
    for name in ["RAG 文章库","因子实验室","历史结果"]:
        pg.get_by_role("button", name=name).first.click()
        pg.wait_for_timeout(3000)
        pg.screenshot(path=rf"C:\Users\17479\AppData\Local\hermes\cache\scratch\probe_{name[:4]}.png")
        txt = pg.inner_text("body")[:600].replace("\n"," | ")
        print(f"=== {name} ===", txt[:500])
    b.close()
