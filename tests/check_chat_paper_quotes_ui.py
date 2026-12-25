"""Real browser, local synthetic paper, simulated chat completions, no user history."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from playwright.sync_api import expect, sync_playwright
from pytest import MonkeyPatch
from test_chat_stream_http import DONE, frame, streaming_app
from test_chat_paper_quotes import QUERY, TARGET, fixture_pdf, legacy_record


def run():
    with TemporaryDirectory() as temp, MonkeyPatch.context() as patch, \
            streaming_app(Path(temp),patch) as state, sync_playwright() as pw:
        session=state.cm._session("paper-reading")
        src,_=fixture_pdf(state.cm.workflow(session).notes_dir)
        session["research_sources"]=[src]
        session["status"]="done"
        for role,text,ts in [("user","读一下这篇论文","2026-12-01 00:00:00"),
                             ("assistant","已读取本地论文。","2026-12-01 00:00:13")]:
            state.cm._append_message(session,dict(role=role,text=text,ts=ts))
        session["progress"]=[dict(id="history",question_ts="2026-12-01 00:00:00",elapsed_ms=1200,
                                  status="done",events=[legacy_record(src)])]
        with state.cm.lock:
            state.cm._persist_locked(session)
        browser=pw.chromium.launch(channel="chrome",headless=True)
        page=browser.new_page(viewport={'width':1320,'height':900},reduced_motion="reduce")
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.add_init_script("localStorage.setItem('certalpha_chat_sid','paper-reading')")
        page.goto(state.url+"/?page=chat",wait_until="domcontentloaded")
        quotes=page.get_by_role("group",name="未复核的原文节选")
        expect(quotes).to_have_count(1)
        old=quotes.first
        expect(old.get_by_text("未复核",exact=True)).to_be_visible()
        expect(old.get_by_text("PDF 第 8 页",exact=True)).to_be_visible()
        expect(old.locator("blockquote").first).to_contain_text(TARGET)
        expect(old.get_by_text("从本地原文重新定位")).to_be_visible()
        assert not state.calls and not state.posts
        assert 'pdf_sha256' not in page.locator('body').inner_text()
        old.locator('summary').first.click()
        expect(old.locator('pre').first).to_contain_text(src['pdf_sha256'])
        expect(old.locator('pre').first).to_contain_text("PENDING")
        old.locator('summary').first.click()
        command=json.dumps(dict(action="locate_paper_quotes",source=1,query=QUERY))
        state.queue.extend([[frame({'content':command}),*DONE],
                            [lambda:state.finish.wait(26),
                             frame({'content':'{"action":"reply","text":"研究按资产增长率排序。"}'}),*DONE]])
        box=page.get_by_label("对话输入框",exact=True)
        box.fill("继续读来源 1，先给出分组原文。")
        box.press("Enter")
        expect(quotes).to_have_count(2,timeout=10000)
        new=quotes.last
        expect(new.locator("blockquote").first).to_contain_text(TARGET)
        expect(new.get_by_text("未复核",exact=True)).to_be_visible()
        assert '从本地原文重新定位' not in new.inner_text()
        assert session['status']=='running' and len(session['messages'])==3
        assert 'pdf_sha256' not in page.locator('body').inner_text()
        assert '研究按资产增长率排序。' not in page.locator('body').inner_text()
        state.finish.set()
        answer=page.locator('[data-mid]').filter(has_text='研究按资产增长率排序。')
        expect(answer).to_contain_text('未复核',timeout=10000)
        assert len(state.calls)==2 and state.posts==1
        assert "引文阅读" in state.calls[-1]["messages"][0]["content"]
        assert 'quote_offsets' in state.calls[-1]['messages'][-1]['content']
        page.set_viewport_size({"width":390,"height":844})
        page.reload(wait_until="domcontentloaded")
        expect(quotes).to_have_count(2)
        expect(new.locator('blockquote').first).to_contain_text(TARGET)
        new.locator("summary").first.click()
        expect(new.locator("pre").first).to_contain_text("NOT_CHECKED")
        assert new.evaluate("(el) => el.scrollWidth <= el.clientWidth + 1")
        assert not errors and len(state.calls)==2 and state.posts==1
        print("PASS legacy and running quotes, original page and text before the answer, "
              "review label, details, reload, narrow layout, no duplicate model calls")
        browser.close()


if __name__ == '__main__':
    run()
