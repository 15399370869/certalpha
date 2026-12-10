"""Check the served ChatPage against a temporary ChatManager, never live chats."""
import json
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from playwright.sync_api import sync_playwright, expect
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from scripts import workspace_server as ws

def main():
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        ws.CHAT_SESSIONS_FILE=Path(tmp)/'chat_sessions.json'
        cm=ws.ChatManager()
        for id,title in [('aa','测试甲'),('bb','测试乙'),('keep','保留丙'),('run','运行丁')]:
            cm._session(id).update(title=title,status='running' if id=='run' else 'done')
        seen=[]
        def router(route):
            req=route.request;u=urlparse(req.url);path=u.path
            if path.endswith('/chat-sessions/delete'):
                body=req.post_data_json;sid=body['sessionId'];assert sid in {'aa','bb'}
                seen.append((sid,body['dropSummaries'],body['dropMemory']))
                if sid=='bb' and sum(x[0]=='bb' for x in seen)==1:
                    cm.sessions[sid]['status']='running'
                result=cm.delete(sid,drop_summaries=body['dropSummaries'],drop_memory=body['dropMemory'])
                if sid=='bb' and not result['ok']: cm.sessions[sid]['status']='done'
                return route.fulfill(status=200 if result['ok'] else 409,json=result)
            if path.endswith('/chat-sessions'):
                rows=cm.list_sessions();q=parse_qs(u.query).get('q',[''])[0]
                return route.fulfill(json={'sessions':[r for r in rows if q in r['title']],'groups':[]})
            if path.endswith('/chat-models'): return route.fulfill(json=dict(current='',models=[],source='test'))
            return route.fulfill(status=503,json={'error':'隔离测试'})
        browser=pw.chromium.launch(channel='chrome');page=browser.new_page()
        page.route('**/api/**',router)
        page.goto('http://127.0.0.1:8600/?page=chat')
        page.get_by_role('button',name='历史对话',exact=True).click()
        aside=page.locator('#chat-sessions')
        aside.get_by_role('button',name='批量删除').click()
        expect(aside.get_by_role('checkbox',name='运行丁')).to_be_disabled()
        aside.get_by_label('搜索历史对话').fill('测试')
        expect(aside.get_by_role('checkbox',name='测试甲')).to_be_visible()
        aside.get_by_text('全选可见对话',exact=True).click()
        aside.get_by_text('删除所选（2）',exact=True).click()
        dialog=page.get_by_role('dialog');expect(dialog.get_by_role('listitem')).to_have_count(2)
        dialog.get_by_role('button',name='取消').click();assert not seen
        aside.get_by_text('删除所选（2）',exact=True).click()
        dialog.get_by_label('删除由该对话产生的长期记忆').uncheck()
        dialog.get_by_role('button',name='删除对话',exact=True).click()
        expect(aside.get_by_text('已删除 1 条对话。未完成 1 条',exact=False)).to_be_visible()
        assert set(cm.sessions)=={'bb','keep','run'} and all(not m and s for _,s,m in seen)
        aside.get_by_text('删除所选（1）',exact=True).click()
        dialog.get_by_role('button',name='删除对话',exact=True).click()
        expect(aside.get_by_text('已删除 1 条对话。',exact=True)).to_be_visible()
        assert set(ws.ChatManager().sessions)=={'keep','run'} and all(not m and s for _,s,m in seen)
        print('PASS: served UI, filtered selection, running guard, cancel, per-scope flags, partial retry and persisted survivors')
        browser.close()
if __name__=='__main__': main()
