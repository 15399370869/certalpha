"""Exercise the 8600 comparison and research-draft UI in a disposable browser profile."""
import json
import os
import shutil
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

base = Path(__file__).resolve().parents[1] / 'outputs/multifactor_page_verification'
base.mkdir(exist_ok=True)
os.environ.setdefault('PLAYWRIGHT_NODEJS_PATH', shutil.which('node') or 'node')
with sync_playwright() as pw:
    browser = pw.chromium.launch()
    pg = browser.new_page(viewport={'width': 1440, 'height': 1000})
    errors = []
    pg.on('pageerror', lambda err: errors.append(str(err)))
    pg.goto('http://127.0.0.1:8600/?page=multifactor&view=compare')
    panel = pg.get_by_role('region', name='因子历史回放对照')
    expect(panel.get_by_text('匹配 455 / 455 个因子')).to_be_visible()
    expect(panel.locator('table').first.get_by_role('row', name='mined 7 -8.38% -8.43% 0 / 7')).to_be_visible()
    expect(panel.get_by_text('区间净收益 -9.95%')).to_be_visible()
    panel.get_by_role('button', name='日内动量与反转').click()
    expect(panel.get_by_text('区间净收益 +5.18%')).to_be_visible()
    panel.get_by_label('回放来源').select_option('mined')
    expect(panel.get_by_text('匹配 7 / 455 个因子')).to_be_visible()
    panel.get_by_label('经济族群').select_option('收益反转＋量价相关')
    expect(panel.get_by_text('匹配 1 / 455 个因子')).to_be_visible()
    panel.get_by_label('编号或表达式').fill('unknown-test-zzz')
    expect(panel.get_by_text('没有匹配的因子。', exact=False)).to_be_visible()
    panel.get_by_role('button', name='重置对照筛选').click()
    panel.get_by_role('button', name='下一页').click()
    expect(panel.get_by_text('第 2 / 31 页')).to_be_visible()
    panel.get_by_role('button', name='上一页').click()
    panel.get_by_role('heading', name='mined 与 Qlib 因子对照').scroll_into_view_if_needed()
    pg.screenshot(path=str(base / 'desktop.png'))
    pg.set_viewport_size({'width':390,'height':844})
    assert panel.bounding_box()['width'] <= 390
    pg.set_viewport_size({'width':1440,'height':1000})
    pg.get_by_role('tab', name='筛选因子').click()
    checks=pg.locator('input[aria-label^="选择"]')
    checks.first.wait_for(timeout=90000)
    pg.get_by_label('隐藏重复变体').uncheck()
    pg.get_by_role('button', name='重置',exact=True).click()
    expect(pg.get_by_label('隐藏重复变体')).to_be_checked()
    checks.nth(0).check()
    checks.nth(1).check()
    pg.get_by_role('tab',name='组合配置').click()
    fields=pg.locator('.weight-row input')
    fields.nth(0).fill('3')
    fields.nth(1).fill('7')
    expect(pg.locator('.multi-selected')).to_contain_text('30.00%')
    expect(pg.locator('.multi-selected')).to_contain_text('70.00%')
    pg.get_by_role('tab',name='收益与表达式对照').click()
    pg.get_by_role('tab',name='检查与交接').click()
    expect(pg.get_by_role('button',name='带入模拟账户')).to_be_enabled()
    pg.get_by_role('button',name='带入模拟账户').click()
    expect(pg.get_by_label('因子权重：每行一个', exact=False)).to_have_value('0.3\n0.7', timeout=20000)
    weights=pg.evaluate("JSON.parse(sessionStorage.getItem('certalpha.multifactor.draft.v1') || 'null')?.weights || null")
    if weights is not None: assert weights==[0.3,0.7]
    assert not errors, errors
    (base/'browser_check.json').write_text(json.dumps(dict(url='http://127.0.0.1:8600/?page=multifactor&view=compare',matched=455,mined=7,
        comparison=True,filtered=True,pagination=True,mobile_width=390,weight_handoff=[0.3,0.7],page_errors=errors)),encoding='utf8')
    print('Verified comparison, filters, pagination, narrow viewport, draft and handoff.')
    browser.close()
