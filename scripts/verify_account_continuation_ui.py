"""Smoke-test the live embedded dashboard for the November 5 to December 9 replay."""
import os
import shutil
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / 'outputs/account_continuation_20261210'
if shutil.which('node'):
    os.environ.setdefault('PLAYWRIGHT_NODEJS_PATH', shutil.which('node'))
with sync_playwright() as pw:
    browser = pw.chromium.launch(headless=True)
    page = browser.new_page(viewport={'width': 1440, 'height': 1000})
    errors = []
    page.on('pageerror', lambda exc: errors.append(str(exc)[:250]))
    try:
        page.goto('http://127.0.0.1:8600/?page=paper', wait_until='domcontentloaded')
        frame = page.frame_locator('iframe[src*="8610"]').first
        median = frame.get_by_text('-7.68%', exact=True).first
        median.wait_for(timeout=80000)
        for text in ['-8.42%', '445 个', '26 日', '455 个', '122,774 笔']:
            frame.get_by_text(text, exact=True).first.wait_for(timeout=12000)
        median.scroll_into_view_if_needed()
        page.screenshot(path=str(OUT / 'account_overview.png'))
        frame.get_by_role('tab', name='输入与证据').click()
        evidence = frame.get_by_text('11,830', exact=False).first
        evidence.wait_for(timeout=25000)
        print(evidence.inner_text(), flush=True)
        assert not frame.get_by_test_id('stException').count()
        assert not errors, errors
        print('8600 embedded dashboard verified')
    except Exception:
        print('Browser errors:', errors, flush=True)
        for item in page.frames:
            print(item.url, item.locator('body').inner_text(timeout=4000)[:3500], flush=True)
        raise
    finally:
        browser.close()
