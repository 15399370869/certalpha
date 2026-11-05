"""Incremental official disclosures, without reopening historical market gaps."""
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
import sqlite3
import time
from urllib.parse import urljoin, urlsplit

import requests

SOURCE = 'https://www.cninfo.com.cn/new/hisAnnouncement/query'
CATEGORIES = {
    '财报': ('年度报告', '半年度报告', '季度报告', '财务报告', '业绩预告', '业绩快报'),
    '并购重组': ('并购', '收购', '重组', '购买资产', '出售资产', '吸收合并'),
    '减持': ('减持',),
    '增持': ('增持',),
    '分红': ('分红', '利润分配', '权益分派', '派息', '送股', '转增股本'),
    '退市': ('退市', '终止上市', '摘牌', '暂停上市'),
    '风险提示': ('风险提示', '风险警示', '立案', '处罚', '违约', '非标审计', '无法表示意见', '否定意见'),
}


def classify(title):
    return [category for category, words in CATEGORIES.items() if any(word in title for word in words)]


def original_url(adjunct):
    value = urljoin('https://static.cninfo.com.cn/', str(adjunct or ''))
    if urlsplit(value).hostname != 'static.cninfo.com.cn' or urlsplit(value).scheme != 'https':
        raise ValueError('Unexpected disclosure document host')
    return value


def connect(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / 'disclosures.sqlite3', timeout=15)
    db.executescript('''CREATE TABLE IF NOT EXISTS announcements(
        id TEXT PRIMARY KEY, stock TEXT, name TEXT, title TEXT, categories TEXT,
        published_day TEXT, first_seen TEXT, last_seen TEXT, url TEXT);
        CREATE TABLE IF NOT EXISTS runs(
        id TEXT PRIMARY KEY, body TEXT NOT NULL);''')
    return db


def collect(root, day, *, session=None, max_pages=200):
    if datetime.fromisoformat(day).date().isoformat() != day:
        raise ValueError('Noncanonical announcement date')
    root = Path(root)
    stamp = datetime.now(timezone.utc)
    tag = stamp.strftime('%Y%m%dT%H%M%S%f')
    folder = root / 'captures' / day / tag
    folder.mkdir(parents=True, exist_ok=False)
    report = {'id': tag, 'day': day, 'started_at_utc': stamp.isoformat(),
              'source': SOURCE, 'status': 'RUNNING', 'new_records': 0, 'captured': 0,
              'category_counts': {}, 'classification': 'announcement-title rules; read original before decisions'}
    with closing(connect(root)) as db:
        records = {}
        transport = session or requests.Session()
        try:
            complete = False
            source_ids = set()
            expected_total = None
            for page in range(1, max_pages + 1):
                query = {'pageNum': page, 'pageSize': 30, 'column': 'szse', 'tabName': 'fulltext',
                         'stock': '', 'searchkey': '', 'secid': '', 'plate': '', 'category': '',
                         'trade': '', 'seDate': day + '~' + day, 'sortName': '',
                         'sortType': 'asc', 'isHLtitle': 'true'}
                response = transport.post(SOURCE, data=query, headers={
                    'User-Agent': 'Mozilla/5.0', 'Referer': 'https://www.cninfo.com.cn/'}, timeout=30)
                response.raise_for_status()
                body = response.json()
                raw = json.dumps(body, ensure_ascii=False).encode('utf-8')
                path = folder / f'page_{page:04d}.json'
                path.write_bytes(raw)
                total = body.get('totalAnnouncement')
                rows = body.get('announcements')
                if type(total) is not int or not (isinstance(rows, list) or total == 0 and rows is None):
                    raise ValueError('Invalid disclosure response envelope')
                rows = rows or []
                if expected_total is None:
                    expected_total = total
                if total != expected_total:
                    raise ValueError('Source changed during pagination; retry to verify completeness')
                if type(body.get('hasMore')) is not bool:
                    raise ValueError('Missing pagination completion flag')
                for row in rows:
                    stock = str(row.get('secCode', ''))
                    source_ids.add((stock, str(row.get('announcementId', ''))))
                    # A-share identifiers. Preserve the full raw page separately.
                    if not re.fullmatch(r'\d{6}', stock) or not stock.startswith(('0', '3', '6', '4', '8', '920')):
                        continue
                    ident = str(row.get('announcementId', ''))
                    if not ident.isdigit():
                        raise ValueError('Missing official announcement identity')
                    title = re.sub(r'<[^>]*>', '', html.unescape(str(row['announcementTitle'])))
                    categories = classify(title)
                    if categories:
                        records[stock + ':' + ident] = (stock, str(row['secName']), title, categories,
                                                       original_url(row['adjunctUrl']))
                report.update(pages=page, source_total=total, source_unique=len(source_ids))
                # hasMore is authoritative, since the site's totalpages can be rounded down.
                if body.get('hasMore') is False or not rows:
                    if len(source_ids) != total:
                        raise ValueError('Source count differs from unique paginated announcements')
                    complete = True
                    break
                time.sleep(.15)
            finished = datetime.now(timezone.utc).isoformat()
            with db:
                for ident, (stock, name, title, categories, url) in records.items():
                    previous = db.execute('SELECT first_seen FROM announcements WHERE id=?', (ident,)).fetchone()
                    first_seen = previous[0] if previous else finished
                    db.execute('''INSERT INTO announcements VALUES(?,?,?,?,?,?,?,?,?)
                        ON CONFLICT(id) DO UPDATE SET name=excluded.name,title=excluded.title,
                        categories=excluded.categories,last_seen=excluded.last_seen,url=excluded.url''',
                        (ident, stock, name, title, json.dumps(categories, ensure_ascii=False), day, first_seen, finished, url))
                    report['new_records'] += previous is None
                report.update(status='COMPLETED' if complete else 'PARTIAL_PAGE_LIMIT',
                    captured=len(records), category_counts=dict(Counter(category for row in records.values() for category in row[3])))
        except Exception as exc:
            report.update(status='FAILED', error_type=type(exc).__name__, error=str(exc)[:500])
        finally:
            if session is None:
                transport.close()
            report['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
            report['raw_files'] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in folder.glob('page_*.json')}
            (folder / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            with db:
                db.execute('INSERT INTO runs VALUES(?,?)', (tag, json.dumps(report, ensure_ascii=False)))
            temp = root / ('latest_' + tag + '.tmp')
            temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            temp.replace(root / 'latest.json')
    return report


def read_records(root, day=None):
    with closing(connect(root)) as db:
        db.row_factory = sqlite3.Row
        query = 'SELECT * FROM announcements'
        rows = db.execute(query + (' WHERE published_day=?' if day else '') + ' ORDER BY published_day DESC,stock,id',
                          (day,) if day else ()).fetchall()
    return [{**dict(row), 'categories': json.loads(row['categories'])} for row in rows]


def start(root, project):
    """Launch a bounded public-disclosure refresh, suppressing double clicks."""
    import os
    import subprocess
    import sys
    from certalpha.forward_daily_service import exclusive
    root = Path(root)
    with exclusive(root / 'launch.lock') as acquired:
        if not acquired:
            return 'ALREADY_STARTING'
        with exclusive(root / 'capture.lock') as idle:
            if not idle:
                return 'ALREADY_RUNNING'
        marker = root / 'website_launch.json'
        stamp = datetime.now(timezone.utc)
        if marker.exists() and (stamp - datetime.fromisoformat(json.loads(marker.read_text('utf-8'))['at'])).total_seconds() < 60:
            return 'ALREADY_STARTING'
        log = root / ('website_' + stamp.strftime('%Y%m%dT%H%M%S%f') + '.log')
        with log.open('x', encoding='utf-8') as stream:
            process = subprocess.Popen([sys.executable, '-u', str(Path(project) / 'scripts/decision_reports_daily.py')],
                cwd=project, stdout=stream, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        marker.write_text(json.dumps({'at': stamp.isoformat(), 'pid': process.pid}), encoding='utf-8')
    return 'STARTED'
