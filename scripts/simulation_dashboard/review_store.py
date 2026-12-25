"""Append-only report snapshots, isolated from all signal and trading ledgers."""
from contextlib import closing
from datetime import date, datetime, timezone
from collections import Counter
import csv
import hashlib
import io
import re
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sqlite3

from review import digest, display, validate_commentary


def verify(report, *, archived=False):
    base = {k: v for k, v in report.items() if k != 'report_sha256'}
    base['model_commentary'] = None
    if report.get('report_sha256') != digest(base):
        raise ValueError('报告事实或版本指纹不一致')
    if report.get('kind') not in {'historical_replay', 'prospective'}:
        raise ValueError('未知报告类别')
    if report.get('formal_delta_u') is not None or report.get('effectiveness') != 'NOT_ESTABLISHED':
        raise ValueError('复盘不能授予正式效果资格')
    facts = report['facts']
    if len({f['id'] for f in facts}) != len(facts):
        raise ValueError('报告事实编号重复')
    if report.get('model_commentary'):
        note = report['model_commentary']
        if note.get('status') != 'UNREVIEWED' or note.get('source_report_sha256') != report['report_sha256']:
            raise ValueError('AI 解释与报告不一致')
        if note.get('task_kind') == 'performance_attribution':
            child = note.get('subagent') or {}
            if (child.get('role') != 'stock-inquiry' or child.get('parentRef') != report['report_sha256']
                    or not child.get('taskId') or note.get('engine') not in {'ledger_rules','model'}):
                raise ValueError('问股智能体任务与归因报告不一致')
        if 'research' in note:
            from attribution_research import reconstruct
            study = note['research']
            if (note.get('engine')!='model' or note.get('task_kind')!='performance_attribution'
                    or 'diagnosis' not in report or not isinstance(study,dict)
                    or digest(study)!=digest(reconstruct(report,study.get('actions')))):
                raise ValueError('研究工具、假设或检验结果与本份报告不符')
        if archived and report.get('schema') == 'decision-review/v1':
            return  # Historical bytes were hash-checked. Never promote legacy prose.
        ids = note.get('conclusion_ids', [])
        canonical = validate_commentary(json.dumps({'notes':[{'conclusion_id': k} for k in ids]}), report)
        if note['notes'] != canonical['notes']:
            raise ValueError('归档解释与程序结论不一致')


def save(path, report):
    verify(report)
    body = json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False)
    ident = digest(report)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=15)) as db:
        with db:
            db.execute('''CREATE TABLE IF NOT EXISTS reports(
                id TEXT PRIMARY KEY, saved_at_utc TEXT NOT NULL, body TEXT NOT NULL)''')
            cursor = db.execute('INSERT OR IGNORE INTO reports VALUES(?,?,?)',
                                (ident, datetime.now(timezone.utc).isoformat(), body))
            created = cursor.rowcount == 1
            existing = db.execute('SELECT body FROM reports WHERE id=?', (ident,)).fetchone()
            if existing is None or existing[0] != body:
                raise ValueError('归档内容冲突，未覆盖原报告')
    return ident, created


def records(path, *, kind=None, search=''):
    path = Path(path)
    if not path.exists():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='reports'").fetchone()
        if not exists:
            raise ValueError('报告库缺少归档表')
        rows = db.execute('SELECT id,saved_at_utc,body FROM reports ORDER BY saved_at_utc DESC,id').fetchall()
    result = []
    for ident, saved_at, raw in rows:
        report = json.loads(raw)
        if ident != digest(report):
            raise ValueError('归档记录指纹不一致，请核对报告库')
        verify(report, archived=True)
        if (kind is None or report['kind'] == kind) and search.casefold() in raw.casefold():
            result.append(dict(id=ident, saved_at_utc=saved_at, report=report))
    return result


def latest_research(path, report):
    """Only reuse a saved study for precisely the same verified input snapshot."""
    path = Path(path)
    if not path.is_file() or 'diagnosis' not in report:
        return None
    verify(report)
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        row = db.execute("""SELECT id,body FROM reports
            WHERE json_extract(body, '$.report_sha256')=?
              AND json_type(body, '$.model_commentary.research')='object'
            ORDER BY saved_at_utc DESC,id LIMIT 1""",(report['report_sha256'],)).fetchone()
    if row is None:
        return None
    ident, raw = row
    saved = json.loads(raw)
    if digest(saved)!=ident or saved.get('report_sha256')!=report['report_sha256']:
        raise ValueError('历史研究与报告指纹不一致')
    verify(saved,archived=True)
    return saved


def observation_day(report):
    return report['scope'].get('valuation_day') or report['scope'].get('day')


def _daily_inputs(report, role, fingerprint):
    source = next((x for x in report['evidence'] if x['id'] == 'attribution_input'), {})
    raw = source.get('csv_inputs', {}).get(role)
    if not isinstance(raw, str) or fingerprint not in {
            hashlib.sha256(raw.encode(enc)).hexdigest() for enc in ('utf-8','utf-8-sig')}:
        raise ValueError('无法核对已归档的归因 CSV 与版本指纹')
    reader = csv.DictReader(io.StringIO(raw))
    columns = reader.fieldnames or []
    if 'date' not in columns or len(columns) != len(set(columns)):
        raise ValueError('归因 CSV 缺少有效列名')
    result = {}
    for row in reader:
        day = date.fromisoformat(row['date']).isoformat()
        # Row order, column order and decimal formatting do not change the inputs.
        values = []
        for key in sorted(columns):
            value = row[key]
            if key not in ('date','sector','factor'):
                try:
                    value = Decimal(value)
                except InvalidOperation:
                    pass
            values.append((key,value))
        result.setdefault(day, []).append(tuple(values))
    return {day: Counter(rows) for day,rows in result.items()}


def _benchmark_identity(report):
    scope = report['scope']
    source = scope.get('benchmark_source')
    if source:
        return ('archive', source.get('code'), source.get('source'),
                source.get('previous_close_day'))
    return ('named', scope.get('benchmark'))


def _version_change(saved,current,old_day):
    left = saved['scope'].get('attribution_inputs') or {}
    right = current['scope'].get('attribution_inputs') or {}
    if left.keys() != right.keys():
        return '归因输入类型不同，不能比较。'
    for role in sorted(left):
        if left[role] == right[role]:
            continue
        try:
            a,b = (_daily_inputs(r,role,h) for r,h in ((saved,left[role]),(current,right[role])))
        except (ValueError,KeyError,TypeError,csv.Error):
            return f'{role} 输入版本变化，缺少可核验的历史逐日内容。'
        revised = sorted(d for d in a.keys() | b.keys() if d<=old_day and a.get(d)!=b.get(d))
        if revised:
            return f'{role} 旧区间内容变化（修订、缺行或插入），日期：'+'、'.join(revised)
    return None


def _rank(item):
    match = re.fullmatch(r'(gain|loss)_(\d+)',item['id'])
    if not match:
        return None
    # Earlier immutable reports stored the code after the middle dot in the label.
    code = item.get('instrument') or item['label'].partition(' · ')[2]
    if not code:
        raise ValueError('贡献排名缺少证券代码，无法比较')
    return str(code),match[1],int(match[2])


def _fact_key(item):
    rank = _rank(item)
    if rank:
        return ('stock',rank[0])
    if item['id'].startswith('relative_'):
        from certalpha.stock_attribution import relative_key
        return ('relative', relative_key(item))
    return ('fact',item['id'])


def compare(saved, current):
    verify(saved, archived=True)
    verify(current)
    if saved['kind'] != current['kind']:
        return dict(compatible=False, message='历史回放与前向账户分别跟踪，不能合并比较。', rows=[])
    keys = ('contract_sha256', 'dataset', 'campaign', 'account', 'account_set_sha256')
    if any(saved['scope'].get(k) != current['scope'].get(k) for k in keys):
        return dict(compatible=False, message='合同版本、记录来源或账户范围不同，请选择同一范围的报告。', rows=[])
    if _benchmark_identity(saved) != _benchmark_identity(current):
        return dict(compatible=False,message='基准身份、来源或区间起点不同，不能比较。',rows=[])
    old_day, new_day = observation_day(saved), observation_day(current)
    if not old_day or not new_day or date.fromisoformat(new_day) < date.fromisoformat(old_day):
        return dict(compatible=False, message='当前记录没有晚于或等于已保存报告的日期，不能作为后续结果。', rows=[])
    problem = _version_change(saved,current,old_day)
    if problem:
        return dict(compatible=False,message=problem,rows=[])
    try:
        old = {_fact_key(f): f for f in saved['facts']}
        new = {_fact_key(f): f for f in current['facts']}
        if len(old)!=len(saved['facts']) or len(new)!=len(current['facts']):
            raise ValueError('报告事实存在重复身份，无法比较')
    except ValueError as exc:
        return dict(compatible=False,message=str(exc),rows=[])
    rows = []
    for key in dict.fromkeys([*new,*old]):
        before, item = old.get(key), new.get(key)
        rank_change = ''
        if key[0] == 'stock':
            l,r = _rank(before) if before else None, _rank(item) if item else None
            if l is None or r is None:
                rows.append({'事实':(item or before)['label'],'保存时':display(before) if before else '未入榜',
                             '当前':display(item) if item else '未入榜','变化':'—','排名变化':'新进' if item else '退出',
                             '原日期':old_day,'当前日期':new_day})
                continue
            if l[1]!=r[1]:
                rank_change = ('正贡献榜' if l[1]=='gain' else '负贡献榜')+f'第{l[2]} → '+('正贡献榜' if r[1]=='gain' else '负贡献榜')+f'第{r[2]}'
            else:
                rank_change = ('持平' if l[2]==r[2] else '上升' if l[2]>r[2] else '下降')+f'（{l[2]} → {r[2]}）'
        if before is None or item is None:
            continue
        left, right = before['value'], item['value']
        change = '未变化' if left == right else '已更新'
        if (key in {('fact','buys'),('fact','sells')} and saved['kind']=='prospective'
                and saved['scope'].get('trade_count_basis') != current['scope'].get('trade_count_basis')):
            change = '成交计数口径变化，不计算差额'
        elif left is None or right is None:
            change = '含待评价项'
        elif type(left) in (int, float) and type(right) in (int, float) and left != right:
            difference = right - left
            change = f'{difference * 100:+.2f} 个百分点' if item.get('unit') == 'return' or item['id'] in {'net_return', 'drawdown'} else f'{difference:+,.2f}'
        rows.append({'事实': item['label'], '保存时': display(before), '当前': display(item), '变化': change,
                     '排名变化':rank_change,'原日期': before['as_of'], '当前日期': item['as_of']})
    return dict(compatible=True, observation_advanced=new_day > old_day,
                state_before=saved['state_label'], state_now=current['state_label'], rows=rows,
                message=('已有后续日期，可核对事实变化。' if new_day > old_day else
                         '截至日期未新增；这里只核对同一日期的记录变化，尚未增加新的交易日样本。'))
