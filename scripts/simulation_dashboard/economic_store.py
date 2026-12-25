"""Content addressed archive for v2 studies. No writes to signal, portfolio or v1 review tables."""
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import re

from economic_inputs import digest
from economic_study import verify, VERSION
from economic_audit import audit,VERSION as AUDIT_VERSION
from replay_capitals import LOCATION

DB='certalpha_runs/simulation_dashboard/economic_studies.sqlite3'


def scope(bundle):
    report=bundle['report']
    sc=report['scope']
    ctx=report['replay_context']
    return dict(account=sc['account'],formula=ctx['expression'],direction=ctx['direction'],
                dataset=sc.get('dataset'),contract=sc.get('contract_sha256'),benchmark=sc.get('benchmark'),
                first=sc['signal_day'],last=sc['valuation_day'],size=(bundle['inputs']['supplement'] or {}).get('manifest'),
                inputs=report['report_sha256'])


def context_key(bundle):
    sc=scope(bundle)
    return digest({k:sc[k] for k in ('account','formula','direction','contract','benchmark')})


def save(project,bundle):
    verify(bundle)
    key=digest(bundle)
    meta=scope(bundle)
    path=Path(project)/DB
    path.parent.mkdir(parents=True,exist_ok=True)
    content=json.dumps(bundle,ensure_ascii=False,allow_nan=False,sort_keys=True)
    reviewed=audit(bundle)
    memo=json.dumps(memory(bundle,reviewed),ensure_ascii=False,allow_nan=False,sort_keys=True)
    with closing(sqlite3.connect(path,timeout=15)) as db,db:
        db.execute('''CREATE TABLE IF NOT EXISTS studies(
           id TEXT PRIMARY KEY, report TEXT NOT NULL, account TEXT NOT NULL, group_id TEXT NOT NULL,
           created TEXT NOT NULL, engine TEXT NOT NULL, size TEXT NOT NULL, version TEXT NOT NULL, body TEXT NOT NULL)''')
        db.execute('CREATE INDEX IF NOT EXISTS by_parent ON studies(report,created)')
        db.execute('''CREATE TABLE IF NOT EXISTS assessments(
           study TEXT NOT NULL, version TEXT NOT NULL, review_hash TEXT NOT NULL, memory TEXT NOT NULL,
           PRIMARY KEY(study,version))''')
        inserted=db.execute('INSERT OR IGNORE INTO studies VALUES(?,?,?,?,?,?,?,?,?)',
            (key,meta['inputs'],meta['account'],context_key(bundle),bundle['created_at'],bundle['engine'],
             meta['size'] or '',VERSION,content)).rowcount
        if db.execute('SELECT body FROM studies WHERE id=?',(key,)).fetchone()[0]!=content:
            raise ValueError('历史研究存在冲突，未覆盖')
        db.execute('INSERT OR IGNORE INTO assessments VALUES(?,?,?,?)',(key,AUDIT_VERSION,digest(reviewed),memo))
        if db.execute('SELECT review_hash,memory FROM assessments WHERE study=? AND version=?',
                      (key,AUDIT_VERSION)).fetchone()!=(digest(reviewed),memo):
            raise ValueError('复核记录存在冲突，未覆盖')
    return key,bool(inserted)


def _open(project):
    path=(Path(project)/DB).resolve()
    # pathlib encodes the Win32 extended prefix as a network authority (%3F).
    if re.match(r'^\\\\\?\\[a-zA-Z]:\\',str(path)):
        path=Path(str(path)[4:])
    return sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=5)


def read(project,key):
    if not isinstance(key,str) or not re.fullmatch('[a-f0-9]{64}',key):
        raise ValueError('无效的研究编号')
    with closing(_open(project)) as db:
        row=db.execute('SELECT body FROM studies WHERE id=?',(key,)).fetchone()
        has=db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='assessments'").fetchone()
        check=db.execute('SELECT review_hash,memory FROM assessments WHERE study=? AND version=?',
                         (key,AUDIT_VERSION)).fetchone() if has else None
    if not row:
        raise ValueError('未找到研究快照')
    bundle=json.loads(row[0])
    if digest(bundle)!=key:
        raise ValueError('存档指纹错误')
    verify(bundle)
    if check:
        reviewed=audit(bundle)
        if check[0]!=digest(reviewed) or json.loads(check[1])!=memory(bundle,reviewed):
            raise ValueError('经济复核与原始材料不一致')
    return bundle


def history(project,report,limit=30):
    """Discovery by account is for navigation only. Never treat another interval as current."""
    if not (Path(project)/DB).exists():
        return []
    with closing(_open(project)) as db:
        rows=db.execute('SELECT id,created,report,engine,size FROM studies WHERE account=? AND version=? '
            'ORDER BY created DESC,id LIMIT ?',(report['scope']['account'],VERSION,limit)).fetchall()
    active=Path(project)/LOCATION/'active.txt'
    pointer=active.read_text('ascii').strip() if active.exists() else ''
    return [dict(key=k,created=when,engine=engine,match=(ref==report['report_sha256'] and size==pointer))
            for k,when,ref,engine,size in rows]


def memory(bundle,reviewed=None):
    meta=scope(bundle)
    study=bundle['study']
    reviewed=reviewed or audit(bundle)
    return dict(category='带条件的实验观察',scope=meta,decision=reviewed['conclusion'],
                audit=digest(reviewed),audit_version=reviewed['version'],limits=reviewed['flags'],
                cost_cents=(study['verified_finding'] or {}).get('cost_cents'),
                inference_limit='限本期模拟，不作为未来因子生成优先级或正式准入依据。',
                links=[dict(check=r['id'],metric=r['tool'],horizon=r['days'],mean=r['mean'],
                            valid=r['valid'],flips=r['flips']) for r in study['checks']],
                version=VERSION,evidence=study['evidence_sha256'],inputs=study['inputs_sha256'],
                code_version=digest(bundle['implementation']) if bundle.get('implementation') else '待补全',
                journal=bundle['inputs']['journal_sha256'],
                source_version=digest(bundle['inputs']['sources']))


def prior(project,bundle):
    """Comparable, strictly earlier archived observations. Not supplied as model rewards."""
    if not (Path(project)/DB).exists():
        return []
    with closing(_open(project)) as db:
        keys=db.execute('SELECT id FROM studies WHERE group_id=? AND version=? AND created<? ORDER BY created DESC',
            (context_key(bundle),VERSION,bundle['created_at'])).fetchall()
    result=[]
    for key, in keys:
        other=read(project,key)
        if (context_key(other)==context_key(bundle) and scope(other)['last']<scope(bundle)['first']
            and datetime.fromisoformat(other['created_at']).date().isoformat()<scope(bundle)['first']):
            result.append(memory(other))
    return result
