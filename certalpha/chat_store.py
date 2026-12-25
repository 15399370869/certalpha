"""Transactional chat history. A request reservation is never evicted or auto-retried."""
from contextlib import closing, contextmanager
from pathlib import Path
import json
import sqlite3


class ChatStore:
    def __init__(self, legacy):
        self.legacy = Path(legacy)
        self.path = self.legacy.with_suffix('.sqlite3')

    def legacy_data(self):
        if not self.legacy.exists():
            return {'groups': [], 'sessions': []}
        raw = json.loads(self.legacy.read_text(encoding='utf-8-sig'))
        if not isinstance(raw, dict) or not isinstance(raw.get('sessions'), list):
            raise ValueError('旧会话文件格式无效，未迁移')
        return raw

    @contextmanager
    def transaction(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, body TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS meta(id INTEGER PRIMARY KEY, groups_json TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS requests(id TEXT PRIMARY KEY, digest TEXT NOT NULL, sid TEXT, state TEXT NOT NULL, result TEXT)')
            db.execute('CREATE INDEX IF NOT EXISTS requests_session ON requests(sid)')
            if db.execute('SELECT 1 FROM meta WHERE id=1').fetchone() is None:
                old = self.legacy_data()
                db.executemany('INSERT INTO sessions VALUES(?,?)', ((r['id'],json.dumps(r,ensure_ascii=False)) for r in old['sessions']))
                db.execute('INSERT INTO meta VALUES(1,?)',(json.dumps(old.get('groups',[])),))
            yield db

    def read(self):
        if not self.path.exists():
            return self.legacy_data()
        with self.transaction() as db:
            return dict(groups=json.loads(db.execute('SELECT groups_json FROM meta WHERE id=1').fetchone()[0]),
                        sessions=[json.loads(r[0]) for r in db.execute('SELECT body FROM sessions')])

    def reserve(self, rid, digest):
        with self.transaction() as db:
            row=db.execute('SELECT digest,sid,state,result FROM requests WHERE id=?',(rid,)).fetchone()
            if row is None:
                db.execute("INSERT INTO requests(id,digest,state) VALUES(?,?,'reserved')",(rid,digest))
            return row

    def reject(self,rid):
        with self.transaction() as db:
            db.execute("DELETE FROM requests WHERE id=? AND state='reserved'",(rid,))

    def write(self, rows, groups=None, deleted=None):
        with self.transaction() as db:
            if groups is not None:
                db.execute('UPDATE meta SET groups_json=? WHERE id=1',(json.dumps(groups),))
            if deleted is not None:
                db.execute('DELETE FROM sessions WHERE id=?',(deleted,))
                db.execute("UPDATE requests SET state='deleted',result=NULL WHERE sid=?",(deleted,))
            for body,rid in rows:
                sid=body['id']
                db.execute('INSERT OR REPLACE INTO sessions VALUES(?,?)',(sid,json.dumps(body,ensure_ascii=False)))
                if rid:
                    state=body['status']
                    result=dict(status=state,messageId=body['messages'][-1]['id']) if state!='running' else None
                    db.execute("UPDATE requests SET sid=?,state=?,result=? WHERE id=? AND state IN ('reserved','running')",
                               (sid,state,json.dumps(result) if result else None,rid))
