"""Shared durable evaluation access ledger and exact-input recovery.

SQLite transactions provide atomic claims. Events and current state are checked
together. This local ledger is not tamper-proof against an OS administrator.
"""
from __future__ import annotations
from datetime import datetime, timezone
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import uuid

from .evaluation_protocol import content_hash


class EvaluationAccessError(RuntimeError):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat()


class EvaluationAccessLedger:
    def __init__(self, path, *, create=False):
        self.path=Path(path)
        if not create and not self.path.is_file():
            raise EvaluationAccessError('registered central ledger missing; refuse to recreate')
        if create: self.path.parent.mkdir(parents=True,exist_ok=True)
        with self._db() as db:
            db.execute('CREATE TABLE IF NOT EXISTS campaigns (contract TEXT PRIMARY KEY, bundle TEXT NOT NULL, snapshot TEXT, state TEXT NOT NULL, attempt TEXT, owner INTEGER, result TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY AUTOINCREMENT, contract TEXT NOT NULL, payload TEXT NOT NULL, previous TEXT NOT NULL, hash TEXT NOT NULL)')

    @contextmanager
    def _db(self):
        db=sqlite3.connect(str(self.path),timeout=30,isolation_level=None)
        db.row_factory=sqlite3.Row
        db.execute('PRAGMA synchronous=FULL')
        db.execute('BEGIN IMMEDIATE')
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback(); raise
        finally: db.close()

    def _check(self, db):
        previous=''
        last_states={}
        bindings={}
        for row in db.execute('SELECT * FROM events ORDER BY seq'):
            payload=json.loads(row['payload'])
            if row['previous']!=previous or row['hash']!=content_hash({'previous':previous,'payload':payload}):
                raise EvaluationAccessError('central access event chain corrupted')
            if payload['contract']!=row['contract']:
                raise EvaluationAccessError('event identity mismatch')
            previous=row['hash']
            last_states[row['contract']]=payload['state']
            current=bindings.setdefault(row['contract'],{'bundle':None,'snapshot':None,'attempt':None,'owner':None,'result':None})
            detail=payload['details']
            if payload['event']=='REGISTER': current['bundle']=detail['bundle']
            if payload['event']=='SNAPSHOT_BOUND': current['snapshot']=detail['snapshot']
            if payload['event'] in ('CLAIM','RECOVER_SAME_INPUTS'):
                current['attempt']=detail['attempt']; current['owner']=detail['owner']
            if detail.get('result_sha256'): current['result']=detail['result_sha256']
        rows=list(db.execute('SELECT * FROM campaigns'))
        if set(last_states)!={r['contract'] for r in rows}:
            raise EvaluationAccessError('state/event roster differs')
        for row in rows:
            if row['state']!=last_states[row['contract']]:
                raise EvaluationAccessError('state/event mismatch')
            if any(row[k]!=v for k,v in bindings[row['contract']].items()):
                raise EvaluationAccessError('state identity differs from event chain')
        return previous

    def _event(self,db,contract,event,state,details=None):
        prev=self._check(db)
        body={'at':_now(),'contract':contract,'event':event,'state':state,'details':details or {}}
        digest=content_hash({'previous':prev,'payload':body})
        db.execute('INSERT INTO events(contract,payload,previous,hash) VALUES (?,?,?,?)',
                   (contract,json.dumps(body,sort_keys=True),prev,digest))
        return digest

    def register(self,contract,bundle):
        with self._db() as db:
            self._check(db)
            row=db.execute('SELECT * FROM campaigns WHERE contract=?',(contract,)).fetchone()
            if row:
                if row['bundle']!=bundle: raise EvaluationAccessError('contract already bound to a different execution bundle')
                return dict(row)
            # Append before insert to keep state checks valid during the transaction.
            self._event(db,contract,'REGISTER','REGISTERED',{'bundle':bundle})
            db.execute('INSERT INTO campaigns(contract,bundle,state) VALUES (?,?,?)',(contract,bundle,'REGISTERED'))
        return self.state(contract)

    def state(self,contract):
        with self._db() as db:
            self._check(db)
            row=db.execute('SELECT * FROM campaigns WHERE contract=?',(contract,)).fetchone()
            if not row: raise EvaluationAccessError('unregistered contract')
            return dict(row)

    def note(self,contract,event,details):
        with self._db() as db:
            self._check(db)
            row=db.execute('SELECT * FROM campaigns WHERE contract=?',(contract,)).fetchone()
            if not row: raise EvaluationAccessError('unregistered contract')
            self._event(db,contract,event,row['state'],details)

    def computation_digest(self,contract):
        with self._db() as db:
            self._check(db)
            found=[]
            for row in db.execute('SELECT payload FROM events WHERE contract=? ORDER BY seq',(contract,)):
                event=json.loads(row['payload'])
                if event['event']=='SCORES_COMPUTED': found.append(event['details']['payload_sha256'])
            if len(set(found))>1: raise EvaluationAccessError('recovery computations disagree')
            return found[0] if found else None

    def bind_snapshot(self,contract,bundle,snapshot):
        with self._db() as db:
            self._check(db)
            row=db.execute('SELECT * FROM campaigns WHERE contract=?',(contract,)).fetchone()
            if not row or row['bundle']!=bundle: raise EvaluationAccessError('execution bundle mismatch')
            if row['snapshot']:
                if row['snapshot']!=snapshot: raise EvaluationAccessError('evaluation snapshot is immutable')
                return
            if row['state']!='REGISTERED': raise EvaluationAccessError('cannot replace inputs after execution claim')
            self._event(db,contract,'SNAPSHOT_BOUND','READY',{'snapshot':snapshot,'scoring_performed':False})
            db.execute('UPDATE campaigns SET snapshot=?,state=? WHERE contract=?',(snapshot,'READY',contract))

    def claim(self,contract,bundle,snapshot,*,recover=False):
        with self._db() as db:
            self._check(db)
            row=db.execute('SELECT * FROM campaigns WHERE contract=?',(contract,)).fetchone()
            if not row or row['bundle']!=bundle or row['snapshot']!=snapshot:
                raise EvaluationAccessError('claim requires identical frozen bundle and snapshot')
            if row['state']=='SEALED': raise EvaluationAccessError('evaluation already sealed; no rerun')
            if row['state']=='RESULT_GENERATED': raise EvaluationAccessError('result exists; seal checkpoint without recomputation')
            if not recover and row['state']!='READY': raise EvaluationAccessError('evaluation already claimed; explicit recovery required')
            if recover:
                if row['state'] not in ('TECHNICAL_FAILED','CLAIMED','INPUTS_OPENED'):
                    raise EvaluationAccessError('state is not recoverable')
                if row['state'] in ('CLAIMED','INPUTS_OPENED') and _pid_alive(row['owner']):
                    raise EvaluationAccessError('owner still running; concurrent recovery denied')
            attempt=row['attempt'] or uuid.uuid4().hex
            self._event(db,contract,'RECOVER_SAME_INPUTS' if recover else 'CLAIM','CLAIMED',
                        {'attempt':attempt,'snapshot':snapshot,'owner':os.getpid(), 'previous_state':row['state']})
            db.execute('UPDATE campaigns SET state=?,attempt=?,owner=? WHERE contract=?',('CLAIMED',attempt,os.getpid(),contract))
            return attempt

    def transition(self,contract,event,*,result_sha256=None,details=None):
        allowed={'OPEN_INPUTS':({'CLAIMED'},'INPUTS_OPENED'),
                 'RESULT_GENERATED':({'INPUTS_OPENED'},'RESULT_GENERATED'),
                 'SEAL':({'RESULT_GENERATED'},'SEALED'),
                 'TECHNICAL_FAILURE':({'CLAIMED','INPUTS_OPENED'},'TECHNICAL_FAILED')}
        if event not in allowed: raise EvaluationAccessError('unknown event')
        prior,new=allowed[event]
        with self._db() as db:
            self._check(db)
            row=db.execute('SELECT * FROM campaigns WHERE contract=?',(contract,)).fetchone()
            if not row or row['state'] not in prior: raise EvaluationAccessError('invalid evaluation state transition')
            if event!='SEAL' and row['owner']!=os.getpid(): raise EvaluationAccessError('only owning process may advance evaluation')
            if event in ('RESULT_GENERATED','SEAL') and not result_sha256:
                raise EvaluationAccessError('result hash required')
            if event=='SEAL' and row['result']!=result_sha256: raise EvaluationAccessError('sealed result differs from generated result')
            self._event(db,contract,event,new,{**(details or {}),'result_sha256':result_sha256})
            db.execute('UPDATE campaigns SET state=?,result=COALESCE(?,result) WHERE contract=?',(new,result_sha256,contract))


def _pid_alive(pid):
    if not pid: return False
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.restype=wintypes.HANDLE
        kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
        kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        handle=kernel.OpenProcess(0x1000,False,int(pid))
        if not handle: return ctypes.get_last_error()!=87  # access denied is conservatively live
        try:
            code=wintypes.DWORD()
            return not kernel.GetExitCodeProcess(handle,ctypes.byref(code)) or code.value==259
        finally: kernel.CloseHandle(handle)
    try: os.kill(int(pid),0); return True
    except ProcessLookupError: return False
    except PermissionError: return True
