"""Recoverable two-file publication; never overwrite an unrelated operator edit."""
import json,os,uuid
from pathlib import Path

def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with tmp.open('w',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.flush();os.fsync(stream.fileno())
    os.replace(tmp,path)

def read(path):
    path=Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None

def recover(journal):
    record=read(journal)
    if not record or record['state']!='PREPARED':return False
    # Inspect every target before modifying any. Unknown edits require operator resolution.
    for item in record['items']:
        if read(item['path']) not in (item['before'],item['after']):
            raise RuntimeError('PUBLICATION_CONCURRENT_EDIT: '+item['path'])
    for item in reversed(record['items']):
        if item['before'] is None:
            Path(item['path']).unlink(missing_ok=True)
        else:write(item['path'],item['before'])
    record['state']='ROLLED_BACK';write(journal,record)
    return True

def publish(journal, updates, *, fault=None, expected_before=None):
    recover(journal)
    record={'state':'PREPARED','items':[{'path':str(Path(path).resolve()),'before':read(path),'after':value} for path,value in updates]}
    expected={str(Path(p).resolve()):v for p,v in (expected_before or {}).items()}
    for item in record['items']:
        if item['path'] in expected and item['before']!=expected[item['path']]:
            raise RuntimeError('PUBLICATION_CONCURRENT_EDIT_BEFORE_PREPARE')
    write(journal,record)
    try:
        for index,item in enumerate(record['items']):
            if read(item['path'])!=item['before']:raise RuntimeError('PUBLICATION_CONCURRENT_EDIT')
            write(item['path'],item['after'])
            if fault:fault(index)
        record['state']='COMMITTED';write(journal,record)
    except Exception:
        recover(journal)
        raise
    return record
