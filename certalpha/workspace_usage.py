"""Provider-reported response usage only, without prompts, keys or endpoint URLs."""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from .task_control import file_lock
from ._paths import RUNS_DIR

DEFAULT_PATH=Path(RUNS_DIR)/'workspace/llm_usage.jsonl'

def record(model, body, path=None):
    path=Path(path or DEFAULT_PATH)
    usage=body.get('usage') if isinstance(body,dict) else None
    usage=usage if isinstance(usage,dict) else {}
    def count(key):
        value=usage.get(key)
        return value if type(value) is int and value>=0 else None
    row=dict(at=datetime.now(timezone.utc).isoformat(),model=str(model),
             prompt_tokens=count('prompt_tokens'),completion_tokens=count('completion_tokens'),
             total_tokens=count('total_tokens'))
    try:
        path.parent.mkdir(parents=True,exist_ok=True)
        with file_lock(path) as acquired:
            if not acquired: raise TimeoutError('usage lock busy')
            with path.open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    except (OSError,TimeoutError):
        logging.getLogger(__name__).warning('Unable to persist model usage receipt')

def overview(path=None):
    path=Path(path or DEFAULT_PATH)
    models={}
    if not path.is_file():return dict(models=[],responses=0)
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            try:row=json.loads(line)
            except ValueError:continue
            if not isinstance(row,dict) or not isinstance(row.get('model'),str):continue
            total=row.get('total_tokens')
            if total is not None and (type(total) is not int or total<0):continue
            model=models.setdefault(row['model'],dict(model=row['model'],responses=0,unknown=0,tokens=0))
            model['responses']+=1
            if row.get('total_tokens') is None:model['unknown']+=1
            else:model['tokens']+=row['total_tokens']
    return dict(models=list(models.values()),responses=sum(m['responses'] for m in models.values()))
