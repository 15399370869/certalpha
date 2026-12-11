"""Task-scoped single-model identity and append-only transport receipts."""
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import re
import json


@dataclass(frozen=True)
class Identity:
    provider: str
    endpoint: str
    requested_model: str

    def public(self):
        return asdict(self)


def identity(settings):
    from .llm_connection import normalize_base_url
    item = Identity(str(settings.get('provider') or '').strip(),
                    normalize_base_url(str(settings.get('endpoint') or '')),
                    str(settings.get('model') or '').strip())
    if not all(item.public().values()):
        raise ValueError('任务必须明确 provider、endpoint 和 requested_model')
    return item


def freeze(settings, *, previous=None, override=''):
    item = identity(settings)
    if override and override != item.requested_model:
        raise ValueError('模型覆盖值与当前单模型任务冲突；请清除覆盖值或显式切换全局配置后新建任务')
    if previous and (not isinstance(previous, dict) or not re.fullmatch(r'[0-9a-f]{32}', str(previous.get('task_id', '')))):
        raise ValueError('invalid task identity')
    if previous and previous.get('identity') != item.public():
        raise ValueError('当前配置与任务冻结身份冲突；请恢复原配置或新建任务，旧任务不能换模型续跑')
    if previous:
        return {'task_id': previous['task_id'], 'identity': item.public(),
                'created_at_utc': previous['created_at_utc'], 'single_model': True}
    return {'task_id': uuid4().hex, 'identity': item.public(),
                        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'single_model': True}


def client(settings, stage, *, task=None, **options):
    from .llm_adapter import OpenAICompatClient, _attempt_context, retry_delay, LLMCancelled
    task = freeze(settings, previous=task or settings.get('llm_task'))
    frozen = Identity(**task['identity'])
    audit_dir = Path(options.pop('audit_dir', Path(__file__).resolve().parents[1] /
                     'certalpha_runs/workspace/llm_audit')) / task['task_id']
    audit_dir.mkdir(parents=True, exist_ok=True)
    manifest = audit_dir / 'task.json'
    if not manifest.exists():
        try:
            with manifest.open('x', encoding='utf8') as f:
                json.dump(task, f, ensure_ascii=False, indent=2)
        except FileExistsError:
            pass
    if json.loads(manifest.read_text(encoding='utf8')) != task:
        raise ValueError('task audit manifest changed')
    options.setdefault('max_retries', 3)
    options.setdefault('temperature', settings.get('temperature') if settings.get('temperature') is not None else .7)

    class BoundClient(OpenAICompatClient):
        def _call_racing(self, payload, tid):
            if (self.base_url, self.model) != (frozen.endpoint, frozen.requested_model):
                raise ValueError('task model identity changed')
            if json.loads(payload)['model'] != frozen.requested_model:
                raise ValueError('request model differs from frozen task')
            attempt = uuid4().hex
            record = {'task_id': task['task_id'], **frozen.public(), 'stage': self.stage,
                      **getattr(_attempt_context, 'call', {}), 'request_id':settings.get('_receipt'),
                      'provider_usage':None, 'partial_response':None, 'http_status':None,
                      'attempt_id': attempt, 'started_at_utc': datetime.now(timezone.utc).isoformat(),
                      'returned_model': None, 'returned_model_status': 'missing', 'status': 'STARTED'}
            with (audit_dir / (attempt + '.started.json')).open('x', encoding='utf8') as f:
                json.dump(record, f, ensure_ascii=False, indent=2)
            try:
                result = super()._call_racing(payload, tid)
                returned = result.get('model') or None
                usage = result.get('usage')
                record['provider_usage'] = ({k:v for k,v in usage.items() if isinstance(v,int) and v>=0}
                                              if isinstance(usage,dict) else None)
                record['partial_response'] = False
                record['http_status'] = result.get('_http_status')
                record['outcome'] = 'response_received'
                record.update(returned_model=returned,
                              returned_model_status=('matches' if returned == frozen.requested_model else 'different') if returned else 'missing',
                              status='RESPONSE_RECEIVED')
                return result
            except BaseException as exc:
                record.update(status='CANCELLED' if isinstance(exc, LLMCancelled) else 'FAILED',
                              error_type=type(exc).__name__, http_status=getattr(exc,'code',None),
                              partial_response=getattr(exc,'partial_response',None),
                              retry_after_s=retry_delay(exc,None), outcome='unknown' if not getattr(exc,'code',None) else 'http_error')
                raise
            finally:
                record['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
                with (audit_dir / (attempt + '.json')).open('x', encoding='utf8') as f:
                    json.dump(record, f, ensure_ascii=False, indent=2)

    result = BoundClient(api_key=settings['api_key'], base_url=frozen.endpoint,
                         model=frozen.requested_model, **options)
    result.task = task
    result.identity = frozen.public()
    result.stage = stage
    result.current_model = frozen.requested_model
    return result
