"""Task-scoped single-model identity and append-only transport receipts."""
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import re
import json
import os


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


def model_id(value):
    """Normalize a user selection, including custom gateway IDs. Empty means default."""
    if value is None:
        return ''
    if not isinstance(value, str) or len(value) > 200 or any(not c.isprintable() for c in value):
        raise ValueError('模型 ID 必须是 200 字符以内的单行文本')
    name = value.strip()
    if name.startswith('-') or ',' in name or '，' in name:
        raise ValueError('请为本次生成选择一个模型 ID')
    return name


def for_model(settings, choice=None):
    """Select first, freeze second. Never mutate the active provider or other jobs."""
    name = model_id(choice) or model_id(settings.get('model'))
    if not name:
        raise ValueError('请在接口设置中配置默认模型，或为本次生成选择模型')
    return {**settings, 'model': name, 'models': [name]}


def _validate_previous(previous):
    if previous is None:
        return
    if (not isinstance(previous, dict) or not isinstance(previous.get("identity"), dict)
            or not previous.get("created_at_utc")
            or not re.fullmatch(r'[0-9a-f]{32}', str(previous.get("task_id", "")))):
        raise ValueError('invalid task identity')


def bind(settings, choice=None, *, previous=None, allow_new=False):
    """A deliberate selection may start a new task. A retry must keep its identity."""
    _validate_previous(previous)
    selected = for_model(settings, choice)
    if allow_new and previous and previous.get('identity') != identity(selected).public():
        previous = None
    selected['llm_task'] = freeze(selected, previous=previous)
    return selected


def freeze(settings, *, previous=None, override=''):
    # Legacy saved overrides have no explicit user action for this turn. Only
    # restore configured values. Interactive selections go through for_model.
    override = model_id(override)
    if override and override not in [settings.get('model'), *(settings.get('models') or [])]:
        raise ValueError('旧会话中的模型已不在当前服务商配置中，请重新选择本次模型')
    item = identity(for_model(settings, override) if override else settings)
    _validate_previous(previous)
    if previous and previous.get('identity') != item.public():
        raise ValueError('续跑和重试须使用原任务的服务商与模型。请在新一轮生成前选择模型。')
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
        # Publish the complete identity exactly once. Another worker may win
        # publication, but must never read an empty or partially written file.
        pending = audit_dir / (uuid4().hex[:12]+'.tmp')
        try:
            with pending.open('x', encoding='utf8') as f:
                json.dump(task, f, ensure_ascii=False, indent=2)
            try:
                if os.name=='nt':
                    pending.rename(manifest)
                else:
                    os.link(pending,manifest)
            except FileExistsError:
                pass
        finally:
            pending.unlink(missing_ok=True)
    if json.loads(manifest.read_text(encoding='utf8')) != task:
        raise ValueError('task audit manifest changed')
    governor = options.pop('request_governor', None)
    options.setdefault('max_retries', 3)
    if governor is not None and (not settings.get('_receipt') or options['max_retries'] != 1):
        raise ValueError("governed research requires one attempt per candidate")
    options.setdefault('temperature', settings.get('temperature') if settings.get('temperature') is not None else .7)

    class BoundClient(OpenAICompatClient):
        def chat(self, system, user, **options):
            if governor is not None:
                governor.acquire(settings['_receipt'])
            return super().chat(system, user, **options)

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
                              error_type=type(exc).__name__,
                              http_status=getattr(exc,'response_http_status',None) or getattr(exc,'code',None),
                              partial_response=getattr(exc,'partial_response',None),
                              retry_after_s=retry_delay(exc,None), outcome='unknown' if not getattr(exc,'code',None) else 'http_error')
                raise
            finally:
                record['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
                if governor is not None:
                    governor.finish(record['http_status'], record.get('retry_after_s'))
                with (audit_dir / (attempt + '.json')).open('x', encoding='utf8') as f:
                    json.dump(record, f, ensure_ascii=False, indent=2)

    result = BoundClient(api_key=settings['api_key'], base_url=frozen.endpoint,
                         model=frozen.requested_model, **options)
    result.task = task
    result.identity = frozen.public()
    result.stage = stage
    result.current_model = frozen.requested_model
    return result
