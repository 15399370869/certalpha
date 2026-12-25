"""Bounded, replayable proposal batches for the four registered research families."""
import ast
import hashlib
import json
import os
from pathlib import Path
import time
from uuid import uuid4

from .llm_adapter import LLMCancelled

# Window bounds belong to this protocol only. No execution of model code.
FAMILIES = {
    'residual': ('低残差波动', ('specific', 'market_resid'), (30, 40, 60, 80)),
    'downside': ('下行波动不对称', ('downside', 'asymmetry'), (10, 20, 30, 40, 60)),
    'liquidity': ('低波动与成交额交互', ('liquid_lowvol', 'illiquid_lowvol'), (10, 20, 30, 40, 60)),
    'reversal': ('放量或缩量确认反转', ('highvol_reversal', 'lowvol_reversal'), (3, 5, 10, 15, 20))
}
SYSTEM = ('沪深300短期选股。T日收盘信号，次日开盘到第5日收盘。仅在指定公式中选择三个不同的高分买入信号，'
          'specific为剔除市场和行业后的负残差波动，market_resid只剔除市场。downside为负下行波动，'
          'asymmetry为上行减下行。liquid与illiquid分别给低波动与成交额的乘积正、负权重，'
          'highvol与lowvol分别给反转与相对成交量的乘积正、负权重，均保留两个标准化主效应。'
          '分别写一条可证伪的经济假设。不得新增字段、改方向或使用其他窗口。'
          '只输出JSON对象 {"factors":[{"expression":"函数名(整数窗口)",'
          '"direction":1,"hypothesis":"一句简短中文假设"}]}。')


def menu(family):
    _, names, windows = FAMILIES[family]
    return [f'{name}({n})' for name in names for n in windows]


def validate(family, item):
    if not isinstance(item, dict) or set(item) != {'expression', 'direction', 'hypothesis'}:
        raise ValueError('fields')
    if type(item['direction']) is not int or item['direction'] != 1:
        raise ValueError('direction')
    if not isinstance(item['hypothesis'], str) or not 1 <= len(item['hypothesis'].strip()) <= 160:
        raise ValueError('hypothesis')
    s = item['expression']
    if not isinstance(s, str) or not 1 <= len(s) <= 80:
        raise ValueError('length')
    try:
        node = ast.parse(s.strip(), mode='eval').body
    except (SyntaxError, ValueError):
        raise ValueError('syntax') from None
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in FAMILIES[family][1] and not node.keywords
            and len(node.args) == 1 and isinstance(node.args[0], ast.Constant)
            and type(node.args[0].value) is int and '#' not in s):
        raise ValueError('operator')
    canonical = f'{node.func.id}({node.args[0].value})'
    if canonical not in menu(family):
        raise ValueError('window')
    return canonical


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def once(path, obj):
    """Publish only fully written receipts. Concurrent writers never replace one."""
    tmp = path.with_suffix('.' + uuid4().hex + '.tmp')
    try:
        tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding='utf8')
        if os.name == 'nt':
            os.rename(tmp, path)  # Windows rename never replaces an existing file
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def classify(exc):
    code = getattr(exc, 'http_status', getattr(exc, 'code', None))
    code = code if type(code) is int else None
    kind = getattr(exc, 'failure_type', type(exc).__name__)
    if getattr(exc, 'partial_response', False) or getattr(exc, 'truncated', False):
        return 'incomplete', code, False
    if code == 429:
        return 'rate_limit', code, True
    if code in (408, 502, 503, 504):
        return 'temporary', code, True
    if code and code >= 400:
        return 'http', code, False
    if kind in ('TimeoutError', 'timeout'):
        return 'timeout', code, False  # outcome unknown, never silently resubmit
    if kind in ('URLError', 'ConnectionError', 'ConnectionResetError'):
        return 'transport', code, False
    return ('invalid_response' if kind in ('ValueError','KeyError','JSONDecodeError') else 'provider'), code, False


def request(folder, family, client, seed, sleep=time.sleep, *, review=None):
    """Same slot + prompt + provider must replay exactly after a restart."""
    folder = Path(folder)
    user = f'批次{seed}，方向{FAMILIES[family][0]}，可选公式：' + ', '.join(menu(family))
    system=SYSTEM
    context=[]
    if review is not None:
        from .proposal_review import batch_prompt,digest as fingerprint
        system=batch_prompt(SYSTEM,review)
        context=[fingerprint(review)]
        if 'task' in review:
            task=review['task']
            if not task['permitted'] or not task['limit']:
                raise ValueError('没有可用预算')
            user=(f"批次{seed}，方向{FAMILIES[family][0]}，研究目标{task['objective']}，"
                  f"只提交{task['limit']}个候选，可选公式：" + ', '.join(task['allowed']))
    binding = digest(json.dumps([system, user, client.model, client.base_url, client.temperature,
                                 client.max_tokens, client.timeout_s,*context], ensure_ascii=False))
    if client.max_retries != 1:
        raise ValueError('重试仅由批次控制')
    for attempt in (1, 2):
        prefix = folder / f'{family}-{seed}-{attempt}'
        reserved, result = prefix.with_suffix('.start'), prefix.with_suffix('.response')
        if result.exists():
            record = json.loads(result.read_bytes())
            if record['binding'] != binding or digest(record.get('text','')) != record['sha256']:
                raise ValueError('响应或请求指纹变化')
        else:
            if reserved.exists():
                raise ValueError('上次请求结果未知，禁止自动重复提交')
            once(reserved, dict(binding=binding, started=time.time()))
            start = time.monotonic()
            record = dict(binding=binding, model=client.model, attempt=attempt)
            try:
                raw = client.chat(system, user)
                if client.api_key and client.api_key in raw:
                    raise ValueError('sensitive')
                record.update(text=raw, retry=False)
            except LLMCancelled:
                raise
            except Exception as exc:
                error, status, retry = classify(exc)
                record.update(error=error, status=status, retry=retry)
            record.update(sha256=digest(record.get('text','')), seconds=round(time.monotonic()-start, 3))
            once(result, record)
        if not record['retry'] or attempt == 2:
            break
        if not prefix.with_name(f'{family}-{seed}-2.response').exists():
            sleep(2 * attempt)
    return record


def parse(family, response, budget=3, *, review=None):
    reason = response.get('error')
    limit=(review or {}).get('task',{}).get('limit',budget)
    items = []
    if not reason:
        try:
            obj = json.loads(response['text'])
            if not isinstance(obj, dict) or set(obj) != {'factors'} or not isinstance(obj['factors'], list):
                raise ValueError
            items = obj['factors']
            if len(items) > limit:
                reason, items = 'overflow', []
        except (ValueError, KeyError, TypeError):
            reason = 'parse'
    seen, rows = set(), []
    for j in range(budget):
        try:
            if j>=limit:
                raise ValueError('budget_skipped')
            if j >= len(items):
                raise ValueError(reason or 'missing')
            item = items[j]
            if review is not None:
                from .proposal_review import bind_batch
                if not isinstance(item,dict):
                    raise ValueError('review_missing')
                factor={k:v for k,v in item.items() if k!='review'}
                expr=validate(family,factor)
                item=dict(factor,proposal_review=bind_batch(item,review,expr))
            else:
                expr = validate(family,item)
            if expr in seen:
                raise ValueError('duplicate')
            seen.add(expr)
            rows.append(dict(item, expression=expr))
        except ValueError as exc:
            rows.append(dict(error=str(exc)))
    return rows
