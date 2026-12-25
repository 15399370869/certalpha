"""Local V1.1 incremental studies. Registration never initiates model calls."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys
from threading import Lock
from uuid import uuid4

from . import mining_proposals as mp
from .evaluation_access import _pid_alive
from .task_control import file_lock

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/'certalpha_runs'
ID = re.compile(r'[0-9]{8}T[0-9]{6}Z_[a-f0-9]{8}')
INPUT = re.compile(r'mining_inputs_[a-zA-Z0-9_-]{1,64}')
_LOCK = Lock()
_children = {}


def read(path):
    return json.loads(path.read_bytes())


def state(folder, **values):
    tmp = folder/(uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(values,ensure_ascii=False),'utf8')
    tmp.replace(folder/'progress.json')


def directory(identifier):
    if not isinstance(identifier,str) or not ID.fullmatch(identifier):
        raise ValueError('实验编号无效')
    parent = RUNS/'mining_campaigns'
    folder = parent/identifier
    if folder.is_symlink() or folder.resolve().parent!=parent.resolve():
        raise ValueError('无效实验目录')
    return folder


def active():
    lock = RUNS/'workspace/mining-active.json'
    if not lock.is_file():
        return None
    rec = read(lock)
    p = _children.get(rec['id'])
    if p is not None and p.pid==rec['pid']:
        return rec['id'] if p.poll() is None else None
    return rec['id'] if _pid_alive(rec['pid']) else None


def provider(choice=None, *, expected=None):
    from .autoresearch_web import provider as current
    from .search_evidence_journal import digest
    public = current(choice, expected=expected)
    if not public:
        return None
    registry = read(RUNS/'workspace/providers.json')
    for name,entry in registry.items():
        if (entry.get('active') and str(entry.get('base_url','')).startswith('https://')
                and public['fingerprint'] == digest([name, public['model'], entry['base_url']])):
            return dict(public,name=name)
    return None


def snapshots():
    from scripts.mining_inputs import sha
    out = []
    for path in sorted(RUNS.glob('mining_inputs_*'),reverse=True):
        if not INPUT.fullmatch(path.name) or path.resolve().parent!=RUNS.resolve() or path.is_symlink():
            continue
        try:
            meta = read(path/'data.json')
            if (meta['universe']=='hs300' and meta['universe_type']=='point_in_time'
                    and meta['start']=='2021-09-01' and meta['end']=='2023-07-31'
                    and meta['industry']['classification_id']=='P0218'
                    and meta['industry']['missing_members']==0 and meta['cap_coverage']>=.95):
                out.append(dict(id=path.name,sha=sha(path/'data.json'),days=meta['days'],
                                coverage=meta['cap_coverage']))
        except (ValueError,KeyError,TypeError,OSError):
            continue
    return out


def register(body, *, preview=False):
    from scripts import mining_campaign as campaign
    from .research_gate import settings
    from .task_llm import model_id
    if (not isinstance(body,dict) or set(body)-{'research_mode','objective','replication_reason','model'}!={
            'hypothesis','families','seed','min_rankic','min_bp','snapshot','provider'}):
        raise ValueError('请核对登记字段')
    note = body['hypothesis']
    if not isinstance(note,str) or not 3<=len(note.strip())<=240:
        raise ValueError('请输入 3 至 240 字的研究假设')
    families = body['families']
    if (not isinstance(families,list) or not 2<=len(families)<=4 or
            not all(isinstance(f,str) and f in mp.FAMILIES for f in families)
            or len(set(families))!=len(families)):
        raise ValueError('请选择至少两个不同方向')
    if type(body['seed']) is not int or not 1<=body['seed']<=99999999:
        raise ValueError('批次种子超出范围')
    for key,maximum in [('min_rankic',1),('min_bp',10000)]:
        x = body[key]
        if type(x) not in (int,float) or not 0<=x<=maximum or not math.isfinite(x):
            raise ValueError('最低增量必须为范围内的非负数')
    src = next((item for item in snapshots() if item['sha']==body['snapshot']),None)
    choice = model_id(body.get('model'))
    if choice and not body.get('provider'):
        raise ValueError('请选择已配置的活动服务商')
    model = (dict(name='',model='',fingerprint='') if preview else
             provider(choice, expected=body['provider']) if choice else provider())
    if not src or not model or (not preview and not choice and model['fingerprint']!=body['provider']):
        raise ValueError('数据快照或活动模型已变化，请刷新')
    web = dict(body,version='1.6',hypothesis=note.strip(),families=[k for k in mp.FAMILIES if k in families],
               provider=model['name'],model=model['model'],provider_hash=model['fingerprint'])
    if choice:
        web['model_selected'] = True
    web.update(settings(body))
    if preview:
        return campaign.register(RUNS/src['id'],web=web,preview=True)
    folder = campaign.register(RUNS/src['id'], web=web)
    from scripts.mining_inputs import sha
    plan = read(folder/'registration.json')
    if plan['data_sha256']!=src['sha']:
        raise ValueError('快照已变化')
    mp.once(folder/'workbench.json',dict(sha=sha(folder/'registration.json')))
    return dict(id=folder.name)


def inspect(folder,live):
    from scripts.mining_inputs import sha
    signature = read(folder/'workbench.json')['sha']
    if sha(folder/'registration.json')!=signature:
        raise ValueError('登记文件已变化')
    plan = read(folder/'registration.json')
    web = plan['web']
    progress = folder/'progress.json'
    current = read(progress) if progress.is_file() else {}
    stage = current.get('state','registered')
    if live==folder.name and stage!='completed':
        stage = 'running'
    elif stage=='running':
        stage = 'interrupted'
    pending = any(not p.with_suffix('.response').exists() for p in folder.glob('*.start'))
    if pending and stage not in ('running','completed'):
        stage = 'unknown'
    answers=[]
    if plan.get('proposal_review') and (folder/'roster.json').is_file():
        from scripts.mining_campaign import proposals
        rows,_=proposals(folder,plan)
        if rows!=read(folder/'roster.json'):
            raise ValueError('提案与原始回执不一致')
        answers=[dict(ref=row['id'],review=row.get('proposal_review'),error=row.get('error'),
                      role=row.get('role'),hypothesis=row.get('hypothesis'),experiment_id=row.get('experiment_id'))
                 for row in rows if row['route']=='llm']
    return dict(id=folder.name,sha=signature,state=stage,step=current.get('step','已登记，等待手动启动'),
                settings=web,review=plan.get('proposal_review'),answers=answers,
                receipts=len(list(folder.glob('*.response'))),
                arms=len(list(folder.glob('*.checkpoint'))))


def catalog():
    jobs = []
    live = active()
    for file in sorted((RUNS/'mining_campaigns').glob('*/workbench.json'),reverse=True):
        if not ID.fullmatch(file.parent.name):
            continue
        try:
            jobs.append(inspect(directory(file.parent.name),live))
        except (OSError,KeyError,TypeError,ValueError):
            jobs.append(dict(id=file.parent.name,state='invalid',step='登记文件不完整，禁止启动'))
    return dict(jobs=jobs,active=live,snapshots=snapshots(),provider=provider(),
                families={k:v[0] for k,v in mp.FAMILIES.items()})


def verify(folder,signature):
    from scripts import mining_campaign as campaign
    from scripts.mining_inputs import sha
    if (read(folder/'workbench.json')['sha']!=signature or sha(folder/'registration.json')!=signature):
        raise ValueError('登记已变化')
    plan = read(folder/'registration.json')
    if not INPUT.fullmatch(plan['inputs']) or not any(
            s['id']==plan['inputs'] and s['sha']==plan['data_sha256'] for s in snapshots()):
        raise ValueError('缺少已登记的数据快照')
    _,plan,inputs = campaign.config(folder.name)
    if sha(RUNS/'d3_real/pool.jsonl')!=plan['pool_sha256']:
        raise ValueError('基准因子池已变化，需新登记')
    sample=campaign.development_inputs(inputs)[:2]
    if not (folder/'roster.json').exists():
        from .research_gate import recheck
        recheck(RUNS,plan,sample=sample)
        model = provider(plan['model']) if plan['web'].get('model_selected') else provider()
        if not model or plan['web']['provider_hash']!=model['fingerprint']:
            raise ValueError('活动模型已变化，无法提交新请求')
    return plan,inputs


def launch(action,body):
    from . import autoresearch_web as ar
    if action not in ('start','resume') or not isinstance(body,dict) or set(body)!={'id','sha'}:
        raise ValueError('操作或参数无效')
    folder = directory(body['id'])
    with _LOCK, file_lock(RUNS/'workspace/autoresearch-active.json') as acquired:
        if not acquired or active() or ar._active():
            raise ValueError('已有研究运行中，请等待完成')
        job = inspect(folder,None)
        allowed = ('registered',) if action=='start' else ('interrupted','failed')
        if job['state'] not in allowed:
            raise ValueError('当前状态不允许该操作，请刷新')
        verify(folder,body['sha'])
        return spawn_worker(folder,'certalpha.mining_workbench',[folder.name,job['sha']])


def spawn_worker(folder,module,args):
    exe = ROOT/'.venv/Scripts/python.exe'
    cmd = [str(exe if exe.exists() else sys.executable),'-X','utf8','-m',module,*args]
    state(folder,state='running',step='启动工作进程')
    proc = subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    _children[folder.name] = proc
    record = RUNS/'workspace/mining-active.json'
    tmp = record.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(pid=proc.pid,id=folder.name)),encoding='utf8')
    tmp.replace(record)
    return dict(id=folder.name)


class Checkpoints:
    def __init__(self,folder,signature,notify):
        self.folder,self.signature,self.notify = folder,signature,notify

    def __call__(self,name,compute):
        from .evaluation_protocol import content_hash
        from .trade_journal import validate_journal
        path = self.folder/(name+'.checkpoint')
        self.notify(('核对断点 · ' if path.exists() else '成交回放 · ')+name[:-5])
        identity = (self.signature,name)
        if not path.exists():
            port = compute()
            validate_journal(port['trade_journal'])
            mp.once(path,dict(port=port,digest=content_hash([identity,port])))
        saved = read(path)
        if saved['digest']!=content_hash([identity,saved['port']]):
            raise OSError('回放断点内容变化')
        return saved['port']


def work(identifier,signature):
    from scripts import mining_campaign as campaign
    folder = directory(identifier)
    stage = '核对登记和快照'
    def notify(step):
        nonlocal stage
        stage = step
        state(folder,state='running',step=step)
    with file_lock(folder/'worker',timeout=1) as acquired:
        if not acquired:
            return
        try:
            plan,inputs = verify(folder,signature)
            if not (folder/'roster.json').exists():
                campaign.propose(folder,plan,notify)
            notify('校验提案与预筛记录')
            campaign.score(folder,plan,inputs,notify=notify,checkpoint=Checkpoints(folder,signature,notify))
            state(folder,state='completed',step='已核验并发布至验证中心')
        except Exception as exc:
            # Do not persist provider response text, credentials or exception payloads.
            state(folder,state='failed',step=f'{stage} 中断（{type(exc).__name__}），请核对模型、版本及回执。')
            raise


if __name__=='__main__':
    work(*sys.argv[1:])
