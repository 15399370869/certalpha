"""The only bridge from a reviewed loss to a single, isolated development experiment."""
from __future__ import annotations

from datetime import datetime,timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from economic_inputs import digest
from economic_study import verify,ledger_finding

ROOT=Path(__file__).resolve().parents[2]
EXPERIMENTS=Path('certalpha_runs/simulation_dashboard/iteration_trials')
SNAPSHOT='mining_inputs_1212_v1'
SNAPSHOT_SHA='6fcf6b6b8e413d6f85e6c78857a0fdaccbd51da7f826a812e1ababddc6ce50e9'
CONFIG=dict(schema='attribution-revision/v1',universe='hs300',source='csmar',
            warmup='2021-09-01',screen_start='2022-01-01',screen_end='2022-12-30',
            test_start='2023-01-16',end='2023-07-31',horizon=5,top_n=30,cash_warmup=True,
            screen='workspace_prescreen@3.0.0',costs='portfolio_execution@6.0.0',
            timing='next_open',budget=1,lag=5,min_days=60,alpha=.05,
            training_diagnostic='one_way_target_replacements_excluding_initial')


def propose(bundle):
    from certalpha import research_subagents as agents
    verify(bundle)
    report=bundle['report']
    finding=ledger_finding(report)
    if not finding or bundle['study']['verified_finding']!=finding:
        raise ValueError('没有可核实的历史成本扣减，未启动迭代')
    ctx=report['replay_context']
    if (type(ctx.get('direction'))!=int or ctx['direction'] not in (-1,1)
            or not ctx.get('expression') or len(ctx['expression'])>256):
        raise ValueError('无法复现母因子或原方向')
    ref=digest(bundle)
    # Never forward the post-period returns, the choice of a winning stock, or model prose.
    child,payload=agents.unpack('factor-iteration',dict(parentRef=ref,factor=dict(
        memory_mode='branch',expression=ctx['expression'],selection_receipt=ref,
        research_intent='verified_execution_debit',data_source='csmar',universe='hs300')))
    proposal=agents.propose_execution_revision(child,payload,verified_finding=finding)
    return dict(**proposal,direction=ctx['direction'])


def trial_id(proposal):
    # Neither a new model run nor a changed report name replenishes a development budget.
    return digest(dict(mother=proposal['canonical'],direction=proposal['direction'],action='retention_buffer',
                  snapshot=SNAPSHOT_SHA,buffer=5,config=CONFIG))


def plan_for(bundle):
    from scripts import mining_campaign as campaign
    from scripts import validation_study as v
    from scripts.mining_inputs import sha
    proposal=propose(bundle)
    v.check_window(CONFIG['warmup'],CONFIG['end'])
    if (CONFIG['end']>=v.DEFAULT_HOLDOUT_START
            or CONFIG['screen']!=v.default_protocol_ref('prescreen')
            or CONFIG['costs']!=v.default_protocol_ref('portfolio')
            or sha(ROOT/'certalpha_runs'/SNAPSHOT/'data.json')!=SNAPSHOT_SHA):
        raise ValueError('登记快照、开发期或执行协议发生变化')
    files=campaign.code()
    for f in ['certalpha/followup_runner.py','certalpha/research_subagents.py','certalpha/external_factor_registry.py',
              'certalpha/paired_style.py','certalpha/style_exposures.py','certalpha/style_attribution.py',
              'scripts/simulation_dashboard/economic_iteration.py','scripts/simulation_dashboard/run_economic_trial.py']:
        files[f]=sha(ROOT/f)
    return dict(trial=trial_id(proposal),origin=digest(bundle),proposal=proposal,config=CONFIG,
                code=files,snapshot=SNAPSHOT,data_sha256=SNAPSHOT_SHA,report_sha256=bundle['report']['report_sha256'])


def write_once(path,doc):
    def scalar(v):
        if isinstance(v,np.generic):
            return v.item()
        raise TypeError(type(v).__name__)
    data=json.dumps(doc,ensure_ascii=False,sort_keys=True,allow_nan=False,default=scalar).encode()
    with path.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return sha256(data).hexdigest()


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


def result(project,bundle):
    proposal=propose(bundle)
    trial=trial_id(proposal)
    folder=Path(project)/EXPERIMENTS/trial
    if not folder.exists():
        return None
    if not (folder/'receipt.json').is_file():
        return dict(state='RESERVED',trial=trial,reason='试验已登记，尚无完整收据。不能重复执行。')
    receipt=json.loads((folder/'receipt.json').read_bytes())
    if (receipt['trial']!=trial or not {'plan.json','result.json'}<=set(receipt['files'])
            or any(Path(f).is_absolute() or '..' in Path(f).parts or not (folder/f).resolve().is_relative_to(folder.resolve())
                   or _hash(folder/f)!=expected
                   for f,expected in receipt['files'].items())):
        raise ValueError('实验材料不完整或已改变')
    plan=json.loads((folder/'plan.json').read_bytes())
    out=json.loads((folder/'result.json').read_bytes())
    if (plan['trial']!=trial or plan['config']!=CONFIG or plan['proposal']['canonical']!=proposal['canonical']
            or plan['data_sha256']!=SNAPSHOT_SHA or plan['proposal']['direction']!=proposal['direction']
            or plan['proposal']['buffer']!=5 or plan['proposal']['budget']!=1 or plan['snapshot']!=SNAPSHOT
            or out['plan_sha256']!=digest(plan) or out['formal'] is not False or out['trial']!=trial
            or out['state'] not in ('SCREEN_FAILED','REVIEW_ONLY','NO_ADVANCE','BLOCKED')):
        raise ValueError('实验身份、预算或协议不匹配')
    if out['state']!='BLOCKED':
        if not {'ledger/trial_events.jsonl','screen.json','paired_styles.csv'}<=set(receipt['files']):
            raise ValueError('缺少试验记录或预筛材料')
        events=[json.loads(t) for t in (folder/'ledger/trial_events.jsonl').read_text('utf-8').splitlines() if t]
        attempts=[e for e in events if e['event_type']!='icir_observed']
        screen=json.loads((folder/'screen.json').read_bytes())
        if (len(attempts)!=1 or attempts[0]['trial_id']!=out['ledger_id']
                or any(e['campaign_id']!=trial or e['protocol_hash']!=digest(CONFIG)
                       or e['ast_hash']!=digest(proposal['canonical']) for e in events)
                or any(out.get(k)!=v for k,v in screen.items()) or screen['style']['daily_sha256']!=receipt['files']['paired_styles.csv']
                or screen['screen']['passed']!=(out['state']!='SCREEN_FAILED')):
            raise ValueError('试验次数、预筛记录与结果不一致')
        if out['state']=='SCREEN_FAILED' and {'baseline.json','augmented.json'}&set(receipt['files']):
            raise ValueError('预筛失败后不允许进入配对成交')
        if out['state']!='SCREEN_FAILED' and not {'baseline.json','augmented.json'}<=set(receipt['files']):
            raise ValueError('配对成交账本缺失')
    return dict(**out,origin=plan['origin'],reused=plan['origin']!=digest(bundle))


def start(project,key):
    """Foreground, bounded worker. Never share the production trial ledger or a model session."""
    if Path(project).resolve()!=ROOT:
        raise ValueError('开发快照不在当前工作区')
    import economic_store
    bundle=economic_store.read(project,key)
    existing=result(project,bundle)
    if existing:
        return existing
    worker=Path(__file__).with_name('run_economic_trial.py')
    subprocess.run([sys.executable,str(worker),key,trial_id(propose(bundle))],cwd=ROOT,timeout=600,
                   stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
    saved=result(project,bundle)
    if not saved:
        raise ValueError('开发实验未能登记，请核对开发快照和预筛协议')
    return saved


def target_diagnostic(signal,cfg,buffer):
    """Training-only target counts. They are never realized turnover or a second trial."""
    from certalpha.followup_runner import buffered
    raw=signal.rank(axis=1,pct=True)
    adjusted=buffered(raw,cfg,buffer)
    previous=None
    changes=[]
    n=cfg['top_n']
    for day in raw.index[::cfg['horizon']]:
        current=[set(s.loc[day].dropna().nlargest(n,keep='first').index) for s in (raw,adjusted)]
        if any(len(names)!=n for names in current):
            raise ValueError('预筛期目标名额不足，不能改动持仓数')
        if previous:
            changes.append(dict(signal=str(day.date()),baseline=len(current[0]-previous[0]),
                                augmented=len(current[1]-previous[1])))
        previous=current
    if not changes:
        raise ValueError('可比较的调仓次数不足')
    return dict(rebalances=len(changes),slots=len(changes)*n,
                baseline=sum(d['baseline'] for d in changes),augmented=sum(d['augmented'] for d in changes),
                by_date=changes)


def _screen(plan,folder,ledger,attempt):
    from scripts import mining_campaign as campaign,validation_study as v
    from certalpha.paired_style import signal_styles
    from certalpha.followup_runner import buffered,replay
    from certalpha.mining_review import attribution
    from certalpha.mining_increment import bound,net_series
    from certalpha.statistical_validation import InferencePolicy
    cfg=plan['config']
    parent=plan['proposal']
    cache=ROOT/'certalpha_runs'/plan['snapshot']
    if cfg!=CONFIG or _hash(cache/'data.json')!=plan['data_sha256']:
        raise ValueError('注册后的开发协议或输入版本发生变化')
    panel,industry,cap,data=campaign.development_inputs(cache)
    if (data['start']!=cfg['warmup'] or data['end']!=cfg['end'] or data['universe']!='hs300'
            or data['universe_type']!='point_in_time' or data['end']>=v.DEFAULT_HOLDOUT_START
            or not panel['universe_member'].isin([True,False]).all().all()):
        raise ValueError('非历史成分或开发窗口越界')
    h=cfg['horizon']
    train=panel.loc[:cfg['screen_end']]
    screen=train.loc[cfg['screen_start']:].iloc[:-h]
    member=screen['universe_member'].eq(True)
    binding=v.bind_protocol(cfg['screen'],universe_id=cfg['universe'],universe_type=data['universe_type'],
        data_source='csmar',date_start=cfg['screen_start'],date_end=cfg['screen_end'],
        code_hash=digest(plan['code']),data_hash=plan['data_sha256'])
    x=(v.signal(parent['expression'],train)*parent['direction']).loc[screen.index].where(member)
    y=v.labels(train,h).loc[screen.index]
    pre,_=v.prescreen_with_ic(lambda _:x,screen,y,
                thresholds=v.prescreen_thresholds_from_binding(binding),info_metrics=False,universe_mask=member)
    if math.isfinite(pre.icir):
        ledger.append_observation('economic_retention',float(pre.icir),family_id='attribution_repair',
                                  trial_id=attempt,protocol_hash=digest(cfg),
                                  campaign_id=plan['trial'],ast_hash=digest(parent['canonical']))
    out=dict(screen=dict(passed=bool(pre.passed),rankic=float(pre.mean_rankic),icir=float(pre.icir),
            failures=list(pre.failures),coverage=float(pre.coverage),turnover=float(pre.turnover),
            start=str(screen.index[0].date()),end=str(screen.index[-1].date()),days=len(screen),
            thresholds=binding['protocol']['thresholds']))
    # Pre-specified descriptive test on training only. Never substitute snapshot total cap for float cap.
    out['targets']=target_diagnostic(x,cfg,parent['buffer'])
    style,_=signal_styles({'parent':x},y,member,ROOT/'data_csmar',folder=folder)
    out['style']=style
    write_once(folder/'screen.json',out)
    if not pre.passed:
        return dict(**out,state='SCREEN_FAILED',reason='预筛未通过，保留本次失败并停止配对成交检验。')
    test=panel.loc[cfg['test_start']:cfg['end']]
    raw=(v.signal(parent['expression'],panel)*parent['direction']).loc[test.index]
    raw=raw.where(test['universe_member'].eq(True)).rank(axis=1,pct=True)
    scores=dict(baseline=raw,augmented=buffered(raw,cfg,parent['buffer']))
    if not scores['baseline'].notna().equals(scores['augmented'].notna()):
        raise ValueError('候选与母因子股票池不一致')
    execution=panel.copy(deep=False)
    execution.attrs=json.loads((cache/'attrs.json').read_bytes())
    def checkpoint(name,fn):
        port=fn()
        write_once(folder/name,port)
        return port
    ports=replay(plan,execution,test,json.loads((cache/'events.json').read_bytes()),scores,checkpoint)
    start=str(test.index[0].date())
    results=v.study.paired_execution(ports,evaluation_start=start)
    parts=attribution(ports)
    if not parts or abs(parts['net']-parts['gross']-parts['saved'])>1e-9:
        raise ValueError('增量归因未对账')
    base,child=results['baseline'],results['augmented']
    change=net_series(ports['augmented'],start)-net_series(ports['baseline'],start)
    uncertainty=bound(change,InferencePolicy(horizon=h,lag=cfg['lag'],alpha=cfg['alpha'],min_obs=cfg['min_days']))
    improves=(child['turnover']<base['turnover'] and parts['saved']>0 and parts['net']>0
              and child['drawdown']<=base['drawdown'])
    ok=improves and uncertainty['lower']>0 and not uncertainty.get('degenerate')
    return dict(**out,state='REVIEW_ONLY' if ok else 'NO_ADVANCE',metrics=results,cost=parts,hac_bp=uncertainty,
                reason='达到开发复核条件，不能自动准入。' if ok else '节约成本、收益增量、回撤或不确定性条件未同时通过。')


def execute(project,key):
    """Called exclusively in the isolated worker (the lock path must be set before import)."""
    import economic_store
    bundle=economic_store.read(project,key)
    plan=plan_for(bundle)
    folder=ROOT/EXPERIMENTS/plan['trial']
    if Path(project).resolve()!=ROOT or folder.exists():
        raise ValueError('该预算已锁定或工作区不同')
    if 'certalpha.trial_ledger' in sys.modules or 'certalpha._paths' in sys.modules:
        # Worker sets the dedicated root before importing any CertAlpha modules.
        from certalpha._paths import LOCKS_DIR
        if Path(LOCKS_DIR).resolve()!=(folder/'ledger').resolve():
            raise ValueError('试验台账没有隔离')
    if Path(os.environ.get('CERTALPHA_LOCKS','')).resolve()!=(folder/'ledger').resolve():
        raise ValueError('试验台账路径不一致')
    folder.mkdir(parents=True,exist_ok=False)
    write_once(folder/'plan.json',plan)
    ledger_id=None
    try:
        from certalpha import trial_ledger as ledger
        if Path(ledger.LOCKS_DIR).resolve()!=(folder/'ledger').resolve():
            raise ValueError('台账绑定错误')
        ledger_id=ledger.increment(label='verified_execution_debit',factor_id='economic_retention',
                family_id='attribution_repair',protocol_hash=digest(CONFIG),campaign_id=plan['trial'],
                ast_hash=digest(plan['proposal']['canonical']),trial_kind='exploration',
                selection_reason='仅改变目标名单排名缓冲，保留成本与其他执行约束')
        out=_screen(plan,folder,ledger,ledger_id)
        if ledger.read_count()!=1:
            raise ValueError('试验计数不一致')
    except Exception as exc:
        # Preserve failures, never top up a spent slot. The UI shows the stopping stage.
        out=dict(state='BLOCKED',error=type(exc).__name__,
                 reason='研究阻断，保留登记和已有材料。'+str(exc)[:200])
        if (folder/'screen.json').is_file():
            out.update(json.loads((folder/'screen.json').read_bytes()))
    out.update(trial=plan['trial'],plan_sha256=digest(plan),ledger_id=ledger_id,formal=False,
               finished_at=datetime.now(timezone.utc).isoformat())
    write_once(folder/'result.json',out)
    files={p.relative_to(folder).as_posix():_hash(p) for p in folder.rglob('*') if p.is_file() and not p.name.endswith('.lock')}
    write_once(folder/'receipt.json',dict(trial=plan['trial'],files=files))
    return out
