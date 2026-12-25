"""Compile a verified next-round card to a bounded development replay."""
from . import mining_proposals as mp
from . import mining_workbench as mw
from .next_hypotheses import ALPHA, digest, next_round

PORTFOLIO = {'matched_turnover', 'cost_mix', 'selection', 'substitute',
             'drawdown_change', 'turnover_change', 'dilution'}
MENU = {x for family in mp.FAMILIES for x in mp.menu(family)}


def choose(items, predicate):
    matches = [x for x in items if predicate(x)]
    if len(matches) != 1:
        raise ValueError('没有唯一匹配的已核验证据，请刷新验证中心')
    return matches[0]


def compile_plan(study, proposal, ref):
    from scripts import mining_campaign as campaign
    from scripts.mining_inputs import sha
    from scripts import validation_study as v
    parent = study['plan']
    report = next_round(study)
    card = choose(report['proposals'], lambda x: x['id']==proposal)
    ev = choose(card['evidence'], lambda x: x['ref']==ref)
    reason, expr = card['reason'], ev['formula']
    if reason not in ALPHA | PORTFOLIO:
        raise ValueError('该假设尚无执行协议')
    if reason in {'weak_signal','stability'}:
        def match(x):
            key = x.get('id') or f"{x['route']}/{x['seed']}/{x['ordinal']+1}"
            return x['status']=='rejected' and key==ref and x.get('expression')==expr
        row = choose(study['attempts'], match)
    else:
        row = choose(parent['candidates'], lambda x:x['run']==ref and x['expression']==expr)
    direction = row['direction']
    if direction not in (-1,1) or (expr not in MENU and reason not in {'weak_signal','stability'}):
        raise ValueError('无法复现原方向或母因子')
    v.check_window(parent['warmup'],parent['end'])
    if (not parent['warmup']<=parent['screen_start']<parent['screen_end']<parent['test_start']<
            parent['end']<v.DEFAULT_HOLDOUT_START or parent['horizon']!=5 or parent['universe']!='hs300'
            or not parent['pool'] or parent['costs']!='portfolio_execution@6.0.0'):
        raise ValueError('开发窗口、基准或执行协议不适用')
    snap = choose(mw.snapshots(), lambda s:
        s['id']==parent.get('inputs',s['id']) and s['sha']==parent.get('data_sha256',s['sha'])
        and mw.read(mw.RUNS/s['id']/'data.json')['panel_sha256']==study['data']['panel_sha256'])
    code = campaign.code()
    for name in ('followup','followup_runner','next_hypotheses'):
        code[name+'.py'] = sha(mw.ROOT/'certalpha'/(name+'.py'))
    config = {k:parent[k] for k in ('warmup','screen_start','screen_end','test_start','end',
                                      'horizon','top_n','pool','costs','screen','universe')}
    config.update(cash_warmup=bool(parent.get('cash_warmup')),timing='次日开盘',industry='P0218 一级',
                  thresholds=study['data']['thresholds'])
    rules = dict(alpha=.05,lag=5,max_extra_drawdown=0,max_extra_turnover=0,min_bp=0,min_rankic=0)
    rules.update(parent.get('increment_rules',{}))
    rules['comparisons'] = max(rules.get('comparisons',1), 6*sum(len(c['evidence']) for c in report['proposals']))
    rules.update(min_days=60)
    x = expr if direction==1 else '-('+expr+')'
    n = expr.split('(')[-1].rstrip(')')
    mother = ('market_resid('+n+')' if x.startswith('specific(') else
              'z(反转'+n+') + z(相对成交量20)' if 'reversal(' in x else
              'z(低波动'+n+') + z(log均额'+n+')' if 'liquid_lowvol(' in x else '低波动('+n+')')
    pool = 'A = mean(rank(基准池各项))'
    b = 'mean(rank(基准池各项), rank('+x+'))'
    smooth = 'mean5(rank('+x+'))'
    methods = {
        'weak_signal': ('rank('+x+')','行业内 rank('+x+')',dict(min_group=5,missing='剔除')),
        'stability': (x,smooth,dict(window=5,block=10,draws=100000,seed=1731)),
        'prediction': (b,'mean(rank(基准池各项), rank('+smooth+'))',dict(window=5)),
        'conditional': ('mean(rank(基准池各项), rank('+mother+'))',
                        '等权加入 rank(OLS残差('+x+' | 基准池, '+mother+', 行业, log市值, β60))',dict(beta=60)),
        'matched_turnover': ('EMA(A)',b,dict(half_lives=[1,3,5,10],tolerance=.05,
                              calibration='仅按预筛期每5日等权目标组合换手差最小选择，平局取短')),
        'substitute': ('mean(rank(基准池各项), rank('+mother+'))',b,{}),
        'selection': (pool,b,{}),
        'cost_mix': ('按 B 各成交额组持仓数匹配 A',b,dict(groups=5,amount='训练段日均成交额',tolerance=.05)),
        'turnover_change': ('A0 原基准池','B 原持仓排名缓冲',dict(buffer=5,B=b)),
        'drawdown_change': ('A0 原基准池','(A + B) / 2',dict(A=pool,B=b,candidate_weight=.5/(len(config['pool'])+1))),
        'dilution': (pool,'(A + B) / 2',dict(B=b,candidate_weight=.5/(len(config['pool'])+1)))}
    control,child,params = methods[reason]
    return dict(version='followup/1.3',scope='已使用开发区间复测，不能作为独立确认或入池依据',
                source=report['source'],proposal=proposal,evidence=ev,reason=reason,
                hypothesis=card['hypothesis'],change=card['treatment'],metric=card['metric'],
                minimum=card['minimum'],unit=card['unit'],direction=direction,params=params,
                track=card['track'],
                control=control,child=child,config=config,rules=rules,snapshot=snap,code=code)


def parent(identifier):
    from .validation_study_metrics import read_study
    if not isinstance(identifier,str) or not mw.ID.fullmatch(identifier):
        raise ValueError('母实验编号错误')
    root = mw.RUNS/'validation_studies'
    folder = root/identifier
    if folder.is_symlink() or folder.resolve().parent!=root.resolve():
        raise ValueError('母实验目录不合法')
    return read_study(folder)


def folder_for(key):
    import re
    if not isinstance(key,str) or not re.fullmatch('[a-f0-9]{64}',key):
        raise ValueError('子实验编号错误')
    root = mw.RUNS/'followup_experiments'
    folder = root/key
    if folder.is_symlink() or folder.resolve().parent!=root.resolve():
        raise ValueError('子实验目录不合法')
    return folder


def inspect(folder, live):
    plan = mw.read(folder/'plan.json')
    if digest(plan)!=folder.name:
        raise ValueError('子实验登记指纹不符')
    progress = folder/'progress.json'
    status = mw.read(progress) if progress.exists() else dict(state='registered',step='已生成，等待手动启动')
    result = None
    if (folder/'result.json').exists():
        record = mw.read(folder/'result.json')
        result = record['result']
        if record['digest']!=digest([folder.name,result]):
            raise ValueError('实验结果指纹不符')
        for arm,sha in result.get('journals',{}).items():
            if arm not in ('baseline','augmented','original','unmodified','common'):
                raise ValueError('未知账本')
            saved = mw.read(folder/(arm+'.json.checkpoint'))
            if digest(saved)!=sha:
                raise ValueError('成交账本已变化')
        status = dict(state='completed',step=result['decision'])
    elif live==folder.name:
        status['state']='running'
    elif status['state']=='running':
        status.update(state='interrupted',step='进程中断，可从已核验的成交断点恢复')
    return dict(id=folder.name,plan=plan,result=result,**status)


def catalog(study):
    if not mw.ID.fullmatch(study):
        raise ValueError('实验编号错误')
    jobs,invalid = [],0
    live = mw.active()
    for f in (mw.RUNS/'followup_experiments').glob('*/plan.json'):
        try:
            job = inspect(folder_for(f.parent.name),live)
            if job['plan']['source']['study']==study:
                jobs.append(job)
        except (OSError,ValueError,KeyError,TypeError):
            invalid += 1
    return dict(jobs=jobs,invalid=invalid)


def verify(folder):
    plan = inspect(folder,None)['plan']
    rebuilt = compile_plan(parent(plan['source']['study']),plan['proposal'],plan['evidence']['ref'])
    if digest(rebuilt)!=folder.name:
        raise ValueError('母实验、代码、协议或快照已变化，请重新生成')
    if plan['reason']=='matched_turnover':
        # A code-only re-registration cannot resolve missing settlement evidence.
        for path in (mw.RUNS/'followup_experiments').glob('*/result.json'):
            if path.parent==folder:
                continue
            old=inspect(folder_for(path.parent.name),None)
            prev=old['plan']
            if (prev['reason']=='matched_turnover' and prev['snapshot']['sha']==plan['snapshot']['sha']
                    and prev['evidence']['formula']==plan['evidence']['formula']
                    and prev['config']==plan['config'] and '非整股' in (old['result'].get('blocked') or '')):
                raise ValueError('同一快照的换手对照仍缺非整股结算凭证，请先补证并核验新快照')
    return plan


def handle(action,body):
    if not isinstance(body,dict):
        raise ValueError('参数无效')
    if action=='compile' and set(body)=={'study','proposal','ref'}:
        plan = compile_plan(parent(body['study']),body['proposal'],body['ref'])
        folder = folder_for(digest(plan))
        with mw._LOCK:
            folder.mkdir(parents=True,exist_ok=True)
            if not (folder/'plan.json').exists():
                mp.once(folder/'plan.json',plan)
            return inspect(folder,mw.active())
    if action not in ('start','resume') or set(body)!={'id'}:
        raise ValueError('只接受已登记的实验编号')
    from . import autoresearch_web as ar
    folder = folder_for(body['id'])
    with mw._LOCK, mw.file_lock(mw.RUNS/'workspace/autoresearch-active.json') as acquired:
        if not acquired or mw.active() or ar._active():
            raise ValueError('已有研究运行中')
        allowed = ('registered',) if action=='start' else ('failed','interrupted')
        if inspect(folder,None)['state'] not in allowed:
            raise ValueError('当前状态不允许该操作')
        verify(folder)
        return mw.spawn_worker(folder,'certalpha.followup_runner',[folder.name])
