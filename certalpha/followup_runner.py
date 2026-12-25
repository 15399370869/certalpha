"""Paired replay of a frozen, single-change follow-up. Never calls a provider."""
import sys
import numpy as np
import pandas as pd

from scripts import validation_study as v
from scripts.mining_inputs import load, sha
from . import mining_workbench as mw
from .followup import ALPHA, PORTFOLIO, MENU, digest, folder_for, verify
from .mining_increment import bound, conditional, net_series, arms
from .mining_review import attribution
from .mining_signals import Signals
from .statistical_validation import InferencePolicy


def factor(plan,panel,industry):
    expr = plan['evidence']['formula']
    signals = Signals(panel,industry.loc[panel.index])
    if expr in MENU:
        x,alt,_ = signals.build(expr)
    else:
        x,alt = v.signal(expr,panel),None
    x = (x*plan['direction']).where(signals.members)
    p = plan['params']
    if plan['reason']=='weak_signal':
        def within(row):
            groups = signals.industry.loc[row.name]
            grouped = row.groupby(groups)
            return grouped.rank(pct=True).where(grouped.transform('count')>=p['min_group'])
        child = x.apply(within,axis=1)
    elif 'window' in p:
        child = x.rank(axis=1,pct=True).rolling(p['window']).mean()
    else:
        child = x
    return x,child,alt,signals


def residualize(x,controls,industry):
    rows = []
    for t in x.index:
        fields = pd.concat([s.loc[t] for s in (x,*controls)],axis=1,ignore_index=True)
        fields = fields.replace([np.inf,-np.inf],np.nan).dropna()
        g = industry.loc[t].reindex(fields.index).dropna()
        ranks = fields.loc[g.index].rank(pct=True)
        z = pd.concat([ranks.iloc[:,1:],pd.get_dummies(g,dtype=float)],axis=1).to_numpy()
        y = ranks.iloc[:,0].to_numpy()
        if len(y)<max(30,z.shape[1]+10):
            raise ValueError('可用截面不足')
        fit,_,rank,_ = np.linalg.lstsq(z,y,rcond=None)
        residual = y-z@fit
        if rank<z.shape[1] or residual.std()<1e-9:
            raise ValueError('控制项共线或残差退化')
        rows.append(pd.Series(residual,index=g.index,name=t))
    return pd.DataFrame(rows).reindex_like(x)


def aligned(a,b):
    mask = np.isfinite(a)&np.isfinite(b)
    return dict(baseline=a.where(mask),augmented=b.where(mask))


def calibrate(pair,plan):
    cfg = plan['config']
    def target_turnover(scores):
        train = scores.loc[cfg['screen_start']:cfg['screen_end']].iloc[::cfg['horizon']]
        top = train.rank(axis=1,ascending=False,method='first').le(cfg['top_n'])
        if not top.sum(axis=1).eq(cfg['top_n']).all() or len(top)<2:
            raise ValueError('训练段有效持仓不足')
        return float(top.astype(float).diff().abs().sum(axis=1).sum()/(2*cfg['top_n']))
    a = pair['baseline']
    target = target_turnover(pair['augmented'])
    def ema(k):
        return a.ewm(halflife=k,adjust=False).mean().where(a.notna())
    scores = {str(k):target_turnover(ema(k)) for k in plan['params']['half_lives']}
    k = min(scores,key=lambda k:abs(scores[k]-target))
    return ema(int(k)),dict(half_life=int(k),target=target,training=scores)


def buffered(scores,cfg,buffer):
    result = scores.copy()
    held = []
    for t in scores.index[::cfg['horizon']]:
        row = scores.loc[t].dropna().sort_values(ascending=False,kind='stable')
        keep = row.index[:cfg['top_n']+buffer].intersection(held)
        result.loc[t,keep] += 2
        held = result.loc[t].nlargest(cfg['top_n']).index
    return result


def liquidity_match(a,b,amount,n,groups):
    strata = pd.qcut(amount.dropna().rank(method='first'),groups,labels=False)
    out = a.copy()
    for t in a.index:
        selected = b.loc[t].dropna().nlargest(n).index
        if not selected.isin(strata.index).all():
            raise ValueError('候选缺训练段流动性分组')
        for g,k in strata.loc[selected].value_counts().items():
            names = a.loc[t,strata.index[strata==g]].dropna().nlargest(k).index
            if len(names)!=k:
                raise ValueError('无法匹配成交预算')
            out.loc[t,names] += 2
    return out,strata


def scores_for(plan,panel,industry,cap,idx,details):
    c,r,p = plan['config'],plan['reason'],plan['params']
    x,child,alt,signals = factor(plan,panel,industry)
    base = [v.signal(s['expression'],panel) for s in c['pool']]
    beta = signals.exposures(60,False)[0]
    controls = [*base,np.log(cap.where(cap>0)),beta]
    member = signals.members
    strata = None
    if r in ('weak_signal','stability'):
        pair = aligned(x,child)
        controls.append(x)
    elif r=='conditional':
        controls.append(alt)
        child = residualize(x.loc[idx],controls,industry)
        pair = v.study.paired_scores([a.loc[idx] for a in [*base,alt]],child,member.loc[idx])
    elif r=='prediction':
        valid = member & child.notna() & x.notna()
        pair = aligned(*[v.study.paired_scores(base,y,valid)['augmented'] for y in (x,child)])
    else:
        arms4 = arms(base,x,alt,member)
        a,b = arms4['baseline'],arms4['augmented']
        pair = dict(baseline=a,augmented=b,original=arms4['original'])
        if r=='matched_turnover':
            pair['common']=a
            pair['baseline'],details['calibration']=calibrate(pair,plan)
        elif r=='cost_mix':
            amount = signals.amount.loc[c['screen_start']:c['screen_end']].mean()
            pair['baseline'],strata = liquidity_match(a.loc[idx],b.loc[idx],amount,c['top_n'],p['groups'])
        elif r=='substitute':
            pair['baseline']=arms4['substitute']
        elif r in ('drawdown_change','turnover_change','dilution'):
            pair['unmodified']=b
            if r!='dilution':
                pair['baseline']=pair.pop('original')
            pair['augmented'] = buffered(b.loc[idx],c,p['buffer']) if r=='turnover_change' else (a+b)/2
    return ({k:s.loc[idx] for k,s in pair.items()},child.loc[idx],[s.loc[idx] for s in controls],strata)


def ir_interval(a,b,policy,params):
    values = np.array([a,b],dtype=float)
    n = len(a)
    block = params['block']
    if n<policy.min_obs or not np.isfinite(values).all() or policy.alpha*params['draws']<10:
        raise ValueError('分块区间样本量或尾部抽样不足')
    def gap(x):
        std = x.std(axis=-1,ddof=1)
        if (std<1e-12).any():
            raise ValueError('ICIR 方差退化')
        ir = x.mean(axis=-1)/std
        return ir[1]-ir[0]
    rng = np.random.default_rng(params['seed'])
    draws = []
    for i in range(0,params['draws'],1000):
        starts = rng.integers(n-block+1,size=(min(1000,params['draws']-i),(n+block-1)//block))
        ix = (starts[:,:,None]+np.arange(block)).reshape(len(starts),-1)[:,:n]
        draws.extend(gap(values[:,ix]))
    lo,hi = np.quantile(draws,[policy.alpha/2,1-policy.alpha/2])
    return dict(mean=float(gap(values)),lower=float(lo),upper=float(hi),n=n)


def replay(plan,panel,test,events,scores,checkpoint):
    selected,history,events = v.execution_inputs(panel,test,events)
    cfg = plan['config']
    if cfg['cash_warmup']:
        pause = history['is_suspended'].eq(True)&history['has_market_row'].eq(False)
        missing = history['close'].isna()|history['amount'].isna()|history['volume'].isna()
        if len(history)!=20 or (missing&~pause).any().any():
            raise ValueError('空仓预热数据不足')
        selected = panel.loc[history.index[0]:test.index[-1],selected.columns]
        history = None
    ports = {}
    for arm,s in scores.items():
        if s.count(axis=1).min()<cfg['top_n']:
            raise ValueError('信号不足，不能缩小持仓数')
        def execute():
            return v.run_portfolio_execution(s.loc[:,selected['close'].columns].reindex(selected.index),
                selected,corporate_actions=events,history_panel=history,top_n=cfg['top_n'],
                rebalance_days=cfg['horizon'],protocol_ref=cfg['costs'])
        ports[arm] = checkpoint(arm+'.json',execute)
    return ports


def evaluate_ports(plan,ports,start,policy,strata):
    rules = plan['rules']
    metrics = {}
    for key in ports:
        if key!='baseline':
            row = v.study.paired_execution(dict(baseline=ports['baseline'],augmented=ports[key]),
                                           evaluation_start=start)
            metrics.update(baseline=row['baseline'])
            metrics[key]=row['augmented']
    a,b = metrics['baseline'],metrics['augmented']
    net = {k:net_series(p,start) for k,p in ports.items()}
    change = bound(net['augmented']-net['baseline'],policy,rules['min_bp'])
    dd,turn = b['drawdown']-a['drawdown'],b['turnover']-a['turnover']
    cost = attribution({k:ports[k] for k in ('baseline','augmented')})
    if not cost:
        raise ValueError('收益归因对账失败')
    out = dict(metrics=metrics,net=change,cost=cost,drawdown_change=dd,turnover_change=turn,
               risk_ok=dd<=rules['max_extra_drawdown'] and turn<=rules['max_extra_turnover'],matched=True)
    if 'original' in net and plan['reason'] in ('matched_turnover','selection','dilution'):
        out['scope']=bound(net.get('common',net['baseline'])-net['original'],policy)
    if plan['reason']=='matched_turnover':
        out['matched']=b['turnover']>0 and abs(turn)<=plan['params']['tolerance']*b['turnover']
    if strata is not None:
        def mix(port):
            trades = port['trade_journal']['trades']
            totals = np.zeros(plan['params']['groups'])
            for trade in trades:
                totals[strata[trade['instrument']]]+=trade['notional_cents']
            if totals.sum()<=0:
                raise ValueError('没有有效成交')
            return totals/totals.sum()
        out['matched']=bool(np.allclose(mix(ports['baseline']),mix(ports['augmented']),
                                       atol=plan['params']['tolerance'],rtol=0))
    return out


def verdict(plan,out):
    r = plan['reason']
    if not out['matched']:
        return '证据不足 · 交易匹配条件未满足'
    if not out['risk_ok']:
        return '方案否决 · 风险约束超限'
    main = out['primary']
    if main.get('degenerate'):
        return '证据不足 · 方差退化'
    if main['upper']<=plan['minimum']:
        return '复测未支持 · 区间上界未超过门槛'
    if main['lower']<=plan['minimum']:
        return '证据不足 · 区间跨越门槛'
    if r in ALPHA and not out['independent']:
        return '主指标改善 · 独立预测证据不足'
    return '开发复测支持 · 仍需新样本检验'


def compute(plan,folder,notify):
    c,r,rules = plan['config'],plan['reason'],plan['rules']
    inputs = mw.RUNS/plan['snapshot']['id']
    if sha(inputs/'data.json')!=plan['snapshot']['sha']:
        raise ValueError('快照登记已变化')
    panel,ind,cap,data = load(inputs)
    if data['panel_sha256']!=plan['source']['panel_sha256'] or str(panel.index[-1].date())!=c['end']:
        raise ValueError('面板指纹或截止日期不符')
    h = c['horizon']
    policy = InferencePolicy(horizon=h,lag=rules['lag'],alpha=rules['alpha']/rules['comparisons'],
                             min_obs=rules['min_days'])
    notify('按原协议复核预筛')
    binding = v.bind_protocol(c['screen'],universe_id=c['universe'],universe_type=data['universe_type'],
        data_source='csmar',date_start=c['screen_start'],date_end=c['screen_end'],
        code_hash=digest(plan['code']),data_hash=plan['snapshot']['sha'])
    if binding['protocol']['thresholds']!=c['thresholds']:
        raise ValueError('原预筛门槛无法复现')
    train = panel.loc[:c['screen_end']]
    screen = train.loc[c['screen_start']:].iloc[:-h]
    _,candidate,alt,signals = factor(plan,train,ind)
    x = candidate.loc[screen.index]
    if r=='conditional':
        controls = [v.signal(s['expression'],train) for s in c['pool']]
        controls.extend([np.log(cap.where(cap>0)),signals.exposures(60,False)[0],alt])
        x = residualize(x,controls,ind)
    pre,_ = v.prescreen_with_ic(lambda _:x,screen,v.labels(train,h).loc[screen.index],
        thresholds=v.prescreen_thresholds_from_binding(binding),info_metrics=False,
        universe_mask=screen['universe_member'].eq(True))
    out = dict(screen=dict(passed=bool(pre.passed),ic=pre.mean_rankic,icir=pre.icir,failures=pre.failures))
    if not pre.passed:
        return dict(out,decision='预筛未通过 · 停止复测')
    notify('配对预测与独立信息检验')
    test = panel.loc[c['test_start']:c['end']]
    idx = test.index
    scores,child,controls,strata = scores_for(plan,panel,ind,cap,idx,out)
    labels = v.labels(test,h)
    a,b = [v.daily_rank_ic(scores[k],labels).reindex(idx).iloc[:-h] for k in ('baseline','augmented')]
    out['prediction']=bound(b-a,policy)
    try:
        residual,_,_ = conditional(child.where(scores['baseline'].notna()),controls,ind.loc[idx],labels)
        out['residual']=bound(residual.iloc[:-h],policy)
    except ValueError:
        out['residual']=None
    out['independent']=bool(out['residual'] and out['residual']['lower']>0 and
                            out['prediction']['lower']>rules['min_rankic'] and
                            not any(q.get('degenerate') for q in (out['residual'],out['prediction'])))
    if r in ALPHA:
        out['primary']=ir_interval(a,b,policy,plan['params']) if r=='stability' else out['prediction']
    execution = panel.copy(deep=False)
    execution.attrs = mw.read(inputs/'attrs.json')
    try:
        ports = replay(plan,execution,test,mw.read(inputs/'events.json'),scores,
                       mw.Checkpoints(folder,folder.name,notify))
        out.update(evaluate_ports(plan,ports,str(idx[0].date()),policy,strata))
        out['journals']={k:digest(mw.read(folder/(k+'.json.checkpoint'))) for k in ports}
    except (ValueError,ArithmeticError,RuntimeError) as exc:
        return dict(out,decision='成交复核受阻 · 不作组合结论',blocked=str(exc)[:160])
    if r in PORTFOLIO:
        out['primary']=out['net']
    return dict(out,decision=verdict(plan,out))


def next_step(plan,out):
    """A repair never becomes a claim. Any further test needs new development data."""
    if out.get('blocked'):
        return '先核对成交与公司行动记录。补证前不提出收益改善假设。'
    if not out.get('screen',{}).get('passed'):
        failures = out.get('screen',{}).get('failures') or []
        if not failures or any(not x.startswith(('ICIR=','|RankIC|=')) for x in failures):
            return '先修复覆盖率、换手或预筛记录，再按原门槛复核。'
        return ('新开发样本上，仅将子信号改为行业内排序，配对 ΔRankIC 能否大于零？'
                if plan['reason']=='stability' else
                '新开发样本上，仅将子信号做 5 日分位平滑，配对 ICIR 差能否大于零？') + '仍须通过原预筛。'
    if not out['matched']:
        return '未达到事前匹配条件。在新训练段重新冻结匹配方案，不在复测段调参。'
    if not out['risk_ok']:
        return '新开发样本上，将子组合与对照组合各配一半，能否满足原风险约束且日均净增量超过登记门槛？'
    if out['decision'].startswith('开发复测支持'):
        return '锁定公式和参数，另行登记未参与筛选的新开发样本。'
    if out['cost']['cost_driven']:
        return '在新开发样本上，固定原持仓数，子组合相对对照的累计交易成本能否下降且净收益不降低？'
    return '新开发样本上，只保留子信号对原对照得分的截面残差，加入基准后日均 ΔRankIC 能否超过登记门槛？'


def work(key):
    folder = folder_for(key)
    def notify(step):
        mw.state(folder,state='running',step=step)
    with mw.file_lock(folder/'worker',timeout=1) as acquired:
        if not acquired or (folder/'result.json').exists():
            return
        try:
            plan = verify(folder)
            out = compute(plan,folder,notify)
            out['next'] = next_step(plan,out)
            verify(folder)
            mw.mp.once(folder/'result.json',dict(result=out,digest=digest([key,out])))
            mw.state(folder,state='completed',step=out['decision'])
        except Exception as exc:
            msg = str(exc)[:120] if type(exc) is ValueError else type(exc).__name__
            mw.state(folder,state='failed',step='实验中断 · '+msg)
            raise


if __name__=='__main__':
    work(sys.argv[1])
