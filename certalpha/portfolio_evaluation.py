"""Versioned portfolio analytics from reconciled execution journals.

Descriptive analytics never upgrade a development run to independent evidence.
Legacy execution metrics and frozen acceptance thresholds are unchanged.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
import math

import numpy as np
import pandas as pd

from .evaluation_protocol import content_hash
from .index_pit_v1 import POOLS as INDEX_MAP
from .statistical_validation import InferencePolicy, hac_mean, block_mean_ci
from .trade_journal import validate_journal


@dataclass(frozen=True)
class EvaluationPolicy:
    version: str = 'portfolio-analytics/1.0.0'
    periods_per_year: int = 252
    risk_free_annual: float = 0.0
    target_annual: float = 0.0
    confidence: float = 0.95
    min_tail_observations: int = 5

    def __post_init__(self):
        if self.version != 'portfolio-analytics/1.0.0': raise ValueError('不支持的评价口径')
        if type(self.periods_per_year) is not int or self.periods_per_year < 1:
            raise ValueError('年会话数必须为正整数')
        if not (math.isfinite(self.risk_free_annual) and math.isfinite(self.target_annual)
                and self.risk_free_annual > -1 and self.target_annual > -1
                and 0 < self.confidence < 1): raise ValueError('无效的利率或尾部置信度')
        if type(self.min_tail_observations) is not int or self.min_tail_observations < 1:
            raise ValueError('尾部样本要求必须为正整数')


def metric(value=None, *, unit='ratio', definition='', reason='', status=None):
    if value is not None:
        value = float(value)
        if not math.isfinite(value): value = None
    return {'value':value, 'unit':unit, 'definition':definition,
            'status':status or ('computed' if value is not None else 'insufficient'),
            'reason':reason or ('' if value is not None else '缺少可定义本指标的输入或分母为零')}


def _ratio(numerator, denominator, **kwargs):
    return metric(numerator/denominator if denominator > 1e-14 else None, **kwargs)


def performance(equity, dates, policy=EvaluationPolicy()):
    """Daily NAV: initial valuation included; no dropped return/calendar slots."""
    eq=np.asarray(equity,dtype=float)
    ix=pd.DatetimeIndex(dates)
    if (eq.ndim!=1 or len(eq)!=len(ix) or len(eq)<2 or not np.isfinite(eq).all()
            or eq[0]<=0 or (eq<0).any() or (eq[:-1]<=0).any()
            or ix.hasnans or ix.has_duplicates or not ix.is_monotonic_increasing):
        raise ValueError('净值须有限、日期严格递增、期初净值为正且不能在破产后续算')
    n=len(eq)-1
    elapsed=(ix[-1]-ix[0]).total_seconds()/86400
    if elapsed<=0: raise ValueError('回测自然日跨度须大于零')
    r=eq[1:]/eq[:-1]-1
    p=policy.periods_per_year
    rf=math.expm1(math.log1p(policy.risk_free_annual)/p)
    target=math.expm1(math.log1p(policy.target_annual)/p)
    total=eq[-1]/eq[0]-1
    exponent=math.log(eq[-1]/eq[0])/(elapsed/365.2425) if eq[-1] else None
    cagr=(math.expm1(exponent) if exponent is not None and exponent<709 else
          (-1. if eq[-1]==0 else None))
    sd=float(np.std(r,ddof=1)) if n>=2 else None
    downside=float(np.sqrt(np.mean(np.minimum(r-target,0)**2)))
    dd=eq/np.maximum.accumulate(eq)-1
    mdd=float(dd.min())
    wins=r[r>0]; losses=r[r<0]
    returns={
        'cumulative_return':metric(total,unit='percent',definition='期末净资产 / 期初净资产 − 1'),
        'annualized_return':metric(cagr,unit='percent',definition='CAGR；自然年 ACT/365.2425；不等于未来年度承诺'),
        'benchmark_return':metric(unit='percent',reason='未提供同日期基准收益及来源'),
        'excess_return':metric(unit='percentage_points',definition='策略累计收益 − 基准累计收益',reason='未提供同日期基准收益及来源'),
        'relative_return':metric(unit='percent',definition='策略总增长倍数 / 基准总增长倍数 − 1',reason='未提供同日期基准收益及来源'),
    }
    risk={
        'max_drawdown':metric(-mdd,unit='percent',definition='从初始净值起计算的最大峰谷跌幅；正数表示损失'),
        'annualized_volatility':metric(sd*math.sqrt(p) if sd is not None else None,unit='percent',definition='日净收益样本标准差(ddof=1) × √年会话数'),
        'downside_volatility':metric(downside*math.sqrt(p),unit='percent',definition='sqrt(mean(min(日收益−日目标,0)^2)) × √年会话数；分母含全部日期'),
    }
    tail_mass=n*(1-policy.confidence)
    # Historical inverse empirical CDF; fractional boundary mass in ES.
    k=max(1,int(math.ceil(tail_mass-1e-12)))
    sorted_returns=np.sort(r)
    mass=round(tail_mass,12)
    whole=int(math.floor(mass)); fraction=mass-whole
    es_sum=float(sorted_returns[:whole].sum())
    if fraction>1e-12: es_sum+=float(sorted_returns[whole])*fraction
    limited=tail_mass+1e-12<policy.min_tail_observations
    reason=f'仅约 {tail_mass:.2f} 个尾部观察；历史估计不稳定，非损失上限或未来预测' if limited else '历史一会话损失估计，非最大可能损失或未来保证'
    for key,value,definition in [
        ('historical_var',-float(sorted_returns[k-1]),'负的经验收益下分位数（inverse empirical CDF）；允许负损失表示该分位仍盈利'),
        ('historical_cvar',-es_sum/mass,'最差 (1−置信度) 概率质量的平均损失；边界观察按权重分配')]:
        risk[key]=metric(value,unit='percent',definition=definition,reason=reason,status='limited' if limited else 'computed')
    ratios={
        'sharpe':_ratio(float(np.mean(r-rf))*math.sqrt(p),sd or 0,definition='平均日超无风险收益 / 日收益样本标准差 × √年会话数；不使用 CAGR 作分子'),
        'sortino':_ratio(float(np.mean(r-target))*math.sqrt(p),downside,definition='平均日超目标收益 / 日下行均方根 × √年会话数'),
        'calmar':_ratio(cagr,-mdd,definition='自然年 CAGR / 最大回撤幅度') if cagr is not None else metric(reason='CAGR 超出有限数值范围'),
        'tracking_error':metric(unit='percent',reason='缺少同日期基准收益'),
        'information_ratio':metric(reason='缺少同日期基准收益'),
    }
    trading={
        'daily_win_rate':metric(len(wins)/n,unit='percent',definition='净收益>0的资金日 / 全部资金日；不等于交易胜率'),
        'daily_payoff_ratio':_ratio(float(wins.mean()) if len(wins) else 0.,abs(float(losses.mean())) if len(losses) else 0.,definition='平均盈利日收益 / 平均亏损日收益绝对值'),
        'daily_profit_factor':_ratio(float(wins.sum()),abs(float(losses.sum())),definition='盈利日收益之和 / 亏损日收益绝对值之和'),
    }
    return {'returns':returns,'risk':risk,'risk_adjusted':ratios,'trading':trading},r


def closed_round_trips(journal):
    """Instrument cash-flow episodes from flat to flat, with fees/actions.

    Partial sells stay in the same episode. Unclosed holdings are not winners.
    Slippage/impact are already in fill prices and are not deducted twice.
    """
    # A delayed payment belongs to record-date inventory, which can already
    # have been sold (or replaced by a new holding episode). Until explicit
    # entitlement-to-episode lineage is present, these trade statistics cannot
    # be allocated correctly. Account cash/NAV are independently reconciled.
    if any(a['kind'] in ('CASH_PAYMENT', 'SHARE_CREDIT', 'TAX_DEBIT')
           for day in journal['days'] for a in day.get('corp_actions_applied') or []):
        reason='dated corporate action lacks entitlement-to-position-episode linkage; account cash/NAV remain independently evaluated'
        names={'closed_round_trip_count':'count','open_round_trip_count':'count',
               'trade_win_rate':'percent','trade_payoff_ratio':'ratio','trade_profit_factor':'ratio'}
        return {k:metric(unit=unit,reason=reason) for k,unit in names.items()},[]
    active={}; closed=[]
    for day in journal['days']:
        for action in day.get('corp_actions_applied') or []:
            # Tax may be debited after the original lot was sold. Portfolio
            # cash/NAV include it; assigning it to today's position episode
            # would be incorrect without explicit lot-to-episode linkage.
            if action['kind']=='TAX_DEBIT': continue
            code=action['instrument']; episode=active.get(code)
            if episode is None: raise ValueError('公司行动缺少对应持仓回合')
            episode['cash_cents']+=action.get('cash_cents',0)
            if action['kind']=='SPLIT': episode['quantity']=action['qty']
            if action['kind']=='DELISTING_WRITEOFF':
                episode.update(quantity=0,terminal_reason='delisting_writeoff')
                closed.append({**episode,'end_date':day['exec_date']}); del active[code]
        fees={f['order_id']:f for f in day['fees']}
        for fill in day['fills']:
            code=fill['instrument']; fee=fees[fill['order_id']]
            expense=fee['commission_cents']+fee['stamp_tax_cents']
            notional=fill['fill_qty']*fill['fill_price_cents']
            if fill['side']=='BUY':
                ep=active.setdefault(code,{'instrument':code,'start_date':day['exec_date'],
                    'quantity':0,'cash_cents':0,'buy_cash_cents':0,'terminal_reason':'sold_flat'})
                ep['quantity']+=fill['fill_qty']; ep['cash_cents']-=notional+expense
                ep['buy_cash_cents']+=notional+expense
            else:
                ep=active[code]; ep['quantity']-=fill['fill_qty']; ep['cash_cents']+=notional-expense
                if ep['quantity']==0:
                    closed.append({**ep,'end_date':day['exec_date']}); del active[code]
    profits=np.array([r['cash_cents']/100 for r in closed],dtype=float)
    wins=profits[profits>0]; losses=profits[profits<0]
    return {
        'closed_round_trip_count':metric(len(closed),unit='count',definition='每只证券从空仓到再次空仓的现金流回合；含退市核销'),
        'open_round_trip_count':metric(len(active),unit='count',definition='期末仍持仓的回合，不记为已平仓盈亏'),
        'trade_win_rate':metric(len(wins)/len(profits) if len(profits) else None,unit='percent',definition='盈利已结束回合 / 全部已结束回合；包含费用、分红及核销'),
        'trade_payoff_ratio':_ratio(float(wins.mean()) if len(wins) else 0.,abs(float(losses.mean())) if len(losses) else 0.,definition='平均盈利回合金额 / 平均亏损回合金额绝对值'),
        'trade_profit_factor':_ratio(float(wins.sum()),abs(float(losses.sum())),definition='盈利回合金额之和 / 亏损回合金额绝对值之和'),
    },closed


def _benchmark(groups, r, dates, benchmark, policy):
    if not benchmark: return None
    required=('name','source','return_basis','returns')
    if any(not benchmark.get(k) for k in required): raise ValueError('基准缺少名称、来源、回报口径或序列')
    rows=benchmark['returns']
    series=pd.Series([x['return'] for x in rows],index=pd.to_datetime([x['date'] for x in rows]),dtype=float)
    ix=pd.DatetimeIndex(dates)
    if series.index.has_duplicates or not series.index.equals(ix) or not np.isfinite(series).all() or (series<=-1).any():
        raise ValueError('基准须与净日收益日期逐一一致，不允许删日、填零或事后裁剪')
    b=series.to_numpy(); total=float(np.prod(1+b)-1)
    active=r-b; sd=float(np.std(active,ddof=1)) if len(active)>1 else 0.
    s=groups['returns']['cumulative_return']['value']
    groups['returns'].update(benchmark_return=metric(total,unit='percent'),
        excess_return=metric(s-total,unit='percentage_points',definition='策略累计收益 − 基准累计收益'),
        relative_return=metric((1+s)/(1+total)-1,unit='percent',definition='策略增长倍数 / 基准增长倍数 − 1'))
    groups['risk_adjusted'].update(tracking_error=metric(sd*math.sqrt(policy.periods_per_year),unit='percent',definition='日主动收益样本标准差 × √年会话数'),
        information_ratio=_ratio(float(active.mean())*math.sqrt(policy.periods_per_year),sd,definition='平均日主动收益 / 主动收益样本标准差 × √年会话数'))
    return {'name':benchmark['name'],'source':benchmark['source'],'return_basis':benchmark['return_basis'],
            'input_sha256':content_hash(benchmark),'warning':'价格指数基准与含分红策略有回报口径差异' if benchmark['return_basis']=='price_return' else ''}


def evaluate_portfolio(port, *, benchmark=None, policy=EvaluationPolicy(), inference_policy=None):
    journal=port.get('trade_journal')
    if port.get('status')!='COMPUTED' or not journal or journal.get('complete') is not True:
        return {'schema':'certalpha.portfolio-evaluation/v1','status':'insufficient',
                'reason':'缺少完整且执行完成的交易账本；不以理想曲线或中止前缀替代'}
    validate_journal(journal)  # Corrupted journals must raise, not appear healthy.
    daily=journal['daily']; dates=[journal['initial_date']]+[d['date'] for d in daily]
    equity=[journal['initial_cash_cents']]+[d['equity_cents'] for d in daily]
    groups,r=performance(equity,dates,policy)
    episodes,closed=closed_round_trips(journal); groups['trading'].update(episodes)
    tax_debits=sum(-a['cash_cents'] for d in journal['days'] for a in d.get('corp_actions_applied',[]) if a['kind']=='TAX_DEBIT')
    if tax_debits:
        groups['trading']['tax_attribution']={'portfolio_cash_includes_debits':True,
            'tax_debit_cents':tax_debits,'round_trip_metrics_include_tax':False,
            'reason':'Tax receipt needs explicit historical lot-to-episode linkage for trade attribution.'}
    benchmark_binding=_benchmark(groups,r,[d['date'] for d in daily],benchmark,policy)
    summary=port.get('summary') or {}; execution=port.get('portfolio') or {}
    # Trading turnover uses actual fill reference notional / previous net equity.
    by_date={d['date']:d['begin_equity_cents'] for d in daily}
    turnover=sum(f['fill_qty']*f['ref_price_cents']/by_date[f['date']] for f in journal['trades'])
    groups['trading'].update(
        turnover=metric(turnover,unit='times',definition='Σ买卖绝对成交参考金额 / 各日调仓前净资产；买卖均计'),
        annualized_turnover=metric(turnover/len(r)*policy.periods_per_year,unit='times_per_year',definition='上述换手 / 资金日数 × 年会话数'),
        turnover_on_initial_capital=metric(summary.get('turnover'),unit='times',definition='旧执行协议：Σ买卖绝对参考金额 / 初始资金'),
        slippage=metric(summary.get('slippage_cost'),unit='percent',definition='滑点 / 初始资金，已计入成交价'),
        impact=metric(summary.get('impact_cost'),unit='percent',definition='冲击成本 / 初始资金，已计入成交价'),
        unfilled_weight=metric(summary.get('unfilled_weight'),unit='percent'),
        blocked_buy_count=metric(summary.get('blocked_buy_count'),unit='count'),
        blocked_sell_count=metric(summary.get('blocked_sell_count'),unit='count'),
        partial_order_count=metric(execution.get('partial_order_count'),unit='count'),
        delayed_order_count=metric(execution.get('delayed_order_count'),unit='count'),
        cost_sensitivity=metric(reason='需要同信号、同池、同窗口的基准／偏高／压力三组真实成交重跑；禁止把原收益简单减倍数费用'))
    infer=inference_policy or InferencePolicy(horizon=1)
    if infer.horizon!=1: raise ValueError('组合净日收益检验的 horizon 必须为 1')
    excess=r-math.expm1(math.log1p(policy.risk_free_annual)/policy.periods_per_year)
    tests={'net_mean_hac':hac_mean(excess,direction=1,policy=infer),
           'net_mean_block_bootstrap':block_mean_ci(excess,infer)}
    for v in tests.values():
        v['criterion_result']=v.get('status'); v['status']='computed' if 'method' in v else 'insufficient'
        v['claim_boundary']='描述性统计；未对搜索选择校正，不证明独立有效'
    groups['robustness']={
        'out_of_sample':metric(reason='本运行账本未绑定已核验独立数据暴露记录和样本外合同'),
        'walk_forward':metric(reason='需多折训练／预测绑定、purge/embargo 与逐折交易账本'),
        'parameter_stability':metric(reason='需同一冻结计划的完整参数邻域矩阵，不能由单次回测推断'),
        'sharpe_decay':metric(unit='percent',reason='需同口径样本内／外完整账本；正样本内 Sharpe 时定义 1−OOS Sharpe/IS Sharpe'),
    }
    body={'schema':'certalpha.portfolio-evaluation/v1','status':'computed',
        'policy':asdict(policy),'policy_hash':content_hash(asdict(policy)),
        'journal_sha256':journal['sha256'],'execution_protocol_ref':port.get('protocol_ref'),
        'execution_protocol_hash':port.get('protocol_hash'),'sample':{'start':dates[0],'end':dates[-1],
            'return_observations':len(r),'calendar_years':(date.fromisoformat(dates[-1])-date.fromisoformat(dates[0])).days/365.2425},
        'groups':groups,'benchmark':benchmark_binding,'statistics':tests,
        'closed_round_trips':closed,
        'independent_confirmation':'not_established',
        'notes':['新分析口径与旧冻结执行指标并列，评价策略和验收阈值未变更',
            '年化与历史尾部风险受样本长度和收益依赖结构影响；不按固定比率阈值评优秀',
            '日线成交代理与市场真实性边界继承原执行报告'],
        'claim_boundary':port.get('claim_boundary','日线模拟账本描述性评价，不构成独立确证或实盘盈利保证')}
    body['sha256']=content_hash(body)
    return body


INDEX_DIR = Path(__file__).resolve().parents[1] / 'data_csmar' / 'IDX_Idxtrd'


def index_inputs(data, port, *, historical=False):
    """Use the base close plus every ledger session. Never align by intersection."""
    pool = data.get('universe')
    journal = port.get('trade_journal') or {}
    if (pool not in INDEX_MAP or data.get('universe_type') != 'point_in_time'
            or not str(data.get('source')).startswith('CSMAR')
            or data.get('asof_rule') != 'after_close' or port.get('status') != 'COMPUTED'
            or journal.get('complete') is not True):
        return {}
    code, name = INDEX_MAP[pool]
    try:
        dates = [port['date_start'], *journal['dates']]
        if len(dates) < 2 or dates != sorted(set(dates)) or dates[-1] != port['date_end']:
            raise ValueError('账本基期或日期异常')
        years = {date.fromisoformat(d).year for d in dates}
        files = [p for y in sorted(years) for p in sorted(INDEX_DIR.glob(f'{y}_p*.parquet'))]
        if not files:
            raise ValueError('未找到指数行情')
        prices = pd.read_parquet(files, columns=['Indexcd','Idxtrd01','Idxtrd05'],
            filters=[('Indexcd','==',code), ('Idxtrd01','>=',dates[0]), ('Idxtrd01','<=',dates[-1])])
        prices = prices.sort_values('Idxtrd01')
        closes = prices.Idxtrd05.to_numpy(dtype=float)
        if (prices.Idxtrd01.tolist() != dates or not np.isfinite(closes).all() or (closes <= 0).any()):
            raise ValueError('指数收盘价缺失、重复或交易日与账本不一致')
        returns = [{'date': d, 'return': float(v)} for d, v in
                   zip(dates[1:], closes[1:] / closes[:-1] - 1)]
        return dict(benchmark=dict(name=name, source=f'CSMAR IDX_Idxtrd.Idxtrd05 {code}',
                    return_basis='price_return', base_date=dates[0], returns=returns,
                    match='historical' if historical else 'at_run',
                    prices_sha256=content_hash([dates, closes.tolist()])))
    except (OSError, ValueError, TypeError, KeyError, ImportError, OverflowError) as exc:
        reason = str(exc)
        if reason not in ('账本基期或日期异常', '未找到指数行情', '指数收盘价缺失、重复或交易日与账本不一致'):
            reason = f'指数行情无法完整对齐（{type(exc).__name__}）'
        return dict(benchmark_gap=reason)


def evaluate_snapshot(snapshot):
    """Read-only derivation for both new and historical saved run snapshots."""
    inputs=snapshot.get('evaluation_inputs') or {}
    if 'evaluation_inputs' not in snapshot and snapshot.get('kind') == 'prescreen' and not snapshot.get('demo'):
        data = snapshot.get('data') or {}
        factor = snapshot.get('factor') or {}
        if factor.get('data_source') == 'csmar' and factor.get('universe') == data.get('universe'):
            inputs = index_inputs(data, snapshot.get('portfolio_execution') or {}, historical=True)
    result=evaluate_portfolio(snapshot.get('portfolio_execution') or {},benchmark=inputs.get('benchmark'))
    if result.get('benchmark') and inputs['benchmark'].get('match'):
        result['benchmark']['match'] = inputs['benchmark']['match']
    if inputs.get('benchmark_gap'):
        result['benchmark_gap'] = inputs['benchmark_gap']
    if result['status']!='computed': return result
    robust=result['groups']['robustness']; policy=EvaluationPolicy()
    training=inputs.get('in_sample_portfolio')
    if training:
        tr=evaluate_portfolio(training,policy=policy)
        current=snapshot['portfolio_execution']
        if tr['status']=='computed':
            if tr['sample']['end']>=result['sample']['start']:
                raise ValueError('样本内外交易窗口重叠，不能计算 OOS 衰减')
            if (training.get('protocol_hash')!=current.get('protocol_hash') or
                training['trade_journal']['identity']['effective_policy']!=current['trade_journal']['identity']['effective_policy']):
                raise ValueError('样本内外成本或执行口径不一致')
            inside=tr['groups']['risk_adjusted']['sharpe']['value']
            outside=result['groups']['risk_adjusted']['sharpe']['value']
            robust['sharpe_decay']=metric(1-outside/inside if inside is not None and inside>1e-14 and outside is not None else None,
                unit='percent',definition='1 − OOS Sharpe / IS Sharpe；仅在 IS Sharpe>0 时定义；时间分割不证明独立性')
    # The roster is mandatory: reporting only the best available cases is refused.
    for key,kind in [('parameter_stability','parameter_cases'),('walk_forward','walk_forward_folds')]:
        campaign=inputs.get(kind)
        if not campaign: continue
        expected=campaign.get('expected_case_ids')
        rows=campaign.get('cases',[])
        ids=[row['case_id'] for row in rows]
        if not expected or len(set(expected))!=len(expected) or len(set(ids))!=len(ids) or set(ids)!=set(expected):
            robust[key]=metric(reason='评价清单不完整或含重复案例；失败和未执行项必须保留')
            continue
        returns=[]; details=[]; last_end=None
        for row in rows:
            port=row.get('portfolio') or {}
            if row.get('status')!='COMPUTED' or port.get('status')!='COMPUTED':
                details.append({'case_id':row['case_id'],'status':'insufficient'}); continue
            derived=evaluate_portfolio(port,policy=policy)
            if derived['status']!='computed':
                details.append({'case_id':row['case_id'],'status':'insufficient'}); continue
            if key=='walk_forward':
                if (not row.get('train_end') or not row.get('model_sha256') or
                    row['train_end']>=derived['sample']['start'] or
                    (last_end and derived['sample']['start']<last_end)):
                    raise ValueError('Walk-Forward 训练/评价时序、模型绑定或外折重叠不合格')
                last_end=derived['sample']['end']
            value=derived['groups']['returns']['cumulative_return']['value']
            returns.append(value)
            details.append({'case_id':row['case_id'],'status':'computed','net_return':value,
                'journal_sha256':derived['journal_sha256']})
        complete=len(returns)==len(expected) and len(expected)>=3
        robust[key]=metric(min(returns) if complete else None,unit='percent',
            definition='完整预定案例集合的最差净收益；各窗口并列，不能冒充共同区间组合收益',
            reason='' if complete else '至少三项且所有预定案例完成才能报告最差值')
        robust[key].update(cases=details,expected_count=len(expected),completed_count=len(returns),
            failure_rate=sum(d['status']!='computed' or d.get('net_return',0)<=0 for d in details)/len(expected))
    stress=inputs.get('cost_stress')
    if stress:
        required={'base','high','stress'}
        if set(stress)!=required: raise ValueError('成本压力记录须恰含 base/high/stress')
        details=[]; identity=None; factor=None; dates=None
        for name in ('base','high','stress'):
            port=stress[name]; evaluated=evaluate_portfolio(port,policy=policy)
            if evaluated['status']!='computed':
                details.append({'scenario':name,'status':'insufficient'}); continue
            j=port['trade_journal']; ix=j['dates']; i=j['identity']
            fixed={k:v for k,v in i['effective_policy'].items() if k not in
                   ('policy_id','commission_rate_bps','minimum_commission_cents','slippage_bps','impact_k','impact_cap_bps')}
            binding=(i['data_hash'],i['universe_hash'],fixed,i.get('rebalance_days'))
            if identity is None: identity,factor,dates=binding,port.get('factor_hash'),ix
            if binding!=identity or port.get('factor_hash')!=factor or ix!=dates:
                raise ValueError('成本压力场景的信号、数据、股票池或非成本执行规则不同')
            details.append({'scenario':name,'status':'computed','journal_sha256':j['sha256'],
                'policy':i['effective_policy'],'protocol_hash':port.get('protocol_hash'),
                'cost_hash':i['cost_hash'],
                'net_return':evaluated['groups']['returns']['cumulative_return']['value'],
                'cost_bps':(port.get('cost_detail') or {}).get('total_bps_of_initial_capital')})
        if (stress['base'].get('trade_journal') or {}).get('sha256')!=result['journal_sha256']:
            raise ValueError('成本压力 base 不是本次主账本')
        complete=all(d['status']=='computed' for d in details)
        if complete and any(len({d.get(field) for d in details})!=3 for field in
                            ('protocol_hash','cost_hash','journal_sha256')):
            raise ValueError('成本压力场景须绑定三个不同协议，不能复制同一账本')
        if complete:
            fields=('commission_rate_bps','minimum_commission_cents','slippage_bps','impact_k','impact_cap_bps')
            for lo,hi in zip(details,details[1:]):
                before=[lo['policy'][k] for k in fields]; after=[hi['policy'][k] for k in fields]
                if any(b<a for a,b in zip(before,after)) or before==after:
                    raise ValueError('偏高/压力场景成本参数必须逐级不下降且有所增加')
        result['groups']['trading']['cost_sensitivity']=metric(
            details[-1]['net_return']-details[0]['net_return'] if complete else None,
            unit='percentage_points',definition='压力场景净收益 − 基准成本场景净收益；真实重新执行订单与现金约束')
        result['groups']['trading']['cost_sensitivity']['scenarios']=details
    result['sha256']=content_hash({k:v for k,v in result.items() if k!='sha256'})
    return result
