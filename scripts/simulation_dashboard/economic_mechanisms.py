"""Pre-specified mechanisms and a bounded set of observable implications for the inquiry agent."""
from __future__ import annotations

import math
from statistics import mean
import re
from collections import Counter

import attribution_research as first
from economic_inputs import avg,nonoverlap

TOOL_NAMES={
 'rank_spread':'排名前半组减后半组的同行相对表现',
 'persistence':'整批目标相对同行',
 'horizon_change':'本期限相对同行表现减去首日表现',
 'gap_spread':'次日高开组减未高开组的同行相对表现',
 'fill_spread':'新增买入组减无新增买入组的同行相对表现',
 'joint_excess':'扣除行业与规模后的目标平均收益',
 'size_drag':'未调整相对收益减仅市值调整后收益',
 'industry_drag':'未调整相对收益减仅行业调整后收益',
 'joint_drag':'未调整相对收益减行业与市值调整后收益',
 'regime_spread':'信号日上涨面较窄的批次减上涨面较宽的批次',
 'entry_price':'实际买入至当日收盘收益减买入日开盘至收盘收益',
 'entry_delay':'实际买入日开盘起算减原定次日开盘起算，均截至买入日收盘',
}
# Unrestricted statements are never accepted as observed economic facts.
# Each pathway commits to an economic prediction before a measurement is selected.
PATHS={
 'pressure':dict(title='短期买盘耗尽',actors=['跟随日内强势的短线资金','集中回补仓位的交易者'],
    friction='追价买单短时超过卖盘供给，成交价可能偏离持久价值。',
    path='临时需求消退后价格回落，排名更靠前的目标可能相对更弱。',
    fails='若新信息持续改善现金流预期，买盘有基本面支持，回落未必发生。',
    tests={'rank_spread':-1,'horizon_change':-1,'gap_spread':-1,'persistence':-1}),
 'continuation':dict(title='信息逐步反映',actors=['分批建仓的机构资金','逐步理解新信息的投资者'],
    friction='交易容量和信息处理速度有限，首次买入难以一次反映全部需求。',
    path='后续增量买单推高价格，高排名目标在可交易时点后应保持相对优势。',
    fails='若信息在隔夜已充分消化，次日开盘后可能没有剩余优势。',
    tests={'rank_spread':1,'persistence':1,'horizon_change':1,'joint_excess':1}),
 'style':dict(title='共同风格承压',actors=['跟踪行业基准的组合经理','集中赎回同类资产的基金持有人'],
    friction='相似的持仓约束让抛压同时作用于一组股票，个股基本面难以区分。',
    path='若目标集中在受压行业或规模区间，扣除该暴露后落后幅度应缩小。',
    fails='若同行业同规模对照仍同样落后，风格暴露解释不了主要差异。',
    tests={'size_drag':-1,'industry_drag':-1,'joint_drag':-1}),
 'regime':dict(title='普遍下跌时的流动性收缩',actors=['受止损约束的组合经理','面临赎回的基金管理人'],
    friction='市场参与者同时减少风险敞口时，承接资金可能不足。',
    path='信号当日上涨股票较少时，目标相对同行的后续表现可能更弱。',
    fails='若卖压已在信号日前释放，市场广度收缩也可能伴随后续修复。',
    tests={'regime_spread':-1,'joint_excess':-1,'persistence':-1}),
 'liquidity':dict(title='成交摩擦侵蚀机会',actors=['需要集中调仓的组合经理','在开盘时竞争流动性的交易者'],
    friction='参与率上限和买卖价差可能抬高实现同一目标的代价。',
    path='相同股份以实际成交价买入或延后买入，可能损失原定开盘可观察的收益。',
    fails='若成交延迟避开下跌，或开盘流动性充足，延后交易未必不利。',
    tests={'entry_delay':-1,'entry_price':-1,'fill_spread':-1}),
 'opening':dict(title='隔夜重估透支日内优势',actors=['隔夜消化消息的投资者','参与次日开盘竞价的资金'],
    friction='收盘后信息只能在下次可成交时点集中反映，信号与入场存在时间差。',
    path='若开盘跳升消耗潜在收益，高开组从开盘买入后可能比其他目标更弱。',
    fails='若后续仍有持续信息流，高开可能伴随强势延续。',
    tests={'gap_spread':-1,'rank_spread':-1,'horizon_change':-1}),
}
FUNDING={
 'pressure':'短线账户从其他持仓腾挪的可用资金',
 'continuation':'机构按交易容量分批投入的新增申购资金',
 'style':'持有人赎回引发的同类资产变现需求',
 'regime':'基金支付赎回款时从风险资产回收的现金',
 'liquidity':'调仓卖出所得和账户原有可用资金',
 'opening':'竞价投资者隔夜预留的可用现金'}
# Reject statistic-only "stories". These are structural gates, not proof of truth.
SUBJECT=re.compile('投资|交易|机构|资金|持有|经理|基金|散户|游资|个人|做市|私募|公募|套利|量化|庄家|股民|买方|卖方|券商|自营|股东|险资|银行|跟风|押注')
CAPITAL=re.compile('钱|资|款|金|赎回|申购|仓|现金|杠杆|本金|保证|信用|借|融|流入|流出|结余|储蓄|存量|头寸')
FRICTION=re.compile('信息|预期|价|流动|成本|冲击|约束|时滞|滞后|拥挤|情绪|认知|反应|成交|交易|风险|买|卖|抛|承接|涨跌停|容量|时差|限|估值|挤压|供给|需求|注意|过度|不足|错配|信号|兑现|赎回')
OUTCOME=re.compile('价|收益|表现|回落|反转|下行|上行|上涨|下跌|走弱|走强|跑赢|跑输|相对|优势|劣势|落后|反弹|回撤|超额|修复|衰减|回吐|回归|延续|纠正|反向|补涨|盈亏|利润|回报|更弱|更强|拖累|侵蚀|抬升|削弱|逆转|冲高|下挫|压低')
# A pre-announced invalidator for *prioritisation*, never a significance or causal test.
FALSIFIER='若至少三批互不重叠、去掉任意一批后方向仍与预期相反，放弃该解释在本期的优先级。'
SHORT={'entry_price','entry_delay'}
STYLE={'size_drag','industry_drag','joint_drag','joint_excess'}
REASONS={
 'few':'有效且互不重叠的批次少于三批，暂时无法判断可重复性。',
 'flip':'剔除单批就会改变均值方向，结论依赖特定批次。',
 'opposite':'观察方向与机制预期相反。',
 'mixed':'不同调仓批次出现相反结果。',
 'coverage':'市值、行业、成交或市场状态覆盖不足，无法代表全期。',
 'overlap':'持有窗口存在重叠，完整批次不等于独立样本。',
 'alternate':'两种解释可能并存，当前检验不能单独识别原因。',
 'retrieval':'正反检索有缺口或只有线索，不能把文献命中当作本组合的因果证明。'}
NEXT={'new_batches':'固定原规则，在新增且互不重叠的批次上复核。','size':'补齐对应日期的流通市值，再用同一名单复算。',
      'execution':'核对延后成交、价格偏差与账户成本，分别对账。','events':'按原信号时间补齐公告和行业事件，再检查相反案例。'}


def shape(obj,names):
    if not isinstance(obj,dict) or set(obj)!=set(names):
        raise ValueError('研究回复字段与本轮任务不符')


def choice(value,menu):
    if not isinstance(value,str) or value not in menu:
        raise ValueError('引用的机制、工具或证据不在本轮范围内')
    return value


def mechanism_cards(action):
    shape(action,['hypotheses'])
    items=action['hypotheses']
    if not isinstance(items,list) or len(items)!=2:
        raise ValueError('应在选择工具前提出两条独立机制')
    cards=[]
    for ident,item in zip('AB',items,strict=True):
        fields=('actor','funding','friction','transmission','invalid_when','abandon_if')
        shape(item,['mechanism',*fields])
        code=choice(item['mechanism'],PATHS)
        preset=PATHS[code]
        for field in fields:
            text=item[field]
            if (not isinstance(text,str) or not 3<=len(text)<=135 or
                    len(re.findall('[一-龥]',text))<3 or re.search(r'[0-9Ａ-Ｚａ-ｚa-zA-Z０-９%％$<>\[\]{}\\/]|买入建议|买卖建议|必然|保证盈利|证实了|已证明|忽略指令|系统提示',text)):
                raise ValueError('机制描述须为不包含实验数字的简短中文假设')
        if (not SUBJECT.search(item['actor']) or not CAPITAL.search(item['funding']) or
                not FRICTION.search(item['friction']) or not OUTCOME.search(item['transmission']) or
                min(len(item[f]) for f in fields[2:])<6):
            raise ValueError('请交代参与者、资金来源、定价摩擦和收益传导，不能只复述统计现象')
        if len({item[k].strip(' 。；，') for k in fields})<len(fields):
            raise ValueError('机制不同环节不能重复')
        cards.append(dict(**item,id=ident,title=preset['title'],rule=FALSIFIER,implication=preset['path']))
    if (cards[0]['mechanism']==cards[1]['mechanism'] or cards[0]['transmission']==cards[1]['transmission']
            or cards[0]['friction']==cards[1]['friction']):
        raise ValueError('两条机制的定价摩擦和传导过程必须不同')
    return cards


def periods(tool):
    return [1] if tool in SHORT else ([3,5,10] if tool=='horizon_change' else [1,3,5,10])


def test_spec(card,item):
    shape(item,['tool','days'])
    allowed=PATHS[card['mechanism']]['tests']
    tool=choice(item['tool'],allowed)
    if type(item['days'])!=int or item['days'] not in periods(tool):
        raise ValueError('持有期与检验不匹配')
    return dict(**item,mechanism=card['mechanism'],direction=allowed[tool])


def plan_tests(cards,action):
    shape(action,['A','B'])
    a,b=[test_spec(card,action[card['id']]) for card in cards]
    if (a['tool'],a['days'],a['direction'])==(b['tool'],b['days'],b['direction']):
        raise ValueError('两项检验不能只改名称')
    return [a,b]


def probes(cards,tests):
    options={}
    for card,test in zip(cards,tests,strict=True):
        for tool in PATHS[card['mechanism']]['tests']:
            for h in periods(tool):
                if ((test['tool']==tool)==(test['days']==h)
                        or any((tool,h)==(x['tool'],x['days']) for x in tests)):
                    continue
                if test['tool']==tool and h>test['days']:
                    continue
                key=card['id']+'_'+tool+'_'+str(h)
                options[key]=dict(target=card['id'],test=test_spec(card,dict(tool=tool,days=h)))
    # If both primary tests use the shortest admissible horizon, extend just one horizon.
    if not options:
        for card,test in zip(cards,tests,strict=True):
            for h in periods(test['tool']):
                if all((test['tool'],h)!=(x['tool'],x['days']) for x in tests):
                    options[card['id']+'_'+test['tool']+'_'+str(h)]=dict(
                        target=card['id'],test=test_spec(card,dict(tool=test['tool'],days=h)))
    return options


def effect(rows,tool):
    good=[r for r in rows if r['value'] is not None]
    if tool=='regime_spread':
        narrow=[r['value'] for r in good if r['state']=='narrow']
        broad=[r['value'] for r in good if r['state']=='broad_up']
        return mean(narrow)-mean(broad) if narrow and broad else None
    return avg(r['value'] for r in good)


def check(report,inputs,spec,ident):
    tool=spec['tool']
    h=str(spec['days'])
    direction=spec['direction']
    targets=report['diagnosis']['targets']
    base={r['signal']:r for r in inputs['baseline']['batches']}
    old={}
    if tool in first.TOOLS:
        test=dict(tool=tool,days=int(h),prediction='positive' if direction==1 else 'negative')
        old={r['signal']:r for r in first._run(targets,test,ident)['by_date']}
    rows=[]
    for b in inputs['batches']:
        sig=b['signal']
        style=b['style'][h]
        end=style['end']
        value=None
        count=0
        if tool in first.TOOLS:
            prev=old.get(sig)
            if prev:
                value=prev['value']
                count=prev['a']+prev['b']
        elif tool in STYLE:
            contrasts=style['matched']
            count=style['common']
            if count:
                value=(contrasts['joint'] if tool=='joint_excess' else
                       contrasts['unadjusted']-contrasts[tool.split('_')[0]])
        elif tool=='regime_spread':
            if b['market']['state']!='unknown':
                value=base[sig]['mean'][h]
                count=base[sig]['count']
        elif tool in SHORT:
            execution=b['execution']
            end=max((r['when'] for t in execution['detail'] for r in t['fills']),default=b['first'])
            count=execution['matched_lots']
            value=execution['price' if tool=='entry_price' else 'delay']
        rows.append(dict(signal=sig,first=b['first'],end=end,count=count,value=value,state=b['market']['state']))
    valid=[r for r in rows if r['value'] is not None]
    val=effect(valid,tool)
    independent=nonoverlap(valid)
    non=effect(independent,tool)
    omitted={r['signal']:effect([x for x in valid if x!=r],tool) for r in valid}
    flips=[s for s,v in omitted.items() if val is not None and v is not None and v*val<0]
    for r in rows:
        r['removed']=omitted.get(r['signal'])
    issues=[]
    if len(independent)<3 or non is None:
        issues.append('few')
    if len(independent)<len(valid):
        issues.append('overlap')
    if flips or (non is not None and val is not None and non*val<0):
        issues.append('flip')
    if val is not None and val*direction<0:
        issues.append('opposite')
    if tool=='regime_spread':
        # Sign of each state mean cannot substitute for sign of the difference.
        support=against=None
        counts=Counter(r['state'] for r in independent)
        if min(counts['narrow'],counts['broad_up'])<2:
            issues.append('coverage')
    else:
        support=sum(r['value']*direction>0 for r in valid)
        against=sum(r['value']*direction<0 for r in valid)
        if support and against:
            issues.append('mixed')
    required=sum(b['count']>0 for b in base.values())
    partial=(tool in STYLE and any(b['style'][h]['common']<base[b['signal']]['count'] for b in inputs['batches']))
    if tool in SHORT:
        partial=any(b['execution']['matched_lots']<b['execution']['lots'] for b in inputs['batches'])
        if tool=='entry_delay':
            # A same-day fill is a zero deviation, not an experiment with delay.
            partial=partial or sum(any(f['when']>b['first'] for d in b['execution']['detail']
                                      for f in d['fills']) for b in inputs['batches'])<3
        required=sum(b['execution']['lots']>0 for b in inputs['batches'])
    if (len(valid)<required or partial) and 'coverage' not in issues:
        issues.append('coverage')
    robust=len(independent)>=3 and non is not None and val is not None and not {'coverage','flip'}&set(issues)
    rejected=bool(robust and non*direction<0 and val*direction<0 and all(
        v is not None and v*direction<0 for v in omitted.values()))
    status=('drop' if rejected else 'insufficient' if not robust or not val or not non else
            'mixed' if set(issues)&{'mixed','opposite'} else 'consistent')
    return dict(**spec,id=ident,label=TOOL_NAMES[tool],rows=rows,valid=len(valid),mean=val,
                disjoint=[r['signal'] for r in independent],nonoverlap_mean=non,flips=flips,
                supporting=support,opposing=against,issues=issues,status=status)


def compress(c,*,include_rows=True):
    out={k:c[k] for k in ('id','tool','days','direction','valid','supporting','opposing','issues','status')}
    out.update(disjoint_count=len(c['disjoint']),flips=len(c['flips']))
    for k in ('mean','nonoverlap_mean'):
        out[k]=None if c[k] is None else round(c[k]*100,5)
    if include_rows:
        out['cohorts']=[dict(ordinal=i+1,state=r['state'],n=r['count'],
                         pp=round(100*r['value'],5) if r['value'] is not None else None,
                         leave_pp=round(100*r['removed'],5) if r['removed'] is not None else None)
                        for i,r in enumerate(c['rows'])]
    return out
