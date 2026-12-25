"""Independent local checks on economic feasibility and statistical identifiability.

The model transcript is immutable. These checks can restrict its interpretation.
They cannot certify a mechanism or turn a post-hoc control into a prespecified test.
"""
from __future__ import annotations

from collections import defaultdict,Counter
from statistics import mean
import re

import attribution_research as first
from economic_inputs import digest,avg,nonoverlap
from economic_mechanisms import PATHS
from economic_study import FOCUS

VERSION='economic-audit/v1'
EXCHANGE='https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml'
FLAGS={
    'settlement':'叙述涉及当日买入后卖出，未说明可卖底仓或适用的回转条件。不能假定新买的普通股能在收盘前直接卖出。',
    'intraday':'放弃条件依赖盘中时间、量价路径或催化剂时点，日线与公告首见时间无法检验。',
    'ownership':'账户记录没有识别其他交易者的身份、杠杆及资金来源。需要订单流或投资者分类资料。',
    'direction':'叙述中的收益方向与预先登记的机制存在冲突，停止采纳该解释。',
    'coexist':'两种解释可以同时出现，单独的组间差异难以识别各自作用。',
    'missing':'本轮没有足够的非重叠批次或数据覆盖，不能把样本均值当成稳定规律。',
    'sensitivity':'改变样本范围后方向翻转，不能据此判断机制。',
    'unmeasured':'模型提出的放弃条件超出本轮已计算的统计量，仅检验了可量化的方向预测。',
}


def inspect_card(card):
    """Conservative alerts on unverified premises, never assertions about trader intent."""
    body='。'.join(card[k] for k in ('actor','funding','friction','transmission'))
    flags=[]
    round_trip=(re.search('日内回转|当天回转|当日回转|日内做踢|当日做踢',body) or
                (re.search('开盘|当日|日内|早盘|当天|尾盘|收盘前|午后',body) and
                 re.search('买入|建仓|开仓|购入|追涨|进场',body) and
                 re.search('卖出|平仓|出货|抛出|清仓|止损离场|兑现离场',body)))
    if round_trip and not re.search('底仓|隔夜持仓|上日持仓|昨日持仓|已有持仓|可卖库存|可卖持仓|已交收',body):
        flags.append('settlement')
    abandon=card['abandon_if']
    if re.search('分钟|小时|分时|逐笔|盘中|开盘后|成交量|持续放量|盘口|盘内|日内路径|委托|订单流|主力|资金流|尾盘|催化剂',abandon):
        flags.append('intraday')
    elif not re.search('剔除任一批后仍与预期方向相反',abandon):
        flags.append('unmeasured')
    text=card['transmission']
    if ((card['mechanism'] in ('pressure','opening') and re.search('持续上涨|持续跑赢|相对收益为正|相对表现更强|收益持续为正',text))
            or (card['mechanism']=='continuation' and re.search('持续下跌|持续跑输|相对收益为负|相对表现更弱|收益持续为负',text))):
        flags.append('direction')
    return flags+['ownership']


def _matched_spreads(groups):
    # Two equally weighted strata in each comparison. A missing cell cannot be treated as zero.
    if any(not groups.get((r,g)) for r in (True,False) for g in (True,False)):
        return None,None
    x={k:mean(v) for k,v in groups.items()}
    rank=avg(x[True,g]-x[False,g] for g in (True,False))
    gap=avg(x[r,True]-x[r,False] for r in (True,False))
    return rank,gap


def crossed(rows,horizon=1):
    """Descriptive 2x2 contrasts for a strength vs overnight opening-gap explanation."""
    h=str(horizon)
    totals=Counter(t['signal'] for t in rows)
    outcomes=[]
    for day,targets in sorted(first._groups(first._eligible(rows)).items()):
        cells=defaultdict(list)
        for t in targets:
            if t['opening_gap'] is None:
                continue
            cell=(t['rank']<=totals[day]//2,t['opening_gap']>0)
            cells[cell].append(first._excess(t,h))
        rank,gap=_matched_spreads(cells)
        counts=[len(cells[r,g]) for r in (True,False) for g in (True,False)]
        outcomes.append(dict(signal=day,first=targets[0]['first'],end=targets[0]['outcomes'][h]['end'],
                        count=sum(counts),smallest=min(counts),cells=counts,rank=rank,gap=gap))
    result={}
    for key in ('rank','gap'):
        valid=[r for r in outcomes if r[key] is not None]
        value=avg(r[key] for r in valid)
        independent=nonoverlap([dict(**r,value=r[key]) for r in valid])
        flips=[]
        for row in valid:
            other=avg(r[key] for r in valid if r is not row)
            if other is not None and other*value<0:
                flips.append(row['signal'])
        result[key]=dict(mean=value,valid=len(valid),nonoverlap=len(independent),flips=flips)
    return dict(horizon=horizon,rows=outcomes,**result)


def event_links(bundle):
    """Map retrieved disclosures to target outcomes. Never invent an industry-wide shock."""
    rows=bundle['report']['diagnosis']['targets']
    attached=defaultdict(list)
    for r in rows:
        attached[r['signal']].append(r)
    by_industry=defaultdict(list)
    direct=[]
    for e in bundle['packet']['records']:
        if e['scope']!='signal' or e['kind'] not in ('industry','announcement'):
            continue
        if e['kind']=='industry':
            by_industry[e['signal'],e['sector'],e['category']].append(e)
            continue
        matches=[r for r in attached[e['signal']] if r['instrument']==e['instrument']]
        if len(matches)!=1:
            raise ValueError('公告未关联唯一信号目标')
        stock=matches[0]
        y=stock['outcomes'].get('1',{})
        relative=(y['value']-y['peer']) if y.get('value') is not None and y.get('peer') is not None else None
        direct.append(dict(ref=e['ref'],signal=e['signal'],instrument=e['instrument'],flag=e['flag'],
                           category=e['category'],rank=stock['rank'],first=stock['first'],relative=relative))
    groups=[]
    for (day,sector,category),items in sorted(by_industry.items()):
        if not sector or any(t['instrument'] in {r['instrument'] for r in attached[day]} for t in items):
            raise ValueError('同行事件与目标公告范围不符')
        affected=[r for r in attached[day] if r['sector']==sector]
        if not affected:
            raise ValueError('同行证据未对应信号日行业')
        n=len({r['instrument'] for r in items})
        groups.append(dict(signal=day,sector=sector,category=category,issuers=n,targets=len(affected),
                           clues=[v['ref'] for v in items],cluster=n>1))
    return dict(announcements=direct,industries=groups)


def audit(bundle):
    """Post-review decision applies only to this archived study. It cannot confer trading authority."""
    study=bundle['study']
    cards,checks=study['cards'],study['checks']
    review=study['review']
    reasons={}
    for card,c in zip(cards,checks[:2],strict=True):
        flags=inspect_card(card)
        if 'few' in c['issues'] or 'coverage' in c['issues']:
            flags.append('missing')
        if 'flip' in c['issues']:
            flags.append('sensitivity')
        reasons[card['id']]=flags
    a,b=checks[:2]
    opposite=(a['tool']==b['tool'] and a['days']==b['days'] and a['direction']==-b['direction'])
    if not opposite:
        for group in reasons.values():
            group.append('coexist')
    priority=review['priority']
    if priority in reasons and set(reasons[priority])&{'settlement','direction','coexist','missing','sensitivity'}:
        priority='undecided'
    decision=review['conclusion'] if priority==review['priority'] else '研究复核后暂时无法区分解释，先补足约束条件和反例。'
    application='仅限本报告的待检验解释。不可据此推断真实投资者行为、预测收益或修改账户。'
    if 'settlement' in reasons['A']+reasons['B']:
        decision+=' 日内卖出的说法缺少可卖持仓依据。'
    if 'intraday' in reasons['A']+reasons['B']:
        decision+=' 盘中放弃条件尚未检验。'
    pair={x['mechanism'] for x in cards}=={'pressure','opening'}
    diagnostic=crossed(bundle['report']['diagnosis']['targets']) if pair else None
    return dict(version=VERSION,study=digest(study),flags=reasons,priority=priority,conclusion=decision,
                boundary=application,crossed=diagnostic,events=event_links(bundle),
                authority='observation_only')
