"""Shared Chinese presentation of verified facts. No document body or local path in exports."""
from __future__ import annotations

from datetime import datetime
from html import escape
from zoneinfo import ZoneInfo
import re

from economic_audit import EXCHANGE,FLAGS,audit
from economic_inputs import digest,avg
from economic_mechanisms import NEXT,REASONS,FALSIFIER
from economic_study import STATUS,FOCUS,verify
from economic_store import memory,scope

STATE={'unknown':'缺数据','narrow':'上涨面较窄','broad_up':'上涨面较宽'}
MODE={'model':'模型研究','local':'本地复核'}
MARK={'pass':'已核对','review':'需复核','insufficient':'证据不足'}
CATEGORY={'report':'研报','paper':'论文','note':'研究资料','announcement':'目标公告','industry':'同行公告'}
WINDOW={'signal':'信号前可见','reaction':'事后反应','background':'背景阅读'}
SIGN={'support':'支持方向检索','oppose':'反对方向检索'}
EVENT={'risk':'风险线索','offset':'相反线索','context':'其他披露'}
TRIAL={'SCREEN_FAILED':'预筛未通过','BLOCKED':'执行阻断','REVIEW_ONLY':'仅待开发复核',
       'NO_ADVANCE':'不推进','RESERVED':'已锁定名额'}
TOPICS=[('actor','谁在交易'),('funding','资金从哪里来'),('friction','为何可能定价偏离'),
        ('transmission','如何影响收益'),('invalid_when','何时不成立'),('abandon_if','什么证据会让模型放弃'),
        ('implication','程序核对的方向预测')]
DESIGN=('同一批目标从信号日后的首个交易日开盘算起。用未入选股票估计行业均值和对数流通市值影响。'
        '四种对照使用相同目标和控制股票。扣除行业与市值后的差额仍可能含有其他风格。')
EXECUTION=('用计划买入日收盘后的实际持仓与目标权重逐项比较，含非目标股票和剩余现金，取绝对差之和的一半。'
           '按实际买入金额加权，把同一批买入与原计划开盘、实际买入日开盘作比较，均在成交当天收盘结束。'
           '该价格差已含实际成交的价格影响，不能再扣一次费用。')
PIT=('按每个信号日上海时间 15 时先检查资料是否可见，再排序。未知时间材料只能作为事后背景。'
     '检索方向描述搜索问题，命中篇数不能作为赞成票。同行公司的披露只能提供行业线索。')
EXPLORE=('单批结果同权平均。四个持有期使用共同到期的股票和批次，成交偏差单独按买入记录核对。'
         '逐批剔除时只删除该批，另按时间顺序保留互不重叠的窗口。两种检查都使用这段历史。')
LIMIT=('一次独立的开发试验只允许改变目标名单的保留条件。既不反转原信号，也不修改成本、持仓数量、调仓频率或阈值。'
       '失败计入预算，不能换名重试。开发期早于本次回放，不构成独立前向验证。')


def fmt(x,unit='',digits=2,signed=True):
    if x is None:
        return '—'
    return (f'{x*100:+.{digits}f}' if signed else f'{x*100:.{digits}f}')+unit


def weight(x):
    return fmt(x,'%',1,False)


def shanghai(value):
    return datetime.fromisoformat(value).astimezone(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M')


def check_table(checks):
    return [{'检验':c['id'],'比较项':c['label'],'持有期':str(c['days'])+' 日','预期':'正' if c['direction']==1 else '负',
             '均值（百分点）':fmt(c['mean'],digits=3),'有效批次':c['valid'],'不重叠批次':len(c['disjoint']),
             '删批变号':len(c['flips']),'本期判断':STATUS[c['status']]} for c in checks]


def check_detail(c):
    return [{'信号日':r['signal'],'可交易起点':r['first'],'观察截至':r['end'] or '未到期','有效数':r['count'],
             '该批（百分点）':fmt(r['value'],digits=3),'剔除后（百分点）':fmt(r['removed'],digits=3),
             '变号':'是' if r['signal'] in c['flips'] else '—',
             '不重叠子集':'纳入' if r['signal'] in c['disjoint'] else '—'} for r in c['rows']]


def crossing_rows(diag):
    return [{'信号日':r['signal'],'完整股票数':r['count'],'四组名额':' / '.join(map(str,r['cells'])),
             '控制高开后的排名差':fmt(r['rank'],digits=3),'控制排名后的高开差':fmt(r['gap'],digits=3)}
            for r in diag['rows']]


def availability_rows(bundle):
    from economic_controls import availability
    def count(d):
        return f"{d['positive']} / {d['negative']} / {d['shared']}"
    return [{'信号日':r['day'],'可排序片段':r['available'] if r['available'] is not None else '—',
             '论文':r['papers'],'研报':r['reports'],'A 正 / 反 / 共有':count(r['A']),
             'B 正 / 反 / 共有':count(r['B']),'目标公告':r['announcements'],'同行公告':r['peer']}
            for r in availability(bundle)]


def regime_rows(bundle,controls=None):
    from economic_controls import regimes
    return [{'持有期':str(x['horizon'])+' 日','较窄批次':x['narrow_n'],'较窄时均值':fmt(x['narrow'],digits=3),
             '较宽批次':x['broad_n'],'较宽时均值':fmt(x['broad'],digits=3),'窄减宽':fmt(x['spread'],digits=3),
             '不重叠批次':x['disjoint'],'本期判断':STATUS[x['status']]} for x in regimes(bundle,controls)]


def group_rows(controls):
    return [{'信号日':r['signal'],'行业':r['sector'],'同类披露':r['category'],'不同公司数':len(r['issuers']),
             '关联目标':len(r['targets']),'可比目标':r['matched'],'首日相对同行':fmt(r['mean'],digits=3),
             '其他行业目标相对同行':fmt(r['rest'],digits=3)} for r in controls['groups']]


def supplement_text(controls):
    return [f"{day} 在原回放价格表起点之前，另查已登记同日收盘与前收盘，"
            f"覆盖 {x['count']:,}/{x['universe']:,} 只，上涨占比 {fmt(x['breadth'],'%',2,False)}。这是模型研究后的本地补充。"
            for day,x in (controls or {}).get('market',{}).items()]


REGIME_NOTE=('在四个期限都到期的同一批目标中，比较上涨面较窄和较宽时的同行相对表现，按批次等权，单位为百分点。'
             '任一组的不重叠批次少于两批时，保留差值并标明证据不足。')
GROUP_NOTE=('在每个信号日前七个自然日至当日收盘的可见公告中，按同期行业和标题类别合并，排除目标公司。'
            '至少两家公司有同类披露才列为一组。逐家公司去重，同一披露可能对应多个类别或信号日。'
            '这里比较首日相对同行表现，单位为百分点。多家公司同时披露不能证明发生行业冲击。')
AVAILABILITY_NOTE=('正、反、共有分别表示仅支持方向、仅反对方向和两个方向都检索到的文献来源数。'
                   '每一行按当时可见的材料独立计算，不能跨日累计。公告列为本轮提取的目录条数。')


def market_rows(inputs,controls=None):
    additional=(controls or {}).get('market',{})
    return [{'信号日':b['signal'],'计划成交日':b['first'],'市场状态':STATE[b['market']['state']],
             '上涨占比':weight(b['market']['breadth']),'等权涨跌':fmt(b['market']['market'],'%'),
             '报价数':b['market']['count'],'目标平均跳空':fmt(b['gap'],'%'),
             '行业覆盖':f"{b['sector']}/{b['targets']}",'市值覆盖':f"{b['size']}/{b['targets']}"}
            for raw in inputs['batches'] for b in [dict(raw,market=additional.get(raw['signal'],raw['market']))]]


def style_rows(inputs,matched=True):
    rows=[]
    for h in ('1','3','5','10'):
        cols=[b['style'][h] for b in inputs['batches'] if b['style'][h]['common' if matched else 'count']]
        group='matched' if matched else 'observed'
        def metric(name):
            return fmt(avg(x[group][name] for x in cols),digits=3)
        rows.append({'持有期':h+' 日','批次':len(cols),'目标名额':sum(x['common' if matched else 'count'] for x in cols),
                '目标绝对收益':metric('raw'),'未调整相对收益':metric('unadjusted'),
                '仅市值调整':metric('size'),'仅行业调整':metric('industry'),'行业和市值调整':metric('joint')})
    return rows


def execution_rows(inputs):
    rows=[]
    for b in inputs['batches']:
        x=b['execution']
        delayed=sum(f['when']>b['first'] for d in x['detail'] for f in d['fills'])
        rows.append({'信号日':b['signal'],'目标偏离':weight(x['distance']),'非目标仓位':weight(x['off_target']),
            '有买入的目标':x['bought'],'延后首次买入':x['delayed'],'匹配买单':f"{x['matched_lots']}/{x['lots']}",
            '延后成交笔数':delayed,'时点差':fmt(x['delay'],digits=3),'价格差':fmt(x['price'],digits=3)})
    return rows


def evidence_rows(bundle,records=None):
    labels={c['mechanism']:c['id'] for c in bundle['study']['cards']}
    result=[]
    for e in bundle['packet']['records'] if records is None else records:
        tags=' · '.join(labels[m]+' '+SIGN[s] for m,s in e['roles'])
        result.append({'证据编号':e['ref'],'用途':WINDOW[e['scope']],'信号日':e['signal'] or '—',
                       '首见时间（上海）':shanghai(e['available']) if e['available'] else '未作信号证据',
                       '类型':CATEGORY[e['kind']],'方向或类别':tags or e.get('category','—'),
                       '标题':e['title']})
    return result


def event_rows(events):
    return [{'信号日':r['signal'],'代码':r['instrument'],'目标排名':r['rank'],'公告类别':r['category'],
             '首日相对同行（百分点）':fmt(r['relative'],digits=3),'证据编号':r['ref']}
            for r in events['announcements']]


def evaluation_rows(study):
    return [{'检查':r['name'],'状态':MARK[r['status']],'判断依据':r['note']} for r in study['evaluation']]


def retrieval_table(study):
    d=study['retrieval']['directions']
    return [{'解释':c['id']+' · '+c['title'],'支持检索（篇）':d[c['mechanism']]['support'],
             '反对检索（篇）':d[c['mechanism']]['oppose'],'两侧相同来源':d[c['mechanism']]['shared']}
            for c in study['cards']]


def decision_rows(bundle,reviewed):
    r=bundle['study']['review']
    alt=bundle['study']['actions'][3]['alternative']
    who='模型' if bundle['engine']=='model' else '规则'
    return [{'步骤':'初判','结果':FOCUS[r['before']]},
            {'步骤':'独立反方' if bundle['engine']=='model' else '本地反例规则',
             '结果':r['opposition']['check']+' · '+r['opposition']['text']+NEXT[alt]},
            {'步骤':who+'修订','结果':FOCUS[r['requested']]+'。'+r['reason']['check']+' · '+r['reason']['text']},
            {'步骤':'程序复核','结果':FOCUS[reviewed['priority']]+'。'+NEXT[r['next']]}]


def cost_bridge(bundle):
    parts=bundle['report']['diagnosis']['parts']
    initial=bundle['report']['replay_context']['initial_cash_cents']
    labels={'market':'市场共同涨跌','sector':'行业差异','selection':'同行内个股差异','execution':'交易费用与冲击','other':'其余差额'}
    return [{'来源':labels.get(k,k),'损益（元）':f'{parts[k]/100:+,.2f}',
             '对初始资金贡献（百分点）':fmt(parts[k]/initial,digits=3)} for k in labels if k in parts]


def concise(bundle,reviewed):
    finding=bundle['study']['verified_finding']
    sc=bundle['inputs']['size_coverage']
    income={x['id']:x['value'] for x in bundle['report']['facts']}
    head='本期净收益 '+fmt(income['net_return'],'%')+'。'
    if finding:
        head+=f"已按 {finding['fills']} 笔模拟成交核对，交易成本拖累 {abs(finding['drag'])*100:.2f} 个百分点。"
    if sc['complete']<sc['days']:
        head+=f"持仓市值资料完整的只有 {sc['complete']}/{sc['days']} 天，仍无法排除规模影响。"
    return head+reviewed['conclusion']


def initial_text(bundle):
    review=bundle['study']['review']
    title=next((c['title'] for c in bundle['study']['cards'] if c['id']==review['before']),None)
    return ('初判倾向'+title) if title else '初判也无法区分'


def trial_notes(out):
    items=[out['reason'] if TRIAL[out['state']] in out['reason'] else TRIAL[out['state']]+'。'+out['reason']]
    if out.get('reused'):
        items.append('相同母因子、方向和开发合同已有结果，本次引用原收据，没有新增试验。')
    if 'screen' in out:
        p=out['screen']
        items.append(f"{p['start']} 至 {p['end']}，共 {p['days']} 个信号日，排名相关均值 RankIC 为 {p['rankic']:+.5f}，"
                     f"稳定性指标 ICIR 为 {p['icir']:+.4f}，覆盖率 {weight(p['coverage'])}。")
        t=p['thresholds']
        items.append(f"预设要求为 RankIC 绝对值至少 {t['min_abs_rankic']}，ICIR 至少 {t['min_icir']}，覆盖率至少 {weight(t['min_coverage'])}。")
        if 'targets' in out:
            x=out['targets']
            items.append(f"不含初次建仓，{x['rebalances']} 次调仓、{x['slots']:,} 个目标名额中，"
                         f"原名单替换 {x['baseline']:,} 个，保留缓冲后替换 {x['augmented']:,} 个。目标变化不能直接换算成节省的费用。")
    if out['state']=='SCREEN_FAILED':
        items.append('未进入配对成交，实际成本变化、扣费收益差和回撤差均未测量。')
    if 'metrics' in out:
        for k,label in [('baseline','原名单'),('augmented','保留缓冲')]:
            a=out['metrics'][k]
            items.append(f"{label}扣费收益 {fmt(a['net'],'%')}，回撤 {weight(a['drawdown'])}，换手 {a['turnover']:.3f}。")
        items.append(f"日均扣费增量置信下限 {out['hac_bp']['lower']:+.3f} 个基点。")
    return items

def cell(value):
    text=escape(str(value)).replace('\n',' ').replace('\r',' ')
    return re.sub(r'([|*\[\]`\\])',r'\\\1',text)


def table(rows):
    if not rows:
        return ['本次没有相应证据。','']
    def line(cells):
        return '| '+' | '.join(cell(x) for x in cells)+' |'
    return [line(rows[0]),line(['---']*len(rows[0])),*[line(row.values()) for row in rows],'']


def markdown(bundle,trial=None,controls=None):
    verify(bundle)
    if controls:
        from economic_controls import validate
        validate(bundle,controls)
    data=bundle['inputs']
    study=bundle['study']
    sc=scope(bundle)
    reviewed=audit(bundle)
    memo=memory(bundle,reviewed)
    lines=['# 历史业绩归因与经济机制复核','',
        f"{cell(sc['account'])} · {sc['first']} 至 {sc['last']} · {cell(sc['benchmark'] or '无基准')}  ",
        f"公式 `{sc['formula']}`，方向 {sc['direction']:+d}。{MODE[bundle['engine']]}，完成于上海时间 {shanghai(bundle['created_at'])}。",'',
        '## 本期可以确认什么','',concise(bundle,reviewed),'',reviewed['boundary'],'',*table(cost_bridge(bundle)),
        '上表以初始资金为分母，按回放账本的市场和同行口径拆解。相对所选指数的超额收益需另行计算。','',
        '## 一、先提出两种解释','',FALSIFIER,'']
    for c in study['cards']:
        lines+=['### '+c['id']+' · '+c['title'],'']
        lines+=table([{'问题':label,'假设与检验条件':c[k]} for k,label in TOPICS])
        lines+=[*['- '+FLAGS[t] for t in reviewed['flags'][c['id']]],'']
    if any('settlement' in issues for issues in reviewed['flags'].values()):
        lines+=['普通股回转约束请参阅[上交所交易规则第 3.1.4 至 3.1.5 条]('+EXCHANGE+')。','']
    lines+=['## 二、统计检验与交易核对','',EXPLORE,'',*table(check_table(study['checks']))]
    for c in study['checks']:
        lines+=['### '+c['id']+' · '+c['label'],'',
                '不重叠子集均值为 '+fmt(c['nonoverlap_mean'],digits=3)+' 个百分点。' if c['nonoverlap_mean'] is not None else '不重叠子集不足以计算均值。',
                ' '.join(REASONS[t] for t in c['issues']),'',*table(check_detail(c))]
    d=reviewed['crossed']
    if d:
        lines+=['### 事后补充检验','',
                '将目标按排名前后半组和是否高开分成四组，在另一条件相同时比较首日同行相对表现，再等权平均。差值单位为百分点。只用于检查两种解释是否混在一起。','',
                *table(crossing_rows(d))]
    coverage=data['size_coverage']
    lines+=['### 信号日市场与风格覆盖','',*table(market_rows(data,controls)),*supplement_text(controls),'',
            REGIME_NOTE,'',*table(regime_rows(bundle,controls)),
            f"市值原始覆盖 {coverage['original']}/{coverage['days']} 天，纳入合规补录后有数据 {coverage['available']} 天，"
            f"按持仓金额平均覆盖 {weight(coverage['mean_weight'])}。未用其他日期填充。",'',DESIGN,'',
            '按四个持有期共同可用的目标计算，各批等权，单位为百分点。','',*table(style_rows(data)),
            '按各期限可用目标单独计算，名单可能不同。','',*table(style_rows(data,False)),
            '### 目标与实际执行','',EXECUTION+'时点差和价格差以百分点计。','',*table(execution_rows(data)),
            '## 三、检索当时可见的正反线索','',PIT,'',*table(retrieval_table(study))]
    lines+=[AVAILABILITY_NOTE,'',*table(availability_rows(bundle))]
    if controls:
        lines+=['### 行业披露分组与原始来源','',GROUP_NOTE,'',
                f"共 {len(controls['groups'])} 组。补充材料指纹 `{digest(controls)}`。",'',
                *table(group_rows(controls))]
    retrieval=study['retrieval']
    lines+=[f"信号前可见目标公告 {retrieval['announcements']} 份，同行披露 {retrieval['industry_events']} 份，"
            f"事后反应 {retrieval['later_reactions']} 份，背景资料 {retrieval['background']} 份。各类按来源去重。",'',
            *table(event_rows(reviewed['events'])),'## 四、反方复核与研究记忆','',
            *table(decision_rows(bundle,reviewed)),*table(evaluation_rows(study)),
            memo['category']+'。'+memo['inference_limit'],'']
    if bundle['calls']:
        lines+=['研究员与反方使用同一配置的独立任务。反方没有看到研究员的初判。','',
                *table([{'步骤':r['step'],'角色':'反方' if r['role']=='critic' else '研究员',
                    '模型':r['returned'] or r['requested'],'任务编号':r['task'],'请求摘要指纹':r['request_sha256']} for r in bundle['calls']])]
    lines+=['## 五、受约束的因子迭代','',LIMIT,'']
    if trial:
        lines+=['母因子原方向，历史沪深 300，五日调仓，目标 30 只。仅保留上次仍进入前 35 名的目标。开发预筛与后续成交测试使用固定协议。','',
                *trial_notes(trial),'','试验编号 `'+trial['trial']+'`。','']
        if trial.get('style'):
            s=trial['style']['rankic']['parent']
            lines+=['开发期四组同样本的 RankIC 仅用作诊断，不能代替此次回放的风格控制。','',
                    *table([{'原始':s['raw'],'仅市值中性':s['size'],'仅行业中性':s['industry'],'双中性':s['joint']}])]
    else:
        lines+=['未取得配套实验收据。','']
    lines+=['## 研究范围与凭证','',
            f"回放数据集 {cell(sc['dataset'])}，执行合同 `{sc['contract'] or '待补全'}`。  ",
            f"研究指纹 `{digest(bundle)}`，报告 `{sc['inputs']}`。  ",
            f"账本 `{memo['journal']}`，行情与暴露 `{memo['source_version']}`。  ",
            f"计算版本 {memo['version']}，实现指纹 `{memo['code_version']}`。  ",
            f"输入 `{memo['inputs']}`，资料 `{memo['evidence']}`，本地复核 `{memo['audit']}`。",'',
            '### 证据目录','',
            '仅列标题与证据编号。可在本机研究页面逐项核对片段、页码、链接和可见时间。','',
            *table(evidence_rows(bundle))]
    if controls:
        notices={r['id']:r for g in controls['groups'] for r in g['issuers']}
        lines+=['### 行业披露原始编号','',
                *table([{'发布日期':r['published_day'],'首见时间（上海）':shanghai(r['first_seen']),
                         '公司':r['stock'],'原始编号':r['id'],'公告标题':r['title']}
                        for r in sorted(notices.values(),key=lambda x:(x['first_seen'],x['id']))])]
    return '\n'.join(lines)
