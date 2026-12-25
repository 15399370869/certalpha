"""Bounded, replayable five-step historical review with an isolated opposing reviewer."""
from __future__ import annotations

from datetime import datetime,timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from attribution_research import batch_analysis
from economic_inputs import VERSION as INPUT_VERSION, digest,avg
from economic_mechanisms import (NEXT, PATHS, REASONS, TOOL_NAMES, FUNDING,
    check, choice, compress, mechanism_cards, periods, plan_tests, probes, shape)
import economic_evidence as evidence

VERSION='economic-study/v2'
STEPS=('先写明两种经济机制与放弃条件','根据预期选择对照方法','查看分批结果并寻找反例',
       '由未看到初判的反方独立复核','结合反方证据修订结论')
FOCUS={'A':'优先复核 A','B':'优先复核 B','undecided':'暂时无法区分'}
STATUS={'insufficient':'证据不足','drop':'放弃本期优先解释','mixed':'不同批次相互矛盾','consistent':'本期方向相符'}
SYSTEM=('你是历史回放研究员。只能返回本轮要求的 JSON 对象。只分析经济假设，禁止交易建议、虚构数值、'
        '识别个股或把回放结果写成因果。只读统计单位是百分点。检索命中数量不代表支持票数。')
DESIGN_PROMPT=('本研究采用普通股收盘信号和次日开盘成交的日频回放。参与者和资金来源只能作为待验证假设。'
               '不能假定当日新买入的股票可在收盘前卖出。涉及回转必须解释底仓和可卖约束。'
               '只有日线、同行相对收益、开盘跳空、每日市场广度、历史风格和模拟成交统计。'
               '没有真实投资者身份、逐分钟价格、委托队列和资金流。把这些盲点留作限制。'
               '放弃条件必须能用上述日频观察判断，不能以盘中催化剂或账户行为作为唯一反例。'
               '优先选择对同一日频现象给出相反方向预期的机制。')


def ledger_finding(report):
    """Only a reconciled mechanical debit is eligible for a cost-control experiment."""
    facts={f['id']:f['value'] for f in report['facts']}
    ctx=report['replay_context']
    if (not {'gross','cost_drag','net_return','cost','stock_gap','cost_gap'}<=facts.keys()
            or not ctx.get('fills') or len(ctx['fills'])!=ctx.get('total_fills')):
        return None
    keys=('commission_cents','stamp_tax_cents','slippage_cents','impact_cents')
    if any(type(t.get(k))!=int or t[k]<0 for t in ctx['fills'] for k in keys):
        return None
    fees=sum(t[k] for t in ctx['fills'] for k in keys)
    pnl=sum(r['pnl_cents'] for r in ctx['daily'])
    cash=ctx['initial_cash_cents']
    parts=report['diagnosis']['parts']
    if (cash<=0 or fees<=0 or pnl>=0 or sum(parts.values())!=pnl or parts['execution']!=-fees
            or abs(facts['cost_gap'])>1e-9 or abs(facts['stock_gap'])>1e-9
            or any(not math.isclose(x,y,rel_tol=0,abs_tol=1e-7) for x,y in (
                (fees/100,facts['cost']),(-fees/cash,facts['cost_drag']),(pnl/cash,facts['net_return']),
                ((pnl+fees)/cash,facts['gross'])))):
        return None
    return dict(kind='verified_execution_debit',cost_cents=fees,drag=-fees/cash,
                gross=(pnl+fees)/cash,fills=len(ctx['fills']),refs=['cost','gross','cost_drag','net_return'],
                limit='核实了成本扣减，尚未证明换手过高或改变规则后收益会提高。')


def validate_inputs(report,inputs):
    from review_store import verify
    verify(report)
    journal=next((r['locator'] for r in report['evidence'] if r['id']=='journal'),None)
    if (report['kind']!='historical_replay' or not report['scope'].get('account')
            or inputs['version']!=INPUT_VERSION or inputs['report_sha256']!=report['report_sha256']
            or not journal or journal!=inputs['journal_sha256']
            or inputs['sources']!=report['diagnosis']['sources']
            or digest(inputs['baseline'])!=digest(batch_analysis(report['diagnosis']['targets']))):
        raise ValueError('冻结输入与历史报告不匹配')
    if inputs['baseline']['groups']<2:
        raise ValueError('四个期限共同可比批次不足两批，不调用模型')
    dates=[d['date'] for d in report['replay_context']['daily']]
    batches=inputs['batches']
    if [b['signal'] for b in batches]!=[r['signal'] for r in inputs['baseline']['batches']]:
        raise ValueError('调仓日期或批次数变化')
    for b in batches:
        targets=[t for t in report['diagnosis']['targets'] if t['signal']==b['signal']]
        if (b['targets']!=len(targets) or any(t['first']!=b['first'] for t in targets)
                or b['first']<=b['signal'] or b['first'] not in dates):
            raise ValueError('调仓名额或时点错误')
        for h,row in b['style'].items():
            if row['end'] and (row['end'] not in dates or dates.index(row['end'])-dates.index(b['first'])+1!=int(h)):
                raise ValueError('持有期限越界')
            if not 0<=row['common']<=row['count']<=b['targets']:
                raise ValueError('中性化样本数量不符')
        ex=b['execution']
        if ex['matched_lots']>ex['lots'] or (ex['matched_lots'] and not math.isclose(
                ex['actual']-ex['ideal'],ex['delay']+ex['price'],abs_tol=1e-10)):
            raise ValueError('成交时点分解不平')


def local_mechanisms(report):
    expression=report['replay_context']['expression'].replace(' ','')
    ids=('pressure','continuation') if expression in ('($close-$open)/$open','($close-$open)/($high-$low+1e-12)') and report['replay_context']['direction']==1 else ('style','liquidity')
    items=[]
    for name in ids:
        data=PATHS[name]
        items.append(dict(mechanism=name,actor=data['actors'][0],funding=FUNDING[name],friction=data['friction'],
            transmission=data['path'],invalid_when=data['fails'],abandon_if='剔除任一批后仍与预期方向相反时放弃优先解释'))
    return dict(hypotheses=items)


def first_task(report,inputs):
    # No account ID, instrument, path, raw fills, document text, names or free-form notes.
    ctx=report['replay_context']
    expr=ctx.get('expression') or ''
    if not re.fullmatch(r'[a-zA-Z0-9_.$+\-*/(), <>:=]{1,255}',expr):
        raise ValueError('公式含有不允许外发的内容')
    facts={i['id']:i['value'] for i in report['facts']}
    aggregates={key:round(100*facts[key],5) for key in ('net_return','gross','cost_drag','relative_excess')
                if type(facts.get(key)) in (float,int)}
    aggregates['cohorts']=len(inputs['batches'])
    aggregates['matched_cohorts']=inputs['baseline']['groups']
    aggregates['days_with_size']=inputs['size_coverage']['available']
    aggregates['holding_days']=inputs['size_coverage']['days']
    return dict(formula=expr,direction=ctx['direction'],summary=aggregates,
                mechanisms={m:p['title'] for m,p in PATHS.items()})


def tool_menu(cards):
    return {c['id']:{name:dict(metric=TOOL_NAMES[name],expected=sign,horizons=periods(name))
        for name,sign in PATHS[c['mechanism']]['tests'].items()} for c in cards}


def critic_menu(checks,inputs,packet):
    # Precommitted, machine-verifiable objections. No author's recommendation is an input.
    reasons={}
    for c in checks:
        for issue in c['issues']:
            reasons[c['id']+'_'+issue]=dict(check=c['id'],issue=issue,text=REASONS[issue])
    coverage=inputs['size_coverage']
    if not coverage['days'] or coverage['complete']<coverage['days']:
        reasons['SIZE']=dict(check='SIZE',issue='coverage',text=REASONS['coverage'])
    reasons['RAG']=dict(check='RAG',issue='retrieval',text=REASONS['retrieval'])
    reasons['OTHER']=dict(check='AB',issue='alternate',text=REASONS['alternate'])
    return reasons


def _audit(action,menu):
    shape(action,['objection','alternative'])
    choice(action['objection'],menu)
    choice(action['alternative'],NEXT)


def _closing(action,menu):
    shape(action,['priority','evidence','next'])
    choice(action['priority'],FOCUS)
    choice(action['evidence'],menu)
    choice(action['next'],NEXT)


def review_decision(cards,checks,initial,critique,final,menu):
    # Two authors cannot vote a weak/overlapping sample into confirmation.
    allowed=[]
    for c in checks[:2]:
        if c['status']!='consistent':
            continue
        if initial['probe'].startswith(c['id']+'_') and checks[2]['status']!='consistent':
            continue
        if c['tool'] in ('entry_price','entry_delay','fill_spread'):
            continue
        if menu[critique['objection']]['check']==c['id']:
            continue
        allowed.append(c['id'])
    selected=final['priority']
    if selected not in allowed:
        selected='undecided'
    objection=menu[critique['objection']]
    reason=menu[final['evidence']]
    text=('目前的对照无法区分两种解释。' if selected=='undecided' else
          '仅在本期优先复核假设 '+selected+'，还需独立样本。')
    challenged=initial['probe'][0]
    return dict(before=initial['priority'],challenge=challenged,opposition=objection,reason=reason,
                requested=final['priority'],priority=selected,permitted=allowed,
                changed=initial['priority']!=selected,limited=final['priority']!=selected,
                conclusion=text+objection['text']+NEXT[final['next']],
                next=final['next'],formal_effect='NOT_ESTABLISHED',causality='NOT_ESTABLISHED')


def evaluation(cards,checks,inputs,packet,decision):
    rows=[]
    def add(name,status,note):
        rows.append(dict(name=name,status=status,note=note))
    add('机制完整性','pass','两条解释分别注明主体、资金来源、定价摩擦、传导路径、失效环境和放弃条件。仅核验结构，资金来源仍属假设。')
    tests={(c['tool'],c['days']) for c in checks[:2]}
    divergent=checks[0]['direction']!=checks[1]['direction']
    add('区分竞争解释','pass' if divergent and len(tests)==1 else 'review',
        '同一统计量给出相反预测。' if divergent and len(tests)==1 else '两项观测可能同时出现，仍需能区分两种机制的检验。')
    c=checks[2]
    add('主动寻找反例','pass' if c['valid']>=2 else 'insufficient',
        '只改动一个条件并保留逐批结果。' if c['valid']>=2 else '补充检验可用批次过少。')
    add('窗口重叠','review' if any('overlap' in r['issues'] for r in checks) else 'pass',
        '按最早可用日期确定不重叠子集。不同窗口仍可能处于相同市场状态。')
    coverage=inputs['size_coverage']
    add('市值与行业覆盖','pass' if coverage['days'] and coverage['days']==coverage['complete'] and
        all(r['size']==r['sector']==r['targets'] for r in inputs['batches']) else 'insufficient',
        '分别核对持仓金额与信号日目标名额，不用最近一次市值代替。')
    both=all(i['support']>i['shared'] and i['oppose']>i['shared'] for i in evidence.summary(packet)['directions'].values())
    add('正反线索','review' if both else 'insufficient',
        '两侧检索各有不同来源，文献对本机制的适用性待核。' if both else '缺少当时可用的双向独立线索。')
    add('结论边界','pass' if not decision['limited'] else 'review',
        '模型提议超出证据范围，程序已限制。' if decision['limited'] else '结论保留探索性质，未授予正式资格。')
    add('独立样本','insufficient','使用同一历史报告，删批与反方意见不构成独立样本。')
    return rows


def reconstruct(report,inputs,packet,actions):
    validate_inputs(report,inputs)
    if not isinstance(actions,list) or len(actions)!=5:
        raise ValueError('五步研究记录不完整')
    mechanisms,plan,initial,critique,final=actions
    cards=mechanism_cards(mechanisms)
    evidence.verify_packet(packet,report,[c['mechanism'] for c in cards])
    tests=plan_tests(cards,plan)
    shape(initial,['priority','probe'])
    choice(initial['priority'],FOCUS)
    options=probes(cards,tests)
    follow=options[choice(initial['probe'],options)]
    checks=[check(report,inputs,s,k) for s,k in zip(tests+[follow['test']],'ABC',strict=True)]
    menu=critic_menu(checks,inputs,packet)
    _audit(critique,menu)
    _closing(final,menu)
    decision=review_decision(cards,checks,initial,critique,final,menu)
    return dict(version=VERSION,report_sha256=report['report_sha256'],inputs_sha256=digest(inputs),
                evidence_sha256=digest(packet),actions=actions,cards=cards,checks=checks,review=decision,
                evaluation=evaluation(cards,checks,inputs,packet,decision),
                verified_finding=ledger_finding(report),retrieval=evidence.summary(packet))


def clients(settings):
    from certalpha.task_llm import client
    options=dict(max_retries=1,timeout_s=120,stream=False,max_tokens=4096,
                 response_format={'type':'json_object'},temperature=.15)
    return (client(settings,'economic_research',**options),
            client(settings,'economic_opposition',**options))


def implementation():
    names=('economic_study','economic_mechanisms','economic_evidence','economic_inputs',
           'economic_audit','attribution_research','replay_capitals')
    return {n:sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest() for n in names}


def _parse(raw):
    if not isinstance(raw,str) or len(raw)>16000:
        raise ValueError('模型未返回规定的研究卡')
    wrapped=re.fullmatch(r'\s*```(?:json)?\s*(.*?)\s*```\s*',raw,re.S)
    def unique(pairs):
        d=dict(pairs)
        if len(pairs)!=len(d):
            raise ValueError('模型重复填写了同一字段')
        return d
    return json.loads(wrapped.group(1) if wrapped else raw,object_pairs_hook=unique)


def run(report,inputs,sources,*,author=None,opponent=None,progress=None,fetch=evidence.collect):
    from certalpha.research_subagents import unpack,observe_stock
    validate_inputs(report,inputs)
    parent=report['report_sha256']
    child,payload=unpack('stock-inquiry',{'parentRef':parent,'task':{'kind':'performance_attribution','report_sha256':parent}})
    observe_stock(child,payload,review=report)
    if (author is None)!=(opponent is None) or (author is not None and author is opponent):
        raise ValueError('提议和反方需要隔离的会话')
    if author is not None and getattr(author,'task',None) and author.task==getattr(opponent,'task',None):
        raise ValueError('反方不能与初判共用任务')
    actions=[]
    records=[]
    def say(text):
        if progress:
            progress(text)
    def step(prompt,payload,default):
        i=len(actions)
        say(f'{i+1} / 5　'+STEPS[i])
        client=opponent if i==3 else author
        if client is None:
            output=default()
        else:
            text=json.dumps(payload,ensure_ascii=False,allow_nan=False)
            raw=client.chat(SYSTEM+prompt,text)
            output=_parse(raw)
            records.append(dict(step=i+1,role='critic' if i==3 else 'author',
                          requested=getattr(client,'model',''),returned=getattr(client,'last_model',''),
                          task=(getattr(client,'task',{}) or {}).get('task_id'),request_sha256=digest(payload)))
        actions.append(output)
        return output
    context=first_task(report,inputs)
    first=step(DESIGN_PROMPT+'在选择任何统计工具前，针对公式给出两条有竞争关系的机制。'
       '只输出 {"hypotheses":[{"mechanism":"候选键","actor":"具体交易参与者，例如哪类投资者","funding":"这类资金从哪里来，写明资金来源","friction":"为什么定价存在偏差",'
       '"transmission":"如何传导到未来相对收益，方向须清楚","invalid_when":"何种市场环境会失效","abandon_if":"什么观察会让你放弃解释"},'
       '{同样字段的另一条机制}]}。mechanism 只填 mechanisms 中两个不同英文键。其他每个字段用八到八十个中文字符，'
       '不写数字、代码、英文、百分号或数学符号。传导写明价格或收益变化方向。须提出可观测反例，不能仅复述跑赢跑输。',context,lambda:local_mechanisms(report))
    cards=mechanism_cards(first)
    codes=[c['mechanism'] for c in cards]
    from economic_audit import inspect_card,FLAGS
    for card in cards:
        say(card['id']+' · '+card['title']+'。'+card['transmission'])
        for flag in inspect_card(card):
            if flag not in ('ownership','unmeasured'):
                say('待核对 · '+FLAGS[flag])
    say('已冻结两种解释。按每个信号日收盘时间分别检索正反线索。')
    packet=fetch(report,sources,codes)
    evidence.verify_packet(packet,report,codes)
    counts=evidence.summary(packet)
    menu=tool_menu(cards)
    selections=[dict(id=c['id'],mechanism=c['mechanism']) for c in cards]
    def default_plan():
        if codes==['pressure','continuation']:
            return {k:dict(tool='rank_spread',days=3) for k in 'AB'}
        return dict(A=dict(tool='joint_drag',days=5),B=dict(tool='entry_price',days=1))
    plan=step('现在为 A 和 B 分别选检验，必须来自各自 tools 的键，days 是各自允许的整数。'
              '优先采用同一指标上的相反预测，方向一致时必须换工具或期限。'
              '只输出 {"A":{"tool":"工具键","days":3},"B":{"tool":"工具键","days":3}}。',
              dict(proposals=selections,tools=menu,retrieval=counts),default_plan)
    tests=plan_tests(cards,plan)
    checks=[check(report,inputs,t,k) for t,k in zip(tests,'AB',strict=True)]
    for c in checks:
        say(f"{c['id']} · {c['label']}，观察 {c['days']} 日，有效 {c['valid']} 批。")
    opts=probes(cards,tests)
    if not opts:
        raise ValueError('找不到只改变一个条件的反例检验')
    def choose_probe():
        key='A_rank_spread_1'
        return dict(priority='undecided',probe=key if key in opts else next(iter(opts)))
    initial=step('阅读首轮结果。优先挑选最有机会推翻原解释的对照，只从 probes 键选择一个，不可更名。'
                 '只输出 {"priority":"A或B或undecided","probe":"完整的候选键"}。',
        dict(proposals=selections,checks=[compress(c) for c in checks],probes={k:v['test'] for k,v in opts.items()}),choose_probe)
    shape(initial,['priority','probe'])
    choice(initial['priority'],FOCUS)
    follow=opts[choice(initial['probe'],opts)]
    say('初判为'+FOCUS[initial['priority']]+'。替换一个条件，核对'+TOOL_NAMES[follow['test']['tool']]+'。')
    checks.append(check(report,inputs,follow['test'],'C'))
    reasons=critic_menu(checks,inputs,packet)
    critic_input=dict(checks=[compress(c) for c in checks],objections=reasons,next_choices=NEXT,retrieval=counts)
    def strongest():
        for issue in ['flip','few','opposite','coverage','mixed','overlap','alternate']:
            if any(r['issue']==issue for r in reasons.values()):
                return next(k for k,v in reasons.items() if v['issue']==issue)
    critique=step('你是单独的反方，未接触研究员的结论。独立检查批次、方向、覆盖与重叠。'
        '从 objections 选出最有力的一个反例键，alternative 从 next_choices 选一个替代验证键。'
        '只输出 {"objection":"键名","alternative":"键名"}。',critic_input,
        lambda:dict(objection=strongest(),alternative='new_batches'))
    _audit(critique,reasons)
    say('反方提出的疑点 · '+reasons[critique['objection']]['text'])
    final=step('在独立反方复核后修订初判。不能把相关性解释为因果。证据不足选 undecided。'
        '只输出 {"priority":"A或B或undecided","evidence":"objections 中一个实际键名","next":"next_choices 中一个键名"}。',
        dict(**critic_input,proposals=selections,provisional=initial,counter=critique),
        lambda:dict(priority='undecided',evidence=critique['objection'],next=critique['alternative']))
    _closing(final,reasons)
    study=reconstruct(report,inputs,packet,actions)
    return dict(study=study,inputs=inputs,packet=packet,report=report,subagent=child,implementation=implementation(),
                engine='model' if author is not None else 'local',calls=records,
                created_at=datetime.now(timezone.utc).isoformat())


def verify(bundle):
    study=bundle['study']
    report=bundle['report']
    if (bundle['engine'] not in ('local','model') or bundle['subagent']['role']!='stock-inquiry'
            or bundle['subagent']['parentRef']!=report['report_sha256'] or not bundle['subagent']['taskId']
            or len(bundle['calls'])!=(5 if bundle['engine']=='model' else 0)):
        raise ValueError('研究角色或请求记录有误')
    if bundle['engine']=='model':
        calls=bundle['calls']
        if ([c['step'] for c in calls]!=[1,2,3,4,5] or
                [c['role'] for c in calls]!=['author','author','author','critic','author']
                or not calls[3]['task'] or not calls[0]['task']
                or len({c['task'] for c in calls if c['role']=='author'})!=1
                or calls[3]['task']==calls[0]['task']):
            raise ValueError('反方复核记录与研究员不独立')
        # Replay the allowlisted inputs with inert clients. A saved receipt cannot
        # silently point to a different set of observations, options or objections.
        class Recorded:
            def __init__(self,request):
                self.task={'task_id':request['task']}
                self.model=request['requested']

            def chat(self,system,user):
                i=len(used)
                call=calls[i]
                if (self.task['task_id']!=call['task'] or self.model!=call['requested'] or
                        digest(json.loads(user))!=call['request_sha256']):
                    raise ValueError('归档请求、统计摘要或独立任务记录错配')
                self.last_model=call['returned']
                used.append(i)
                return json.dumps(study['actions'][i],ensure_ascii=False)
        used=[]
        replay=run(report,bundle['inputs'],{},author=Recorded(calls[0]),opponent=Recorded(calls[3]),
                   fetch=lambda *_:bundle['packet'])
        if replay['calls']!=calls:
            raise ValueError('调用记录未通过回放')
    elif study['actions'][0]!=local_mechanisms(report):
        raise ValueError('本地机制与预设方案不符')
    expected=reconstruct(report,bundle['inputs'],bundle['packet'],study['actions'])
    if digest(study)!=digest(expected):
        raise ValueError('结论、工具结果或反例与原始研究不一致')
    return True
