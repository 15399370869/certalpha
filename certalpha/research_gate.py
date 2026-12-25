"""Pre-spend decisions and formula-level contracts for development campaigns."""
import ast
import json
import re
from datetime import datetime, timezone

from .next_hypotheses import digest

MODES=('guided','blind','replicate')
GOALS={'prediction':'独立预测','portfolio':'组合扣费收益与风险','both':'预测与组合价值分开检验'}
BASE='rank(-(close/delay(close,21)-1))'
EXPR=re.compile(r'(?<![a-z0-9_])([a-z_]+)\((\d+)\)')


def settings(body):
    mode=body.get('research_mode','guided')
    goal=body.get('objective','auto')
    reason=body.get('replication_reason','')
    if mode not in MODES or not isinstance(goal,str) or goal not in (*GOALS,'auto'):
        raise ValueError('研究模式或目标无效')
    if not isinstance(reason,str) or len(reason)>160 or (mode!='replicate' and reason.strip()):
        raise ValueError('请核对复现目的')
    return dict(research_mode=mode,objective=goal,replication_reason=reason.strip())


def goal_for(web,intent):
    goal=web.get('objective','auto')
    alpha=bool(re.search('预测|条件残差|控制|rankic|alpha|独立信息',intent))
    portfolio=bool(re.search('换手|平滑|费用|净收益|扣费|回撤|交易成本|降风险',intent))
    if goal=='auto':
        goal='both' if alpha==portfolio else ('prediction' if alpha else 'portfolio')
    tags=[label for label,pattern in (
        ('普通低波动控制','普通低波动|简单低波动'),('条件残差','条件残差|剔除共同'),
        ('换手匹配','换手匹配|等换手|匹配换手|相近换手|同换手'),
        ('平滑反转','平滑'),('流动性分组','流动性|成交额'),('下行风险','下行|下跌'),
        ('换手','换手'),('成本','成本|扣费|净收益'),('回撤','回撤'),('行业','行业')) if re.search(pattern,intent)]
    return dict(objective=GOALS[goal],topics=tags)


def permission(study):
    """Only projections of verified exploration records can reach the guided arm."""
    from .kb_indexer import feedback_denial
    ctx=study.get('data',{}).get('research_memory')
    plan=study['plan']
    return (isinstance(ctx,dict) and ctx.get('metric_start')==plan['screen_start']
            and ctx.get('metric_end')==plan['end'] and ctx.get('data_end')==plan['end']
            and plan.get('schema')=='development-comparison/v1'
            and not feedback_denial(ctx,as_of=plan['end']))


def declaration(plan):
    # This code path only runs after the runner checked the actual development bounds.
    return dict(phase='exploration',holdout_touched=False,
                feedback_allowed=plan['proposal_review']['budget']['mode']=='guided',
                metric_start=plan['screen_start'],metric_end=plan['end'],data_end=plan['end'],
                exploration_cutoff=plan['end'],label_available=plan['end'])


def categories(row,increment):
    """Closed vocabulary. Never interpolate notes, metrics or error messages."""
    if row['status']=='rejected':
        result=['预筛未通过']
        for label in ('RankIC','ICIR','coverage','turnover'):
            if any(label in str(s).split('=')[0] for s in row.get('failures',[])):
                result.append(label+'未达标')
        return result
    if row['status']=='evaluation_failed':
        return ['计算受阻']
    if not increment:
        return ['未取得增量结论']
    if increment['status']=='blocked':
        return ['交易结算受阻']
    labels=[]
    audit=increment.get('audit') or {}
    if audit.get('risk_ok') is False:
        labels.append('风险约束超限')
    if (audit.get('residual') or {}).get('lower',1)<=0:
        labels.append('独立预测证据不足')
    if (increment.get('attribution') or {}).get('cost_driven'):
        labels.append('净改善来自节省成本')
    return labels


def contract(plan):
    return {k:plan[k] for k in ('data_sha256','universe','screen','costs','protocols',
        'screen_start','screen_end','test_start','end','pool','horizon','top_n','cash_warmup')}


def changes(expr,mode):
    if mode=='replicate':
        return f'复现 {expr} 并核对原反转基准'
    return f'改用 {expr} 与原反转信号比较'


def build(plan,review,records,intent):
    from .mining_proposals import FAMILIES
    web=plan.get('web') or {}
    mode=web.get('research_mode','guided')
    goal=goal_for(web,intent)
    replicate=mode=='replicate'
    reason=web.get('replication_reason','')
    issues=[]
    if review['omitted']:
        issues.append('存在无法核验的归档，请人工复核后重新预览。')
    if replicate and (len(reason)<8 or len(set(reason))<5 or re.fullmatch(r'(?:仅|只)?(?:改|更换|换)?(?:随机)?种子\d*',reason)):
        issues.append('复现需说明核对对象和复现目的，至少 8 字。')
    all_ops={op for _,ops,_ in FAMILIES.values() for op in ops}
    options=[o for group in review['families'].values() for o in group['options']]
    names={o['expression'] for o in options}
    requested=list(dict.fromkeys(m.group() for m in EXPR.finditer(intent) if m[1] in all_ops))
    if (any(x not in names for x in requested) or any(m[1] not in all_ops for m in EXPR.finditer(intent))
            or any(re.search(r'(?<![a-z_])'+op+r'\((?!\d+\))',intent) for op in all_ops)):
        issues.append('指定窗口不在所选方向的菜单中，请调整公式或勾选相应方向。')
    if replicate and not requested:
        issues.append('请写出已有记录的具体公式以核对复现范围。')
    if ('换手匹配' in goal['topics'] or '条件残差' in goal['topics'] or '平滑反转' in goal['topics']):
        issues.append('指定对照需要专用协议，请在验证中心选择对应的后续实验。')
    covered=sum(o['seen'] for o in options)
    n=0
    for family,group in review['families'].items():
        menu=group['options']
        named=[o['expression'] for o in menu if o['expression'] in requested]
        allowed=[]
        local=[]
        feedback=[]
        for o in menu:
            expr=o['expression']
            rows=records.get(expr,[])
            children=[c for r in rows for c in r['children']]
            blocked=any(c.get('outcome')=='blocked' and c['kind']=='matched_turnover' for c in children)
            if expr in named and blocked and ('换手' in goal['topics'] or '平滑反转' in goal['topics']):
                issues.insert(0,f'{expr} 的换手对照仍缺结算凭证，先补证再重新核验。')
            if mode=='guided' and o['seen']:
                local.append(expr)
                labels=list(dict.fromkeys(tag for r in rows for tag in r.get('feedback',[])))
                if labels:
                    feedback.append(dict(expression=expr,diagnoses=labels))
            operator,window=EXPR.fullmatch(expr).groups()
            prior=sorted(x for x in records if x!=expr and x.split('(')[0]==operator)
            kind=('复现' if replicate else '盲对照' if mode=='blind' else
                  '已有同式' if o['seen'] else '窗口敏感性' if prior else '新信号候选')
            o['actual']=dict(expression=expr,operator=operator,window=int(window),baseline=BASE,
                kind=kind,comparators=prior,horizon=plan['horizon'],top_n=plan['top_n'],
                costs=plan['costs'],universe=plan['universe'],protocol_id=digest(contract(plan)))
            if replicate:
                eligible=expr in named and o['seen']
            else:
                eligible=(not requested or expr in named) and (mode=='blind' or not o['seen'])
            if eligible:
                allowed.append(expr)
            o['eligible']=eligible
        if replicate and any(not records.get(x) for x in named):
            issues.append('指定复现公式缺少同口径历史证据。')
        if not replicate and named and all(records.get(x) for x in named):
            issues.append(group['title']+'指定公式已重复，请改动研究设计或登记复现。')
        elif not replicate and not requested and all(o['seen'] for o in menu):
            issues.append(group['title']+'可选公式均已尝试，请改动设计或登记复现。')
        limit=min(plan['budget'],len(allowed))
        n+=bool(limit)
        group['task']=dict(**goal,mode=mode,focus=named,allowed=allowed,limit=limit,
                           prior=local,feedback=feedback)
        if named:
            group['focus']=named
        elif requested:
            group.update(focus=[],history='未点名这个方向。',failure='本轮不使用此方向的结果。',
                         change='本方向不分配模型或对照名额。')
        if replicate:
            group['change']='按原基准和交易协议核对历史结果，复现不计为独立发现。' if named else '未指定复现公式，本方向不分配名额。'
    if not n:
        issues.append('没有可执行的模型名额。')
    for group in review['families'].values():
        group['task']['permitted']=not issues
    review['budget']=dict(mode=mode,goal=goal,decision='blocked' if issues else 'allow',
        reasons=list(dict.fromkeys(issues)),requests=0 if issues else n,
        slots=0 if issues else sum(g['task']['limit'] for g in review['families'].values()),
        covered=covered,total=len(options))
    return review


def require(review):
    if review['budget']['decision']!='allow':
        raise ValueError(' '.join(review['budget']['reasons']))


def recheck(root,plan,*,sample=None):
    from .proposal_review import batch
    frozen=plan['proposal_review']
    require(frozen)
    if 'similarity' in frozen and sample is None:
        from scripts.mining_campaign import development_inputs
        sample=development_inputs(root/plan['inputs'])[:2]
    current=batch(root,dict(plan,created=datetime.now(timezone.utc).isoformat()),sample=sample)
    require(current)
    if digest(frozen)!=digest(current):
        raise ValueError('登记后历史证据发生变化，需重新预览和登记，不发送新请求。')

def prompt(task,options):
    allowed=[dict(expression=o['expression'],history='H'+str(o['index']),
                  failure='F'+str(o['index']),change=changes(o['expression'],task['mode']))
             for o in options if o['expression'] in task['allowed']]
    return json.dumps(dict(研究目标=task['objective'],研究主题=task['topics'],
            指定目标=task['focus'],模式=task['mode'],已试公式=task['prior'],
            允许使用的开发诊断=task['feedback'],名额=task['limit'],选项=allowed),
            ensure_ascii=False,separators=(',',':'))


def check_claim(answer,option,hypothesis):
    if not option['eligible']:
        raise ValueError('outside_budget')
    expr=option['expression']
    if answer['change']!=changes(expr,'replicate' if option['actual']['kind']=='复现' else 'explore'):
        raise ValueError('change_mismatch')
    text=answer['why']+' '+hypothesis
    for match in EXPR.finditer(text.lower().replace(' ','')):
        if match.group()!=expr:
            raise ValueError('change_mismatch')
    actual=option['actual']
    if any(int(w)!=actual['window'] for w in re.findall(
            r'(?:窗口(?:为|设为)?|改到|改为|调到|延长到|缩短到|换成|→|->)\s*(\d+)\s*(?:日|天)',text)):
        raise ValueError('change_mismatch')
    if re.search(r'(?:更改|改变|改为|调整|替换|切换)(?:了)?(?:基准|交易协议|股票池|持有期|调仓|成本)|'
                 r'(?:持有期|调仓周期|股票池|基准|成本)(?:改为|改成|改到|调至|换成)',text):
        raise ValueError('change_mismatch')
    return actual


def attach(row,plan):
    """Keep the study topic separate from the per-attempt hypothesis and role."""
    mode=plan['proposal_review']['budget']['mode']
    role={'llm':{'guided':'主实验','blind':'盲对照','replicate':'复现'}[mode],
          'random_dsl':'随机对照','template':'模板对照'}[row['route']]
    row['role']=role
    if not row.get('expression'):
        return
    expr=row['expression']
    own=row.get('hypothesis','') if row['route']=='llm' else ''
    if row['route']=='llm' and row['proposal_review']['actual']['kind']=='窗口敏感性':
        row['role']='窗口敏感性'
    row['hypothesis_id']=digest([expr,own]) if own else None
    row['experiment_id']=digest([row['role'],expr,contract(plan),row['hypothesis_id'],row['id'],plan['created']])


def single_delta(expression,answer,requested=None,branch=None):
    from .branch_memory import window_argument
    windows=[n.value for call in ast.walk(ast.parse(expression,mode='eval'))
             if (n:=window_argument(call)) is not None]
    change=answer['change']
    targets=[int(n) for n in re.findall(r'(?:改到|变为|改为|调到|延长到|缩短到|换成|→|->)\s*(\d+)\s*(?:日|天)?',change)]
    if requested:
        targets.append(int(requested))
    actual=[branch['to']] if branch else windows
    if any(n not in actual for n in targets):
        raise ValueError('声明窗口与实际执行公式不符')
    if branch:
        origins=re.findall(r'从\s*(\d+)\s*(?:日|天)?',change)
        if any(int(n)!=branch['from'] for n in origins):
            raise ValueError('声称的原窗口与父式不符')
    return dict(expression=expression,windows=windows,edit=branch)


def check_single_budget(review,intent,window,parents):
    from .proposal_review import normalized
    from .branch_memory import window_argument
    if not parents and not window and normalized(intent) in {normalized(e) for e in review['expressions']}:
        raise ValueError('研究意图与已检索公式完全相同，请指定具体改动后再生成。')
    if window and parents:
        edits=[]
        for parent in parents:
            calls=ast.walk(ast.parse(parent['expression'],mode='eval'))
            edits.extend(n.value for c in calls if (n:=window_argument(c)) is not None)
        if edits and all(n==int(window) for n in edits):
            raise ValueError('目标窗口与父式相同，没有可执行的单窗口修改。')
