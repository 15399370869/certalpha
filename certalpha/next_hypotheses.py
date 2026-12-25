"""Next-round designs derived solely from verified development evidence.

Pure projection: no generation requests, threshold editing, portfolio actions,
holdout reads, or mutations of the parent experiment.
"""
from hashlib import sha256
import json
from math import isfinite

VERSION = 'next-hypotheses/1.2'
PENDING = '待补全'
ALPHA = {'conditional', 'prediction', 'weak_signal', 'stability'}


def finite(*xs):
    return all(type(x) in (float, int) and isfinite(x) for x in xs)


def interval(q):
    return (isinstance(q, dict) and finite(q.get('lower'), q.get('mean'), q.get('upper'))
            and q['lower'] <= q['mean'] <= q['upper'])


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def evidence(ref, formula, observation):
    return dict(ref=ref, formula=formula, observation=observation)


def next_round(study):
    """Caller supplies read_study output, never unverified run directories."""
    plan, data, seal = study['plan'], study['data'], study['seal']
    rules = plan.get('increment_rules') or {}
    thresholds = data.get('thresholds') or {}
    source = dict(study=study['id'], result_sha256=seal['results.json'],
                  plan_sha256=seal['plan.json'], roster_sha256=seal['roster.json'],
                  universe=plan.get('universe') or PENDING, data=data.get('source') or PENDING,
                  panel_sha256=data.get('panel_sha256') or PENDING,
                  code_digest=digest(plan['code']) if plan.get('code') else PENDING,
                  screen=plan.get('screen') or PENDING, costs=plan.get('costs') or PENDING,
                  pool=plan.get('pool') or [], horizon=plan.get('horizon'), top_n=plan.get('top_n'),
                  screening=[plan.get(k) or PENDING for k in ('screen_start','screen_end')],
                  evaluation=[plan.get(k) or PENDING for k in ('test_start','end')])
    cards, gaps = {}, {}

    def gap(key, title, action, ev):
        issue = gaps.setdefault(key,dict(reason=key,title=title,action=action,evidence=[]))
        issue['evidence'].append(ev)

    def add(key, title, claim, control, treatment, metric, unit, floor, ev, *, prerequisite=''):
        if not finite(floor) or floor<0:
            gap('missing_floor','验收界限缺失','先核对原登记，禁止用本轮成绩倒推门槛。',ev)
            return
        criterion = f'{floor:g} {unit}'.strip()
        card = cards.setdefault(key,dict(reason=key,title=title,hypothesis=claim,control=control,
            treatment=treatment,metric=metric,unit=unit,minimum=floor,prerequisite=prerequisite,
            support=f'校正区间下界严格高于 {criterion}，且风险约束满足，才支持假设。',
            falsify=f'校正区间上界不高于 {criterion}，推翻本项改善假设。',
            inconclusive='区间跨过门槛、样本不足或前置条件未达到，保留为证据不足。',
            evidence=[]))
        card['evidence'].append(ev)

    # No attribution or comparison is inferred from blocked or incomplete ledgers.
    for candidate,row in zip(plan['candidates'],study['increments'],strict=True):
        if candidate['run'] != row['run']:
            raise ValueError('候选与账本编号不一致')
        def point(text):
            return evidence(row['run'],candidate['expression'],text)
        if row['status']!='computed':
            reason = row.get('reason','')
            if '非整股' in reason:
                gap('settlement','非整股处置待核对','补齐账户获配或可引用的处置规则，再单独复核成交。',point(reason))
            else:
                gap('execution','交易回放受阻','先核对成交数据、股票范围与账本，再评估收益。',point(reason or PENDING))
            continue
        audit = row.get('audit') or {}
        if not audit:
            gap('legacy','历史对照不完整','补齐原始范围、条件预测及校正区间，旧版净收益差仅供核查。',
                point('缺少完整的四组增量检验'))
            continue
        if audit.get('decision')=='review':
            continue
        if audit.get('risk_ok') is False:
            for field,limit,title,change,unit in (
                ('drawdown_change','max_extra_drawdown','回撤','将候选权重减半，剩余权重按原比例放回基准。','回撤幅度'),
                ('turnover_change','max_extra_turnover','换手','保持目标权重，引入训练段冻结的换仓缓冲带。','累计换手倍数')):
                value, cap = audit.get(field),rules.get(limit)
                if finite(value,cap) and value>cap:
                    add(field,title+'超限后能否保留净增量',change+'在满足原风险上限时，日均净收益仍高于原策略。',
                        'A0 原始组合，另保留未调整的 B 用于归因。',change,'调整组合减 A0 的日均净收益','bp/日',
                        rules.get('min_bp'),point(f'{unit}较原组合变化 {value:+.5f}，上限 {cap:g}'),
                        prerequisite='风险指标须回到登记上限以内。若仍超限，直接否决该调整方案。')
            continue
        net,scope,total = (audit.get(k) for k in ('net','scope','total'))
        attr = row.get('attribution') or {}
        if not attr:
            gap('accounting','收益归因缺失','核对两组资金、日期和净值，再区分毛收益和成本贡献。',point('未取得可核对的成本拆分'))
        if (attr.get('basis')=='B−A0' and attr.get('cost_driven') is True
                and finite(attr.get('saved'),attr.get('gross'),attr.get('net'))
                and attr['gross']<=0<attr['net'] and attr['saved']>0
                and abs(attr['net']-attr['gross']-attr['saved'])<1e-9):
            reduced = finite(audit.get('turnover_change')) and audit['turnover_change']<0
            text = (f"B−A0 毛收益 {100*attr['gross']:+.4f}、节省成本 {100*attr['saved']:+.4f}、"
                    f"净收益 {100*attr['net']:+.4f} 个百分点")
            if reduced:
                text += f"，累计换手变化 {audit['turnover_change']:+.3f} 倍"
                add('matched_turnover','换手相近时，新信号还能增加净收益吗？',
                    '相同股票范围、相近换手下，加入候选仍比只平滑原信号带来更高日均净收益。',
                    '将原组合每日分位得分作指数平滑，仅在训练段选择与 B 换手最接近的半衰期，随后冻结。',
                    'B 保留原候选、方向、组合权重和调仓周期。两组使用共同股票范围，另报 A−A0 范围效应。',
                    'B 减平滑基准的配对日均净收益','bp/日',rules.get('min_bp'),point(text),
                    prerequisite='建议事前固定半衰期候选 1、3、5、10 日。评价段两组累计换手相对 B 偏差须在 5% 以内，B 换手须大于零。不得根据评价段重选半衰期。')
            else:
                add('cost_mix','控制交易流动性后，收益优势还在吗？','控制流动性暴露后，候选仍带来净收益改善。',
                    '在训练段按成交额划分五组，原组合按 B 的各组成交预算匹配。','保留 B 及原交易协议。',
                    'B 减匹配基准的日均净收益','bp/日',rules.get('min_bp'),point(text))
        if all(interval(q) for q in (scope,total,net)) and total['mean']>0 and scope['mean']>0>=net['mean']:
            add('selection','将股票范围固定后还有增量吗？','在候选覆盖范围内，信号本身可以改善净收益。',
                'A 仅应用相同可见股票过滤条件，不加入候选。','B 只增加候选得分，另报过滤前的 A0。',
                'B−A 配对日均净收益','bp/日',rules.get('min_bp'),
                point(f"A−A0 {scope['mean']:+.3f}，B−A {net['mean']:+.3f} bp/日"))
        residual = audit.get('residual')
        if interval(residual) and residual['lower']<=0:
            add('conditional','剔除共同暴露后还剩预测信息吗？',
                '在相同反转、规模和行业暴露的股票中，候选未被母因子解释的部分仍能提高预测能力。',
                '共同样本上的原组合，加入同窗简单母因子作为控制。',
                '仅加入候选对母因子、行业、规模、贝塔和原信号做当日截面回归所得的残差排名。',
                '加入残差前后的日均 ΔRankIC','',rules.get('min_rankic'),
                point(f"条件 RankIC {residual['mean']:+.5f}，校正区间 [{residual['lower']:.5f}, {residual['upper']:.5f}]"),
                prerequisite='核对时点暴露与残差方差。控制变量共线或残差退化时不做增量判断。')
        alt = audit.get('substitute')
        if interval(alt) and alt['mean']<=0:
            add('substitute','复杂处理能超过简单母因子吗？',
                '在共同覆盖范围内，复杂公式较简单母因子能提高扣费后的收益。',
                'C 使用登记的同窗简单母因子。','B 仅将母因子替换为候选，锁定持仓数和合成权重。',
                'B−C 配对日均净收益','bp/日',0,
                point(f"B−C {alt['mean']:+.3f} bp/日，校正区间 [{alt['lower']:.3f}, {alt['upper']:.3f}]"))
        pred = audit.get('prediction')
        if interval(pred) and pred.get('decision') in ('未通过','证据不足') and not interval(residual):
            add('prediction','平滑候选能否改善预测增量？','固定交易节奏下，短期平滑候选比原候选更准确地预测收益。',
                '保持原合成信号 B。','仅将候选改成过去 5 日的平均截面分位得分。','平滑后相对 B 的日均 ΔRankIC','',0,
                point(f"原预测增量 {pred['mean']:+.5f}，{pred['decision']}"))
        if not any(card['evidence'][-1]['ref']==row['run'] for card in cards.values()):
            if interval(net) and net.get('decision') in ('未通过','证据不足'):
                add('dilution','降低候选权重能否保留净收益增量？',
                    '减半候选权重能减少信号噪声，并在共同样本上改善净收益。',
                    'A 原因子组合，另报原权重 B。','仅将 B 的候选权重减半，剩余份额归还原组合。',
                    '半权重组合减 A 的日均净收益','bp/日',rules.get('min_bp'),
                    point(f"B−A {net['mean']:+.3f} bp/日，{net['decision']}"))

    seen = set()
    for row in study['attempts']:
        status = row['status']
        ref = row.get('id') or f"{row['route']}/{row['seed']}/{row['ordinal']+1}"
        expr = row.get('expression','')
        if status in ('generation_failed','evaluation_failed'):
            generation = status=='generation_failed'
            gap(status,'提案未生成或不合规' if generation else '公式计算失败',
                '核对请求回执、方向和窗口约束。保留失败预算，不据此判断经济机制。' if generation
                else '修复数据或计算异常后再评估，不把缺失指标记为零。',
                evidence(ref,expr,row.get('error') or row.get('reason') or PENDING))
            continue
        if status!='rejected':
            continue
        key = (row.get('canonical') or expr,row.get('direction'))
        if key in seen:
            continue
        seen.add(key)
        ic,ir = row.get('screen_ic'),row.get('screen_icir')
        required = thresholds.get('min_icir')
        failures = row.get('failures') or []
        if (not key[0] or not finite(ic,ir,required,thresholds.get('min_abs_rankic'))
                or not failures or not all(f.startswith(('ICIR=','|RankIC|=')) for f in failures)):
            gap('screen_data','预筛口径或数据待核对','先核对有效天数、覆盖率、换手和失败原因。不得以缺失值提出收益假设。',
                evidence(ref,expr,'、'.join(failures) or PENDING))
            continue
        ev = evidence(ref,expr,f"预筛 RankIC {ic:+.5f}，ICIR {ir:+.4f}，原要求 {required:g}")
        if abs(ic)>=thresholds['min_abs_rankic'] and ir<required and ic>0:
            add('stability','短期平滑能否提高信号稳定性？',
                '将每日截面分位得分做 5 日等权平滑，可提高同一公式的 ICIR。',
                '原公式，保留原窗口和方向。','只平滑得分，在相同可得股票和日期上与原公式配对。',
                '平滑后 ICIR 减原 ICIR','',0,ev,
                prerequisite=f'按连续交易日成对分块重抽样计算 ICIR 差值区间。新公式仍须独立通过原预筛，包括 ICIR ≥ {required:g}。')
        elif ic<0 or abs(ic)<thresholds['min_abs_rankic']:
            add('weak_signal','行业内排序能否改善弱信号？',
                '控制行业间的水平差异后，原信号在行业内部能更好地区分未来收益。',
                '沿用原方向的全样本分位排名。','用当日可得历史行业分组，在行业内重排原信号再合并。不得翻转方向。',
                '行业内排名减原排名的日均 ΔRankIC','',0,ev,
                prerequisite='提前冻结行业分组、最少组内样本和缺失处理。新公式必须独立达到原预筛要求。')

    for card in cards.values():
        card['id'] = digest([VERSION,source,card])[:16]
        card['track'] = 'Alpha 研究' if card['reason'] in ALPHA else '组合优化研究'
    roots = []
    def measurement(q):
        return {k:q[k] for k in ('lower','mean','upper')} if interval(q) else None

    for candidate,row in zip(plan['candidates'],study['increments'],strict=True):
        audit = row.get('audit') or {}
        attr = row.get('attribution') or {}
        signals = audit or row.get('signals') or {}
        if (not finite(attr.get('net'),attr.get('gross'),attr.get('saved')) or
                abs(attr['net']-attr['gross']-attr['saved'])>=1e-9):
            attr = {}
        dd,turn = audit.get('drawdown_change'),audit.get('turnover_change')
        roots.append(dict(ref=row['run'],formula=candidate['expression'],direction=candidate.get('direction'),
                          status=row.get('reason') or audit.get('decision') or '待补证',
                          residual=measurement(signals.get('residual')),prediction=measurement(signals.get('prediction')),
                          drawdown=dd if finite(dd) else None,turnover=turn if finite(turn) else None,
                          cost=attr or None))
    for row in study['attempts']:
        if row.get('expression') and row['status'] in ('rejected','evaluation_failed'):
            ref = row.get('id') or f"{row['route']}/{row['seed']}/{row['ordinal']+1}"
            roots.append(dict(ref=ref,formula=row['expression'],direction=row.get('direction'),
                              status='、'.join(row.get('failures') or []) or row.get('reason') or '未通过预筛'))
    return dict(version=VERSION,source=source,roots=roots,proposals=list(cards.values()),repairs=list(gaps.values()),
                status='draft_only',protocol=[
                    '仅限本次开发样本的条件观察。每条公式分别配对，不合并为独立发现。',
                    '使用未参与本轮选择的新开发数据。先登记新编号、起止日、样本量、成本、风险限额与停止规则，不使用封存样本调参。',
                    '原口径和原方向保持不变，除指定因素外锁定两组的股票、交易日和执行条件。所有比较与参数计入试验预算。',
                    '建议对配对均值使用覆盖重叠期的 HAC 区间，对比率使用配对分块重抽样。事前固定估计方法与多重比较校正，整体显著性水平建议 5%。',
                    '草案不代表预筛通过、独立确认或入池，不自动调用模型或提交研究。'])
