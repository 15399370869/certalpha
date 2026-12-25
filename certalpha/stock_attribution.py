"""Historical attribution for the accepted replay, in decimal return units."""
from collections import defaultdict
import hashlib
import io
import math
import re

import numpy as np
import pandas as pd


def stock_sources(j):
    """From initial cash to closing equity. Implicit execution costs are in fill prices."""
    last = j['daily'][-1]
    initial = j['initial_cash_cents']
    pnl = defaultdict(int)
    for t in j['trades']:
        pnl[t['instrument']] += (1 if t['side'] == 'SELL' else -1) * t['notional_cents']
        pnl[t['instrument']] -= t['commission_cents'] + t['stamp_tax_cents']
    for a in j['actions']:
        pnl[a['instrument']] += a.get('cash_cents', 0)
    final = [p for p in j['positions'] if p['date'] == last['date']]
    for p in final:
        pnl[p['instrument']] += p['market_value_cents']
    pending = last.get('receivable_cents', 0) + last.get('pending_rights_value_cents', 0)
    gap = last['equity_cents'] - initial - sum(pnl.values()) - pending
    if gap:
        raise ValueError('个股盈亏、应收权益与期末净资产未能对账。')
    return sorted(((code, v/initial) for code, v in pnl.items()), key=lambda x: -x[1]), pending/initial, (
        max((p['market_value_cents'] for p in final), default=0) / last['equity_cents'])


def _slope(p, b):
    return 1/(1+b) if p == b else math.log1p((p-b)/(1+b))/(p-b)


BENCHMARK = 'relative_benchmark'
EXCESS = 'relative_excess'
BETA_CHANGE = 'relative_beta_change_conditional'
SECTOR_RESIDUAL = 'relative_sector_residual'
SECTOR_TOTAL = 'relative_sector_total:'
STYLE_FACTOR = 'relative_style_factor:'

# Calculation and report identity is independent of translated display text.
LEGACY_LABELS = {
    BENCHMARK: '基准累计收益', EXCESS: '组合相对基准的累计超额收益',
    'relative_beta_initial': '相对基准的初始贝塔敞口贡献',
    BETA_CHANGE: '用户贝塔变动的条件估算（期初可得性未核验）',
    'relative_market_residual': '扣除市场暴露后未解释的收益',
    'relative_market_gap': '市场分解链接对账差额',
    'relative_allocation': '行业配置贡献', 'relative_selection': '行业内选择贡献',
    'relative_interaction': '配置与选择交互贡献',
    SECTOR_RESIDUAL: '组合账本与行业重构收益差额（含费用、期内交易等）',
    'relative_sector_gap': '行业分解链接对账差额',
    'relative_style_residual': '扣除所列风格后的未解释收益',
    'relative_style_gap': '风格分解链接对账差额',
}
LEGACY_GROUP_LABELS = {SECTOR_TOTAL: '行业总贡献 · ', STYLE_FACTOR: '风格贡献 · '}

# Preserve labels from positional archives when editing current display wording.
LABELS = LEGACY_LABELS.copy()
GROUP_LABELS = LEGACY_GROUP_LABELS.copy()
LEGACY_IDS = {label: key for key, label in LEGACY_LABELS.items()}


def relative_label(key):
    for prefix, label in GROUP_LABELS.items():
        if key.startswith(prefix):
            return label + key[len(prefix):]
    return LABELS[key]


def relative_key(fact):
    """Only older, positional report IDs require a label lookup."""
    key = fact['id']
    if key.startswith('relative_') and key[len('relative_'):].isdigit():
        label = fact['label']
        for prefix, heading in LEGACY_GROUP_LABELS.items():
            if label.startswith(heading):
                return prefix + label[len(heading):]
        return LEGACY_IDS.get(label, 'legacy:' + label)
    return key


def relative(daily, inputs):
    """Compatibility view for clients displaying (Chinese label, value) pairs."""
    return [(relative_label(k), v) for k, v in relative_metrics(daily, inputs)]


def relative_metrics(daily, inputs):
    """Alternative views of the same arithmetic active return, linked with Carino."""
    calendar = list(daily)
    p = np.array(list(daily.values()), dtype=float)
    def read(role, names, keys):
        table = pd.read_csv(io.BytesIO(inputs[role]), dtype={'date': str}, encoding='utf-8-sig')
        if not set(names + keys) <= set(table) or table[keys].isna().any().any() or table.duplicated(keys).any():
            raise ValueError('列名、日期或分组键无效，请核对模板。')
        if set(table.date) != set(calendar):
            raise ValueError('归因资料须与全部结算日期逐日对应。')
        table[names] = table[names].apply(pd.to_numeric, errors='raise')
        if not np.isfinite(table[names]).all().all():
            raise ValueError('归因输入存在缺失或非有限数值。')
        return table
    base = read('market', ['benchmark_return'], ['date']).set_index('date').loc[calendar]
    b = base.benchmark_return.to_numpy()
    if np.any(p <= -1) or np.any(b <= -1):
        raise ValueError('收益不满足对数链接条件。')
    P, B = np.expm1(np.log1p(p).sum()), np.expm1(np.log1p(b).sum())
    link = np.array([_slope(x,y) for x,y in zip(p,b)])/_slope(P,B)
    results = [(BENCHMARK, B), (EXCESS, P-B)]
    def reconcile(gap_id, effects):
        totals = {k: float(link @ v) for k,v in effects.items()}
        gap = P-B-sum(totals.values())
        if abs(gap) > 1e-7:
            raise ValueError(relative_label(gap_id)+'未通过多期对账。')
        results.extend(totals.items())
        results.append((gap_id, gap))
    if {'opening_beta','risk_free_return'} & set(base):
        vals = base.reindex(columns=['opening_beta','risk_free_return']).apply(pd.to_numeric).to_numpy()
        if not np.isfinite(vals).all():
            raise ValueError('市场分解需要每日事前贝塔和同期无风险收益。')
        beta, rf = vals.T
        premium = b-rf
        static = (beta[0]-1)*premium
        timing = (beta-beta[0])*premium
        reconcile('relative_market_gap', {'relative_beta_initial':static, BETA_CHANGE:timing,
            'relative_market_residual':p-b-static-timing})
    if 'sector' in inputs:
        cols = ['portfolio_weight','benchmark_weight','portfolio_return','benchmark_return']
        f = read('sector', cols, ['date','sector'])
        w,v,r,s = (f[c] for c in cols)
        if (f[cols[:2]] < 0).any().any() or not np.allclose(f.groupby('date')[cols[:2]].sum(),1,rtol=0,atol=1e-8):
            raise ValueError('行业期初权重须覆盖全部资产和现金，分别合计为一。')
        def series(x): return x.groupby(f.date).sum().loc[calendar].to_numpy()
        if not np.allclose(series(v*s), b, atol=1e-8, rtol=0):
            raise ValueError('行业基准收益与所选基准不符。')
        alloc=(w-v)*(s-f.date.map(base.benchmark_return))
        sel=v*(r-s)
        inter=(w-v)*(r-s)
        effects={'relative_allocation':series(alloc),'relative_selection':series(sel),'relative_interaction':series(inter),
                 SECTOR_RESIDUAL:p-series(w*r)}
        reconcile('relative_sector_gap',effects)
        sector_values = ((alloc+sel+inter)*f.date.map(dict(zip(calendar,link)))).groupby(f.sector).sum()
        for name in dict.fromkeys([sector_values.idxmax(),sector_values.idxmin()]):
            results.append((SECTOR_TOTAL+str(name),sector_values[name]))
    if 'style' in inputs:
        f = read('style',['active_exposure','factor_return'],['date','factor'])
        mat = (f.active_exposure*f.factor_return).groupby([f.date,f.factor]).sum().unstack().loc[calendar]
        if mat.isna().any().any():
            raise ValueError('各日风格因子集合须一致。')
        effects = {STYLE_FACTOR+str(k): mat[k].to_numpy() for k in mat}
        effects['relative_style_residual'] = p-b-mat.sum(axis=1).to_numpy()
        reconcile('relative_style_gap',effects)
    return results


def fingerprint(raw):
    return hashlib.sha256(raw).hexdigest()

def economic_mechanism(context):
    expression = (context.get('expression') or '').replace(' ', '')
    if not expression or context.get('direction') != 1:
        return '公式或排序方向尚未核对，无法判定具体选股偏好。'
    if expression in ('($close-$open)/$open', '($close-$open)/($high-$low+1e-12)'):
        return ('高分偏向日内从开盘到收盘走强的股票。若买盘分批进入，强势可能延续。'
                '若临时买盘已在信号日集中释放，追入后反而可能回落。')
    if expression == '($high-$low)/$open':
        return '高分偏向日内振幅大的股票。价格分歧可能带来继续重估，也可能放大短期反转和成交损耗。'
    price = re.fullmatch(r'Ref\(\$(open|high|low|close),(\d+)\)/\$close',expression)
    if price:
        field = dict(open='开盘价',high='最高价',low='最低价',close='收盘价')[price[1]]
        return (f'高分意味着当前收盘价相对 {price[2]} 个交易日前的{field}较低。'
                '若抛压是暂时的，价格可能修复。若基本面持续转弱，低价可能延续。')
    if re.fullmatch(r'Ref\(\$volume,\d+\)/\(\$volume\+1e-12\)',expression):
        return '高分偏向相对过去缩量的股票。卖盘减弱可能带来修复，但买盘不足也可能使价格继续承压。'
    if 'volume' in expression.lower() and 'close' in expression.lower():
        return '公式同时使用价格和成交量，可能反映交易需求变化。需与单独使用价格、成交量的组合对照，才能判断哪一项提供了额外信息。'
    return '公式按得分筛选股票。若优势主要来自所选股票集中在同一行业或市值区间，控制这些差异后，选股收益可能减弱。'


def economic_choices(report):
    """Testable hypotheses only. All realized numbers come from bound facts."""
    context = report['replay_context']
    facts = {f['id']: f['value'] for f in report['facts']}
    intro = '经济假设（待验证） · ' + economic_mechanism(context)
    options = []
    def option(text, refs):
        options.append(dict(text=intro+text, fact_ids=['factor_rule', *refs]))
    if 'signal_horizons' in facts and report['diagnosis']['horizons'][0]['common']:
        option(facts['signal_horizons']+'这项对照包含没有买到的目标。若首日已弱，优先复核选股规则及入场时点，再检验持有期。'
               '该现象能否重现仍需独立样本验证。',['signal_horizons','target_execution'])
    if 'buy_close' in facts:
        option(f"本期{facts['buy_close']}。这只衡量买入后的首日表现，已含成交价中的滑点与冲击，"
               '未扣佣金。可对比同日同行业、相近市值股票从同一时点到收盘的表现，检验选股是否有额外优势。',
               ['buy_close'])
    if context['total_fills']:
        option(f"本期{facts['frictions']}。频繁换仓可能使短暂的价格优势被交易成本抵消。"
               '可固定选股规则，比较延长持有期前后的费前和扣费收益。',['frictions','fill_summary'])
    if 'market_path' in facts:
        option(f"{facts['market_path']}。共同涨跌也可能来自行业或市值偏好。"
               '可按基准涨跌分组，再与行业和市值匹配的组合比较，检查超额是否仍存在。',['market_path',EXCESS])
    if not options:
        option('本期缺少可供验证的成交，不能判断该机制是否成立。',['fill_summary'])
    return options


def assess_report(report):
    """Describe only verified ledger facts. Distinct attribution views never add together."""
    facts = {f['id']: f for f in report['facts']}
    notes = []
    def note(text, refs):
        notes.append(dict(text=text, fact_ids=refs))
    detailed = 'replay_context' in report
    if detailed:
        refs = ['fill_summary']
        text = facts['fill_summary']['value']
        for key, label in [('gain','最大正贡献'),('loss','最大拖累')]:
            if 'trade_'+key in facts:
                refs.extend(['trade_'+key,key+'_1'])
                text += f"{label}来自{facts['trade_'+key]['value']}，对初始资金的贡献为 {facts[key+'_1']['value']:+.2%}。"
        if detailed and 'target_execution' in facts:
            text += facts['target_execution']['value']+facts['event_timing']['value']
            refs.extend(['target_execution','event_timing'])
        note(text,refs)
    if all(k in facts for k in ('gross', 'portfolio_net', 'cost_drag')):
        g, n, c = (facts[k]['value'] for k in ('gross','portfolio_net','cost_drag'))
        if g > 0 and n < 0:
            text = '按同一批实际成交计算，交易成本超过了费前盈利，使本期净收益转为负值。'
        elif g < 0 and c < 0:
            text = '本期在扣费前已经亏损，交易成本进一步拉低净收益。'
        elif c < 0:
            text = '交易成本降低了本期净收益，可结合换手和费用明细核查成本来源。'
        else:
            text = '本期可按相同成交核对费前收益、交易成本与净收益。'
        refs = ['gross','cost_drag','portfolio_net','cost_gap']
        if detailed:
            refs.append('frictions')
            text = (f"费前 {g:+.2%}，成本影响 {c*100:+.2f} 个百分点，扣费后 {n:+.2%}。"
                    +text+facts['frictions']['value']+'。滑点和冲击已计入成交价。')
        note(text,refs)
    else:
        note('可以核对已记录收益，但当前资料不足以拆分同一区间的费前收益与成本贡献。',['net_return','cost'])
    stock = [k for k in ('gain_1','loss_1','top_weight','stock_gap') if k in facts]
    if stock and not detailed:
        note('逐股盈亏包含实际买卖和期末持仓。可对照贡献排名与期末最大单股权重，分别核查收益来源和集中风险。',stock)
    rel = [k for k in facts if k.startswith('relative_')]
    if rel:
        by_metric = {relative_key(facts[k]): k for k in rel}
        excess = by_metric[EXCESS]
        direction = '跑赢' if facts[excess]['value']>0 else '落后于' if facts[excess]['value']<0 else '持平于'
        text = '按对齐结算日的累计收益，本期组合'+direction+'所选基准。'
        refs = [excess]
        if detailed:
            refs.extend(['market_path',BENCHMARK,'net_return','day_pnl'])
            text = (f"{facts['market_path']['value']}。区间账户 {facts['net_return']['value']:+.2%}，"
                    f"基准 {facts[BENCHMARK]['value']:+.2%}，超额 {facts[excess]['value']*100:+.2f} 个百分点。"
                    f"{facts['day_pnl']['value']}。基准用于事后比较，超额仍可能包含风格暴露和偶然波动。")
            if 'index_returns' in facts:
                refs.append('index_returns')
                text += '同期指数涨跌分别为'+facts['index_returns']['value']+'。'
        for prefix, label in [(SECTOR_TOTAL, '按手工输入估算，行业'), (STYLE_FACTOR, '按手工输入估算，风格')]:
            group = [k for metric, k in by_metric.items() if metric.startswith(prefix)]
            if group:
                lead = max(group, key=lambda k: abs(facts[k]['value']))
                refs.append(lead)
                sign = facts[lead]['value']
                text += label+'中绝对贡献最大的项目'+('拉高了' if sign>0 else '拉低了' if sign<0 else '未改变')+'超额收益。'
        if BETA_CHANGE in facts:
            value = facts[BETA_CHANGE]['value']
            refs.append(BETA_CHANGE)
            sign = '正' if value > 0 else '负' if value < 0 else '零'
            text += f'相对初始贝塔，用户贝塔变动的条件估算为{sign}（期初可得性未核验）。'
        gap = by_metric.get(SECTOR_RESIDUAL)
        if gap and abs(facts[gap]['value']) > 1e-7:
            refs.append(gap)
            text += '行业重构与组合账本有差额，应先核查费用、现金和期内交易。'
        if not detailed or len(rel)>2:
            text += '各组分解分别解释同一超额收益。'
        note(text,refs)
    elif detailed:
        note('尚无同区间基准，无法分辨市场贡献和主动超额收益。账户表现最弱的一天，'
             + facts['day_pnl']['value']+'。',['net_return','valuation_days','day_pnl'])
    else:
        note('尚无同区间基准，无法据此分辨市场贡献和主动超额收益。', ['net_return','valuation_days'])
    if detailed:
        if 'ledger_bridge' in facts:
            if 'day_sensitivity' in facts:
                notes[2]['text'] += facts['day_sensitivity']['value']
                notes[2]['fact_ids'].append('day_sensitivity')
            for index,keys in [(1,['ledger_bridge']),(2,['weak_day_style','style_coverage'])]:
                for key in keys:
                    notes[index]['text'] += facts[key]['value']
                    notes[index]['fact_ids'].append(key)
        notes.append(economic_choices(report)[0])
    return dict(notes=notes, limits=list(report.get('attribution_limits', [])), trade_authority=False)
