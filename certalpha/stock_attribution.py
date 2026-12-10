"""Historical attribution for the accepted replay, in decimal return units."""
from collections import defaultdict
import hashlib
import io
import math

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


def relative(daily, inputs):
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
    results = [('基准累计收益', B), ('组合相对基准的累计超额收益', P-B)]
    def reconcile(label, effects):
        totals = {k: float(link @ v) for k,v in effects.items()}
        gap = P-B-sum(totals.values())
        if abs(gap) > 1e-7:
            raise ValueError(label+'未通过多期对账。')
        results.extend(totals.items())
        results.append((label+'链接对账差额', gap))
    if {'opening_beta','risk_free_return'} & set(base):
        vals = base.reindex(columns=['opening_beta','risk_free_return']).apply(pd.to_numeric).to_numpy()
        if not np.isfinite(vals).all():
            raise ValueError('市场分解需要每日事前贝塔和同期无风险收益。')
        beta, rf = vals.T
        premium = b-rf
        static = (beta[0]-1)*premium
        timing = (beta-beta[0])*premium
        reconcile('市场分解', {'相对基准的初始贝塔敞口贡献':static, '用户贝塔变动的条件估算（期初可得性未核验）':timing,
            '扣除市场暴露后未解释的收益':p-b-static-timing})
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
        effects={'行业配置贡献':series(alloc),'行业内选择贡献':series(sel),'配置与选择交互贡献':series(inter),
                 '组合账本与行业重构收益差额（含费用、期内交易等）':p-series(w*r)}
        reconcile('行业分解',effects)
        sector_values = ((alloc+sel+inter)*f.date.map(dict(zip(calendar,link)))).groupby(f.sector).sum()
        for name in dict.fromkeys([sector_values.idxmax(),sector_values.idxmin()]):
            results.append(('行业总贡献 · '+str(name),sector_values[name]))
    if 'style' in inputs:
        f = read('style',['active_exposure','factor_return'],['date','factor'])
        mat = (f.active_exposure*f.factor_return).groupby([f.date,f.factor]).sum().unstack().loc[calendar]
        if mat.isna().any().any():
            raise ValueError('各日风格因子集合须一致。')
        effects = {'风格贡献 · '+str(k): mat[k].to_numpy() for k in mat}
        effects['扣除所列风格后的未解释收益'] = p-b-mat.sum(axis=1).to_numpy()
        reconcile('风格分解',effects)
    return results


def fingerprint(raw):
    return hashlib.sha256(raw).hexdigest()

def assess_report(report):
    """Describe only verified ledger facts. Distinct attribution views never add together."""
    facts = {f['id']: f for f in report['facts']}
    notes = []
    def note(text, refs):
        notes.append(dict(text=text, fact_ids=refs))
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
        note(text,['gross','cost_drag','portfolio_net','cost_gap'])
    else:
        note('可以核对已记录收益，但当前资料不足以拆分同一区间的费前收益与成本贡献。',['net_return','cost'])
    stock = [k for k in ('gain_1','loss_1','top_weight','stock_gap') if k in facts]
    if stock:
        note('逐股盈亏包含实际买卖和期末持仓。可对照贡献排名与期末最大单股权重，分别核查收益来源和集中风险。',stock)
    rel = [k for k in facts if k.startswith('relative_')]
    if rel:
        excess = next(k for k in rel if '累计超额收益' in facts[k]['label'])
        direction = '跑赢' if facts[excess]['value']>0 else '落后于' if facts[excess]['value']<0 else '持平于'
        text = '按对齐结算日的累计收益，本期组合'+direction+'所选基准。'
        refs = [excess]
        for prefix, label in [('行业总贡献 · ', '按手工输入估算，行业'), ('风格贡献 · ', '按手工输入估算，风格')]:
            group = [k for k in rel if facts[k]['label'].startswith(prefix)]
            if group:
                lead = max(group, key=lambda k: abs(facts[k]['value']))
                refs.append(lead)
                sign = facts[lead]['value']
                text += label+'中绝对贡献最大的项目'+('拉高了' if sign>0 else '拉低了' if sign<0 else '未改变')+'超额收益。'
        timing = next((k for k in rel if '择时贡献' in facts[k]['label']),None)
        if timing:
            refs.append(timing)
            text += '相对初始贝塔，暴露调整的择时贡献'+('为正。' if facts[timing]['value']>0 else '为负。' if facts[timing]['value']<0 else '为零。')
        gap = next((k for k in rel if '组合账本与行业重构' in facts[k]['label'] and abs(facts[k]['value'])>1e-7),None)
        if gap:
            refs.append(gap)
            text += '行业重构与组合账本有差额，应先核查费用、现金和期内交易。'
        text += '各组分解分别解释同一超额收益。'
        note(text,refs)
    else:
        note('尚无同区间基准，无法据此分辨市场贡献和主动超额收益。', ['net_return','valuation_days'])
    return dict(notes=notes, limits=list(report.get('attribution_limits', [])), trade_authority=False)
