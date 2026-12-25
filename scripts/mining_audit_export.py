"""Reconcile a sealed study against every journal. Never consumes a trial."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from certalpha.validation_study_metrics import read_study
from certalpha.trade_journal import validate_journal
from certalpha.mining_increment import net_series


def predictive(folder,inputs):
    """Rebuild signal-only statistics even when a portfolio cannot be settled."""
    from certalpha.mining_increment import conditional, bound, arms, InferencePolicy
    from certalpha.mining_signals import Signals
    from scripts.mining_inputs import load, sha
    from scripts import validation_study as v
    s = read_study(folder)
    plan = s['plan']
    v.check_window(plan['warmup'],plan['end'])
    if sha(inputs/'data.json')!=plan['data_sha256'] or plan['end']>=v.DEFAULT_HOLDOUT_START:
        raise ValueError('数据或时点不符合登记要求')
    panel,industry,cap,_ = load(inputs)
    full = Signals(panel,industry)
    test = panel.loc[plan['test_start']:plan['end']]
    idx = test.index
    h = plan['horizon']
    labels = v.labels(test,h)
    base = [v.signal(x['expression'],panel).loc[idx] for x in plan['pool']]
    beta = full.exposures(60,False)[0]
    rules = plan['increment_rules']
    policy = InferencePolicy(horizon=h,lag=rules['lag'],alpha=rules['alpha']/rules['comparisons'])
    rows = []
    for c,item in zip(plan['candidates'],s['increments']):
        expr = c['expression']
        x,alt,controls = full.build(expr)
        covariates = base+[z.loc[idx] for z in [np.log(cap.where(cap>0)),beta,*controls]]
        pair = arms(base,x.loc[idx],alt.loc[idx],test['universe_member'])
        aligned = x.loc[idx].where(pair['baseline'].notna())
        ic,spread,_ = conditional(aligned,covariates,industry.loc[idx],labels)
        difference = v.daily_rank_ic(pair['augmented'],labels)-v.daily_rank_ic(pair['baseline'],labels)
        row = dict(公式=expr,交易审核=item['status'])
        for k,name,series in [('residual','条件RankIC',ic),('double_sort','双排序收益差',spread),
                              ('prediction','预测增量',difference.reindex(idx))]:
            result = bound(np.asarray(series)[:-h],policy)
            if item['status']=='computed':
                np.testing.assert_allclose(result['mean'],item['audit'][k]['mean'],atol=1e-10)
            row.update({name:result['mean'],name+'下界':result['lower'],name+'上界':result['upper'],
                        name+'判断':result['decision']})
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder/'独立信息与预测.csv',encoding='utf-8-sig',index=False)


def reconcile(folder):
    s = read_study(folder)
    start = s['plan']['test_start']
    rows, arms, monthly = [],[],[]
    for c,item in zip(s['plan']['candidates'],s['increments']):
        expr = c['expression']
        r = next(a for a in s['attempts'] if a['id']==c['run'])
        row = dict(公式=expr,编号=c['run'],预筛RankIC=r['screen_ic'],预筛ICIR=r['screen_icir'],
                   复测RankIC=r['validation']['rankic'],复测ICIR=r['validation']['icir'])
        rows.append(row)
        if item['status']!='computed':
            row.update(判定='阻断',原因=item['reason'])
            continue
        audit = item['audit']
        series,stress = {},{}
        for name,label in [('original','A0'),('baseline','A'),('augmented','B'),('substitute','C')]:
            p = json.loads((folder/(c['run']+'-'+name+'.json')).read_bytes())
            j = p['trade_journal']
            validate_journal(j)
            stats = audit['metrics'][name]
            net = net_series(p,start)
            np.testing.assert_allclose(np.prod(1+net/10000)-1,stats['net'],atol=1e-10)
            np.testing.assert_allclose(net,[audit['daily_bp'][day][name] for day in net.index])
            series[label] = net
            summary = p['summary']
            drag = summary['gross_return']-summary['net_return']
            stress[label] = stats['net']-drag
            arms.append(dict(公式=expr,对照=label,毛收益=summary['gross_return'],净收益=stats['net'],夏普=stats['sharpe'],
                             最大回撤幅度=stats['drawdown'],累计换手=stats['turnover'],
                             总成本占初始资金=drag,佣金=summary['commission'],印花税=summary['stamp_tax'],
                             冲击=summary['impact_cost'],滑点=summary['slippage_cost'],
                             价差=summary['spread_cost'],买入受阻次数=summary['blocked_buy_count'],
                             卖出受阻次数=summary['blocked_sell_count'],估算容量=summary['capacity_estimate'],
                             账本指纹=j['sha256']))
        daily = pd.DataFrame(series)
        gap = daily.B-daily.A
        np.testing.assert_allclose(gap.mean(),audit['net']['mean'],atol=1e-10)
        assert audit['prediction']['n']==item['arms']['baseline']['n']
        for month,g in daily.groupby(daily.index.str.slice(0,7)):
            other = gap.drop(g.index)
            monthly.append(dict(公式=expr,月份=month,交易日=len(g),
                          共同范围日均净增量bp=(g.B-g.A).mean(),
                          原始范围日均净增量bp=(g.B-g.A0).mean(),
                          剔除本月其余日均净增量bp=other.mean()))
        for k,title in [('residual','条件RankIC'),('double_sort','双排序收益差'),('prediction','预测增量'),
                        ('net','日均净增量bp'),('scope','范围影响bp'),('total','可实施净增量bp'),('substitute','替代增量bp')]:
            q = audit[k]
            row.update({title:q['mean'],title+'下界':q['lower'],title+'上界':q['upper']})
        row.update(相对原策略累计净收益差=audit['metrics']['augmented']['net']-audit['metrics']['original']['net'],
                   回撤幅度变化=audit['drawdown_change'],换手变化=audit['turnover_change'],
                   固定成交成本翻倍累计收益差=stress['B']-stress['A0'],
                   风险约束=audit['risk_ok'],判定=audit['decision'])
        a,b = arms[-4],arms[-2]
        row['毛收益差'] = b['毛收益']-a['毛收益']
        row['节约成本占初始资金'] = a['总成本占初始资金']-b['总成本占初始资金']
        np.testing.assert_allclose(row['相对原策略累计净收益差'],row['毛收益差']+row['节约成本占初始资金'],atol=1e-10)
    for path,records in [('增量复核',rows),('四组交易对照',arms),('逐月敏感性',monthly)]:
        if records:
            pd.DataFrame(records).to_csv(folder/(path+'.csv'),encoding='utf-8-sig',index=False)
    print('reconciled',len(rows),len(arms),len(monthly))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--inputs',type=Path)
    args = parser.parse_args()
    reconcile(args.folder)
    if args.inputs:
        predictive(args.folder,args.inputs)
