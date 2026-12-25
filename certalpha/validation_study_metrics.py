"""Development-only paired studies. Never open a confirmation or promote a candidate."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .evaluation_protocol import content_hash
from .prescreen import daily_rank_ic
from .route_benchmark_report import ROUTES

ARMS = ('baseline', 'augmented')


def describe(series):
    valid = series.dropna()
    sd = valid.std(ddof=1)
    return dict(n=len(valid), rankic=float(valid.mean()) if len(valid) else None,
                icir=float(valid.mean()/sd) if sd > 1e-12 else None)


def rolling(series, horizon, width=20):
    """Trailing windows on the signal calendar, including unscorable days."""
    if width < 2 or horizon < 1 or len(series) <= horizon:
        return []
    if not series.index.is_monotonic_increasing or series.index.has_duplicates:
        raise ValueError('滚动评价日期乱序或重复')
    rows = []
    for stop in range(width, len(series)-horizon+1):
        start = stop-width
        block = series.iloc[start:stop]
        rows.append(dict(start=str(block.index[0])[:10], end=str(block.index[-1])[:10],
                         available=str(series.index[stop+horizon-1])[:10], **describe(block)))
    return rows


def route_totals(attempts, seeds, budget, allocations=None):
    """Check all ordinals before reporting any comparisons."""
    if (type(budget) is not int or budget < 1 or len(seeds) < 2 or
            any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError('至少两个不同的整数种子，且预算为正整数')
    expected = {(seed, route, i) for seed in seeds for route in ROUTES for i in range(budget)}
    if len(attempts) != len(expected) or {(x['seed'], x['route'], x['ordinal']) for x in attempts} != expected:
        raise ValueError('种子、路线或尝试明细不全，禁止只汇总成功项')
    limits=[budget]*len(seeds) if allocations is None else allocations
    if (len(limits)!=len(seeds) or any(type(n) is not int or not 0<=n<=budget for n in limits)
            or not sum(limits)):
        raise ValueError('登记名额无效')
    out = {}
    for route in ROUTES:
        rows = []
        for seed,limit in zip(seeds,limits):
            batch = [x for x in attempts if x['seed'] == seed and x['route'] == route]
            for x in batch:
                if x['ordinal']>=limit and (x['status']!='unallocated' or x.get('expression')
                                              or x.get('error')!='budget_skipped'):
                    raise ValueError('超出登记名额')
            batch = [x for x in batch if x['ordinal']<limit]
            passed = [x for x in batch if x['status'] == 'screened']
            if any(x['status'] not in ('screened','rejected','generation_failed','evaluation_failed')
                   for x in batch):
                raise ValueError('存在未评价的候选')
            count = len({x['canonical'] for x in passed})
            positive = {x['canonical'] for x in passed if x['validation']['n'] >= 20
                        and x['validation']['rankic'] > 0}
            rows.append(dict(seed=seed, passed=len(passed), unique=count, positive=len(positive),
                             failed=sum(x['status'].endswith('_failed') for x in batch)))
        out[route] = dict(seeds=rows, attempts=sum(limits),
                          **{k: sum(row[k] for row in rows) for k in ('passed','unique','positive','failed')})
    paired = {}
    for route in ('random_dsl','template'):
        delta = [(a['positive']-b['positive'])/limit
                 for a,b,limit in zip(out['llm']['seeds'],out[route]['seeds'],limits) if limit]
        paired[route] = dict(mean=float(np.mean(delta)), wins=sum(x > 0 for x in delta),
                             ties=delta.count(0), losses=sum(x < 0 for x in delta))
    return dict(routes=out, paired=paired)


def paired_scores(base, candidate, membership):
    """Rank on the same observable universe. No target or future liquidity masks."""
    if not base:
        raise ValueError('基准池为空')
    all_scores = [*base, candidate]
    eligible = membership.eq(True).copy()
    for x in all_scores:
        if not x.index.equals(membership.index) or not x.columns.equals(membership.columns):
            raise ValueError('因子证券或日期未对齐')
        eligible &= np.isfinite(x)
    ranks = [x.where(eligible).rank(axis=1, pct=True) for x in all_scores]
    total = sum(ranks[:-1])
    return dict(baseline=total/len(base), augmented=(total+ranks[-1])/len(ranks))


def paired_execution(ports, *, evaluation_start=None):
    from .portfolio_evaluation import performance
    from .trade_journal import validate_journal
    identity = None
    metrics = {}
    for arm in ARMS:
        port = ports[arm]
        j = port['trade_journal']
        if port['status'] != 'COMPUTED' or j['complete'] is not True:
            raise ValueError('配对成交账本不完整')
        validate_journal(j)
        binding = [j['initial_date'], j['initial_cash_cents'], j['dates'],
                   *[j['identity'][k] for k in ('data_hash','universe_hash','cost_hash',
                      'protocol_hash','effective_policy','rebalance_days')]]
        if identity is not None and identity != binding:
            raise ValueError('两组日期、资金、数据、股票池、执行协议或成本不一致')
        identity = binding
        dates = [j['initial_date'], *j['dates']]
        equity = [j['initial_cash_cents'], *[x['equity_cents'] for x in j['daily']]]
        start = dates.index(evaluation_start) if evaluation_start else 0
        if start and (any(v != equity[0] for v in equity[:start+1])
                      or any(t['date'] <= evaluation_start for t in j['trades'])):
            raise ValueError('空仓预热期间出现交易或净值变化')
        groups,_ = performance(equity[start:],dates[start:])
        metrics[arm] = dict(net=groups['returns']['cumulative_return']['value'],
                            sharpe=groups['risk_adjusted']['sharpe']['value'],
                            drawdown=groups['risk']['max_drawdown']['value'],
                            turnover=port['summary']['turnover'], journal=j['sha256'])
    return metrics


def differences(arms):
    a,b = (arms[k] for k in ARMS)
    return {k: b[k]-a[k] if b[k] is not None and a[k] is not None else None
            for k in ('rankic','icir','net','sharpe','drawdown','turnover')}


def paired_prediction(scores, labels, horizon):
    series = {k: daily_rank_ic(scores[k], labels).reindex(labels.index) for k in ARMS}
    paired = pd.DataFrame(series).replace([np.inf,-np.inf],np.nan)
    paired.loc[paired.isna().any(axis=1),:] = np.nan
    paired.iloc[-horizon:,:] = np.nan
    if paired.dropna().shape[0] < 20:
        raise ValueError('共同有效信号日不足 20 天')
    gap = paired.augmented - paired.baseline
    windows = rolling(gap, horizon)
    from .statistical_validation import InferencePolicy, hac_mean
    inference = hac_mean(gap.iloc[:-horizon], direction=1, policy=InferencePolicy(horizon=horizon))
    return {k: describe(paired[k]) for k in ARMS}, windows, inference


def write_once(path, data):
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=1).encode()
    with path.open('xb') as f:
        f.write(raw)
    return sha256(raw).hexdigest()


def read_study(folder):
    """Only accept complete, digest-bound files. No live calls or forward reads."""
    seal = json.loads((folder/'seal.json').read_bytes())
    def read(name):
        raw = (folder/name).read_bytes()
        if sha256(raw).hexdigest() != seal[name]:
            raise ValueError('实验文件指纹不符')
        return json.loads(raw)
    plan = read('plan.json')
    roster = read('roster.json')
    result = read('results.json')
    if 'increment_rules' in plan:
        registered = (folder/'registration.json').read_bytes()
        initial = json.loads(registered)
        screen = (folder/'screen.json').read_bytes()
        if (sha256(registered).hexdigest()!=plan['registration_sha256']
                or any(plan.get(k)!=value for k,value in initial.items())
                or sha256(screen).hexdigest()!=plan['screen_sha256']
                or json.loads(screen)!=[{k:v for k,v in row.items() if k!='validation'}
                                       for row in result['attempts']]):
            raise ValueError('预登记或冻结的预筛记录发生变化')
    if (plan['schema'] != 'development-comparison/v1' or result['plan'] != content_hash(plan)
            or result['roster'] != content_hash(roster)
            or [r['proposal'] for r in result['attempts']] != [content_hash(x) for x in roster]
            or [x['run'] for x in result['increments']] != [c['run'] for c in plan['candidates']]):
        raise ValueError('实验登记与结果不符')
    attempts = [{**a, **b} for a,b in zip(result['attempts'], roster)]
    if plan.get('review_contract')=='v2':
        frozen=plan['proposal_review']
        if (plan['allocations']!=[frozen['families'][k]['task']['limit'] for k in plan['family_order']]
                or sum(plan['allocations'])!=frozen['budget']['slots'] or frozen['budget']['decision']!='allow'):
            raise ValueError('登记名额与预算结论不一致')
    summary = route_totals(attempts, plan['seeds'], plan['budget'],plan.get('allocations'))
    from .mining_review import attribution, guide, supplemental
    supplements = supplemental(folder,plan)
    for row in result['increments']:
        if row['status'] == 'computed':
            if not re.fullmatch(r'[A-Za-z0-9_-]{1,120}',row['run']):
                raise ValueError('候选编号不合法')
            if 'increment_rules' in plan and 'audit' not in row:
                raise ValueError('缺少增量诊断')
            ports = {}
            for arm in (*ARMS, 'original','substitute') if 'audit' in row else ARMS:
                name = f"{row['run']}-{arm}.json"
                file = folder/name
                raw = file.read_bytes()
                if file.is_symlink() or sha256(raw).hexdigest() != row['files'][name]:
                    raise ValueError('配对账本缺失或已被替换')
                if arm in ('original','baseline','augmented'):
                    ports[arm] = json.loads(raw)
            row['attribution'] = attribution(ports)
            row['delta'] = differences(row['arms'])
        elif row['status'] != 'blocked':
            raise ValueError('增量评价未完成')
        elif row['run'] in supplements and not row.get('signals'):
            row['signals'] = supplements[row['run']]
        row['next_step'] = guide(row)
    return dict(id=folder.name, plan=plan, seal=seal, summary=summary,
                increments=result['increments'], data=result['data'], attempts=attempts)


def studies(root):
    directory = Path(root)/'certalpha_runs'/'validation_studies'
    items = []
    for folder in sorted(directory.glob('*'), reverse=True):
        if not folder.is_dir() or folder.is_symlink():
            continue
        try:
            items.append(read_study(folder))
        except (OSError, KeyError, TypeError, AttributeError, ValueError, ArithmeticError, IndexError):
            items.append(dict(id=folder.name, error='试验尚未完成或清单、文件指纹不一致'))
    return items
