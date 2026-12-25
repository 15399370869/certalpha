"""Isolated development replay. Invoke via python -m scripts.validation_study."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
import uuid

import pandas as pd
import numpy as np

from certalpha import validation_study_metrics as study
from certalpha.evaluation_protocol import (bind_protocol, content_hash, default_protocol_ref,
                                           get_protocol, prescreen_thresholds_from_binding)
from certalpha.factor_search.canonicalize import canonicalize
from certalpha.history_forward_validation import check_window, source
from certalpha.holdout import DEFAULT_HOLDOUT_START
from certalpha.lookahead import detect_lookahead
from certalpha.orchestrator import compile_expression
from certalpha.panel_loader import build_fwd_returns
from certalpha.portfolio_execution import run_portfolio_execution
from certalpha.prescreen import daily_rank_ic, prescreen_with_ic
from certalpha.route_benchmark_report import ROUTES, build_summary
from scripts import benchmark_routes as routes
from scripts._ws_run_factor import _real_panel

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/'certalpha_runs'


def proposals(plan, archived, live_factory=None):
    available = list(archived)
    rows = []
    for seed in plan['seeds']:
        agent = live_factory() if live_factory else None
        prior = []
        for route in ROUTES:
            rng = random.Random(f'{seed}:{route}')
            for i in range(plan['budget']):
                row = dict(seed=seed, route=route, ordinal=i, direction=1)
                try:
                    if route == 'llm' and agent is not None:
                        spec = agent.propose([], seq=i+1, prior_candidates=prior, data_source='csmar',
                            query=f'实验编号 {seed}，仅使用 open high low close volume amount，5日收益，高分买入')
                        prior.append(dict(expression=spec.expression, params=spec.params))
                        expr = spec.expression
                        row['direction'] = spec.params['direction']
                    elif route == 'llm':
                        item = available.pop(rng.randrange(len(available)))
                        row['archive_id'] = item['factor_id']
                        expr = item['expression']
                    elif route == 'random_dsl':
                        expr = routes.random_dsl(rng)
                    else:
                        _, tpl = rng.choice(routes.TEMPLATES)
                        expr = tpl.format(w=rng.choice(routes.TEMPLATE_WINDOWS))
                    if not expr or type(row['direction']) is not int or row['direction'] not in (-1,1):
                        raise ValueError('无有效提案')
                    row['expression'] = expr
                except Exception as exc:
                    row['error'] = type(exc).__name__
                rows.append(row)
    return rows


def signal(expression, panel):
    spec = routes.mk('comparison', expression, {}, '固定表达式开发期评价')
    # Pandas propagates a deep copy of every daily audit receipt to every
    # intermediate Series in rolling.corr/SLP. DSL only reads values and
    # universe_member. Keep the unmodified receipts on the execution panel.
    values = panel.copy(deep=False)
    values.attrs = {}
    fn = compile_expression(spec, values)
    x = fn(values)
    if not x.index.equals(panel.index) or not x.columns.equals(panel['close'].columns):
        raise ValueError('因子输出未对齐')
    check = detect_lookahead(fn, values, f_full_precomputed=x)
    if check['lookahead'] or check['checked_points'] < 1:
        raise ValueError('前视检查未通过')
    return x.replace([np.inf,-np.inf],np.nan)


def labels(panel, h):
    return build_fwd_returns(panel['close'], h, open_=panel['open'], timing='next_open')


def compare(plan, roster, panel, binding):
    h = plan['horizon']
    train = panel.loc[:plan['screen_end']]
    test = panel.loc[plan['test_start']:plan['end']]
    screen = train.loc[plan['screen_start']:].iloc[:-h]
    forward = labels(train,h).loc[screen.index]
    thresholds = prescreen_thresholds_from_binding(binding)
    mask = screen['universe_member'].eq(True)
    validation = labels(test,h).iloc[:-h]
    results = []
    for index, item in enumerate(roster):
        if index % plan['budget'] == 0:
            print('screen', item['seed'], item['route'], index, '/', len(roster), flush=True)
        row = dict(proposal=content_hash(item))
        results.append(row)
        if 'error' in item:
            row.update(status='generation_failed', error=item['error'])
            continue
        try:
            expr = item['expression']
            row['canonical'] = canonicalize(expr)
            x = signal(expr, train).loc[screen.index] * item['direction']
            pre, _ = prescreen_with_ic(lambda _: x, screen, forward, thresholds=thresholds,
                                       info_metrics=False, universe_mask=mask)
            row.update(screen_ic=pre.mean_rankic, screen_icir=pre.icir, coverage=pre.coverage,
                       status='rejected', failures=pre.failures)
            if pre.passed:
                score = signal(expr, panel).loc[validation.index] * item['direction']
                score = score.where(test['universe_member'].loc[validation.index].eq(True))
                row.update(status='screened', validation=study.describe(daily_rank_ic(score, validation)))
        except Exception as exc:
            row.update(status='evaluation_failed', error=type(exc).__name__, reason=str(exc)[:180])
    return results


def execution_inputs(panel, test, actions):
    """Only the validation-window membership union can ever open a position.

    Retain every member's entire warmup, including gaps and pre-entry days.
    The per-day masks still decide eligibility, including all removed members.
    """
    member = test['universe_member']
    if member.isna().any().any() or not member.isin([0,1]).all().all():
        raise ValueError('评价期成分归属不明确')
    active = member.eq(1).any(axis=0)
    codes = active.index[active]
    selected = test.loc[:,test.columns.get_level_values(1).isin(codes)]
    if not selected['universe_member'].sum(axis=1).equals(member.sum(axis=1)):
        raise ValueError('评价期每日成分数量变化')
    history = panel.loc[panel.index < test.index[0], selected.columns].tail(20)
    return selected, history, [a for a in actions if a['instrument'] in codes]


def increment(plan, panel, actions, base, candidate, folder, *, research=None,
              checkpoint=None,signal_output=None):
    test = panel.loc[plan['test_start']:plan['end']]
    h = plan['horizon']
    if research is None:
        x = signal(candidate['expression'], panel).loc[test.index] * candidate['direction']
        pair = study.paired_scores(base, x, test['universe_member'])
    else:
        from certalpha.mining_increment import arms as make_arms, audit
        x,alt,controls,industry = research
        pair = make_arms(base,x,alt,test['universe_member'])
        if signal_output is not None:
            from certalpha.mining_increment import signal_stats
            signal_output.update(signal_stats(plan,pair,x,controls,industry,labels(test,h)))
    if (pair['baseline'].count(axis=1) < plan['top_n']).any():
        raise ValueError('信号不足，不能缩小持股数')
    model, windows, inference = study.paired_prediction(pair, labels(test,h), h)
    selected, history, events = execution_inputs(panel,test,actions)
    first = str(test.index[0].date())
    if plan.get('cash_warmup'):
        if len(history)!=20 or len(history)%h:
            raise ValueError('空仓预热须有完整 20 个交易日并与调仓周期对齐')
        valid_pause = history['is_suspended'].eq(True) & history['has_market_row'].eq(False)
        missing = history['close'].isna() | history['amount'].isna() | history['volume'].isna()
        if (missing & ~valid_pause).any().any():
            raise ValueError('预热行情缺失且无明确停牌记录')
        selected = panel.loc[history.index[0]:test.index[-1],selected.columns]
        history = None
    ports = {}
    files = {}
    for arm, scores in pair.items():
        name = candidate['run']+'-'+arm+'.json'
        def execute():
            return run_portfolio_execution(scores.loc[:,selected['close'].columns].reindex(selected.index),
                selected, corporate_actions=events,
                history_panel=history,
                top_n=plan['top_n'], rebalance_days=h, protocol_ref=plan['costs'])
        port = checkpoint(name,execute) if checkpoint else execute()
        ports[arm] = port
        if checkpoint:
            from certalpha.mining_proposals import once
            if not (folder/name).exists():
                once(folder/name,port)
            raw = (folder/name).read_bytes()
            if json.loads(raw)!=port:
                raise OSError('组合回放断点与账本不匹配')
            files[name] = sha256(raw).hexdigest()
        else:
            files[name] = study.write_once(folder/name, port)
    execution = study.paired_execution(ports, evaluation_start=first)
    arms = {k: dict(model[k], **execution[k]) for k in study.ARMS}
    extra = {} if research is None else dict(audit=audit(plan,pair,ports,x,controls,industry,labels(test,h),signals=signal_output))
    return dict(status='computed', arms=arms, windows=windows, inference=inference, files=files, **extra,
                execution_codes=len(selected['close'].columns), min_common=int(pair['baseline'].count(axis=1).min()))


def run(args):
    previous = None
    if args.retry_increments:
        import re
        if args.live or not re.fullmatch(r'[0-9]{8}T[0-9]{6}Z_[a-f0-9]{8}', args.retry_increments):
            raise ValueError('仅能针对已登记的归档实验复核增量')
        parent = RUNS/'validation_studies'/args.retry_increments
        previous = study.read_study(parent)
        if previous['plan']['mode'] != 'archive' or not any(x['status']=='blocked' for x in previous['increments']):
            raise ValueError('没有需要复核的归档增量实验')
    if args.budget < 1 or len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        raise ValueError('至少两个不同种子，每组预算须为正')
    if not args.candidates or len(set(args.candidates)) != len(args.candidates):
        raise ValueError('候选缺失或重复')
    archived, factory = [], None
    if args.live:
        import os
        if not os.environ.get('CERTALPHA_API_KEY'):
            raise ValueError('未配置在线生成凭证，禁止回退到归档模式')
        from certalpha.llm_adapter import HypothesisAgent, OpenAICompatClient
        def factory():
            agent = HypothesisAgent(client=OpenAICompatClient(), notes_dir='')
            agent.cost_assumption_ref = default_protocol_ref('portfolio')
            return agent
    else:
        folder = RUNS/'route_benchmark'
        raw = (folder/'benchmark_details.json').read_bytes()
        meta = json.loads((folder/'benchmark_summary.json').read_bytes())
        if meta['llm_mode'] != 'real_deepseek' or build_summary(raw,meta) != meta:
            raise ValueError('仅允许指纹一致的真实提案归档')
        archived = json.loads(raw)['llm']
        if args.budget*len(args.seeds) > len(archived):
            raise ValueError('归档复测不可重复抽取同一提案，尝试次数超过可用归档')
    pool_raw = (RUNS/'d3_real/pool.jsonl').read_bytes()
    pool = []
    for line in pool_raw.splitlines():
        spec = json.loads(json.loads(line)['spec_json'])
        pool.append(dict(id=spec['factor_id'],expression=spec['expression']))
    if not pool or len({canonicalize(x['expression']) for x in pool}) != len(pool):
        raise ValueError('基准因子池为空或存在重复表达式')
    candidates = []
    for ident in args.candidates:
        snap, digest = source(RUNS/'workspace', ident)
        from certalpha.validation_center import explicit_sign, eligible
        if not eligible(snap) or snap['data']['universe'] != 'hs300':
            raise ValueError('仅接受沪深300预筛候选')
        f = snap['factor']
        direction = explicit_sign(f)
        if canonicalize(f['expression']) in {canonicalize(x['expression']) for x in pool}:
            raise ValueError('候选已在基准池中')
        candidates.append(dict(run=ident, sha256=digest, expression=f['expression'], name=f['name'],
                               direction=direction or 1, direction_source='original' if direction else 'new_scenario'))
    plan = dict(schema='development-comparison/v1', seeds=args.seeds, budget=args.budget,
                created=datetime.now(timezone.utc).isoformat(), mode='live' if args.live else 'archive',
                archive_sha256=None if args.live else sha256(raw).hexdigest(),
                pool=pool, pool_sha256=sha256(pool_raw).hexdigest(), candidates=candidates,
                warmup='2021-09-01', screen_start='2022-01-01', screen_end='2022-12-30',
                test_start='2023-01-16', end='2023-07-31', universe='hs300', horizon=5, top_n=30,
                costs=default_protocol_ref('portfolio'), screen=default_protocol_ref('prescreen'),
                label='open(t+1) to close(t+5)', weighting='equal cross-sectional percentile ranks',
                rule='screen pass and strictly positive subsequent mean signed RankIC over >=20 valid days',
                code={p.name:sha256(p.read_bytes()).hexdigest() for p in
                      [Path(__file__),Path(study.__file__),Path(routes.__file__),
                       *[ROOT/'certalpha'/n for n in ('prescreen.py','portfolio_execution.py','pit_data.py','orchestrator.py')]]})
    check_window(plan['warmup'],plan['end'])
    if plan['end'] >= DEFAULT_HOLDOUT_START:
        raise ValueError('开发期越界')
    plan['protocols'] = {k:content_hash(get_protocol(plan[k])) for k in ('costs','screen')}
    if previous:
        for k in plan.keys()-{'code','created'}:
            if previous['plan'][k] != plan[k]:
                raise ValueError(f'原实验 {k} 已变化，不得复用原始尝试')
        plan['retry_of'] = previous['id']
        plan['parent_seal'] = previous['seal']
    plan['cash_warmup'] = args.cash_warmup
    plan['execution_scope'] = 'Union of PIT members in evaluation sessions; preserve all 20 prior sessions'
    folder = RUNS/'validation_studies'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')+uuid.uuid4().hex[:8])
    folder.mkdir(parents=True)
    print(folder, flush=True)
    (folder/'source').mkdir()
    for p in (Path(__file__), Path(study.__file__), Path(routes.__file__)):
        raw_source = p.read_bytes()
        if sha256(raw_source).hexdigest() != plan['code'][p.name]:
            raise ValueError('执行源码已变化，请重新登记实验')
        with (folder/'source'/p.name).open('xb') as output:
            output.write(raw_source)
    seal = {'plan.json':study.write_once(folder/'plan.json',plan)}
    roster = json.loads((parent/'roster.json').read_bytes()) if previous else proposals(plan, archived, factory)
    seal['roster.json'] = study.write_once(folder/'roster.json',roster)
    bundle,panel,data = _real_panel('csmar',plan['warmup'],plan['end'],plan['universe'],'close+volume')
    actions = bundle.corporate_actions
    if (data['universe_type'] != 'point_in_time' or str(panel.index.max().date()) != plan['end']
            or panel.index.has_duplicates or not panel.index.is_monotonic_increasing):
        raise ValueError('PIT 成分或评价截止日无法核验')
    data['panel_sha256'] = sha256(pd.util.hash_pandas_object(panel,index=True).values.tobytes()
                                  + repr(panel.columns.tolist()).encode()).hexdigest()
    binding = bind_protocol(plan['screen'],universe_id=plan['universe'],universe_type=data['universe_type'],
        data_source='csmar',date_start=plan['screen_start'],date_end=plan['screen_end'],
        code_hash=content_hash(plan['code']),data_hash=data['panel_sha256'])
    data['binding'] = binding['binding_hash']
    data['thresholds'] = binding['protocol']['thresholds']
    print('PIT panel',panel.shape,flush=True)
    if previous:
        if any(data[k] != previous['data'][k] for k in ('panel_sha256','pit_contract_hash',
                'corporate_action_data_anchor','thresholds')) or len(actions) != data['corporate_action_rows']:
            raise ValueError('行情、成分、公司行动或预筛门槛发生变化')
        if previous['data'].get('action_hash', content_hash(actions)) != content_hash(actions):
            raise ValueError('公司行动明细与原始复测不同')
        raw_results = (parent/'results.json').read_bytes()
        if (sha256(raw_results).hexdigest() != previous['seal']['results.json']
                or seal['roster.json'] != previous['seal']['roster.json']):
            raise ValueError('原对照试验已变化')
        attempts = json.loads(raw_results)['attempts']
    else:
        attempts = compare(plan,roster,panel,binding)
    data['action_hash'] = content_hash(actions)
    print(study.route_totals([{**a,**b} for a,b in zip(attempts,roster)],args.seeds,args.budget),flush=True)
    increments = []
    for c in candidates:
        row = dict(run=c['run'])
        try:
            idx = panel.loc[plan['test_start']:plan['end']].index
            base = [signal(x['expression'],panel).loc[idx] for x in pool]
            row.update(increment(plan,panel,actions,base,c,folder))
        except Exception as exc:
            row.update(status='blocked',reason=f'{type(exc).__name__}: {str(exc)[:200]}')
        increments.append(row)
        print(c['run'],row['status'],row.get('reason',''),flush=True)
    result = dict(plan=content_hash(plan),roster=content_hash(roster),data=data,
                  attempts=attempts,increments=increments)
    seal['results.json'] = study.write_once(folder/'results.json',result)
    study.write_once(folder/'seal.json',seal)
    study.read_study(folder)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description='开发期同预算对照与因子池配对增量复测，不访问封存段')
    cli.add_argument('--seeds',type=int,nargs='+',default=[42,137,2026])
    cli.add_argument('--retry-increments',help='复用指定实验的冻结提案与预筛结果，只复核未完成的组合配对')
    cli.add_argument('--cash-warmup', action='store_true',help='单独情景，前 20 个交易日无信号、无仓位，净值指标仅从评价期起算')
    cli.add_argument('--budget',type=int,default=10)
    cli.add_argument('--candidates',nargs='+',default=['ws_20261027_133928_45b5e4','ws_20261027_133929_c6aebf'])
    cli.add_argument('--live',action='store_true',help='显式使用在线模型逐批生成新提案，会产生模型调用费用')
    run(cli.parse_args())
