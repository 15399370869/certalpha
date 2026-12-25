"""Run from project root. Separate registration, provider access and scoring."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
from uuid import uuid4

import numpy as np
import pandas as pd

from certalpha import mining_proposals as mp, research_gate as gate
from certalpha.mining_signals import Signals
from scripts import validation_study as v
from scripts.mining_inputs import load, sha


HOME = v.RUNS/'mining_campaigns'
SEEDS = [1731,2601,3909,4517]
TEMPLATES = {
    'residual':['specific(60)','market_resid(60)','specific(40)'],
    'downside':['downside(60)','downside(20)','asymmetry(60)'],
    'liquidity':['liquid_lowvol(60)','illiquid_lowvol(60)','liquid_lowvol(20)'],
    'reversal':['highvol_reversal(5)','lowvol_reversal(5)','highvol_reversal(10)']
}


def code():
    files = [Path(__file__), Path(v.__file__), Path(v.study.__file__), Path(__file__).with_name('mining_inputs.py')]
    files += [v.ROOT/'certalpha'/f'{name}.py' for name in (
        'llm_adapter','mining_proposals','proposal_review','research_gate','mining_signals','mining_similarity','factor_diversity','mining_increment','mining_review','statistical_validation',
        'prescreen','orchestrator','portfolio_execution','industry_pit','pit_data','panel_loader')]
    return {p.name:sha(p) for p in files}


def development_inputs(inputs):
    panel,industry,cap,data=load(inputs)
    for frame in (panel,industry,cap):
        if (frame.empty or not frame.index.is_monotonic_increasing or frame.index.has_duplicates
                or str(frame.index[0].date())<data['start'] or str(frame.index[-1].date())>data['end']
                or str(frame.index[-1].date())>=v.DEFAULT_HOLDOUT_START):
            raise ValueError('开发快照实际日期与登记范围不符')
    return panel,industry,cap,data


def register(inputs, *, web=None, preview=False, model=None):
    if web is None:
        from certalpha.mining_workbench import provider
        chosen = provider(model)
        if not chosen:
            raise ValueError("请先配置启用的工作台模型")
    else:
        chosen = dict(name=web['provider'], model=web['model'], fingerprint=web['provider_hash'])
    v.check_window('2021-09-01','2023-07-31')
    panel,industry,_,data = development_inputs(inputs)
    if (data['start']!='2021-09-01' or data['universe']!='hs300'
            or data['end']!='2023-07-31' or data['end']>=v.DEFAULT_HOLDOUT_START
            or data['universe_type']!='point_in_time' or data['industry']['min_groups']<2
            or data['cap_coverage']<.95):
        raise ValueError('缺少历史风险暴露或数据越界')
    raw = (v.RUNS/'d3_real/pool.jsonl').read_bytes()
    pool = []
    for line in raw.splitlines():
        spec = json.loads(json.loads(line)['spec_json'])
        pool.append(dict(id=spec['factor_id'],expression=spec['expression']))
    if len(pool)!=1 or pool[0]['expression']!='rank(-(close/delay(close,21)-1))':
        raise ValueError('基准已变化')
    plan = dict(schema='development-comparison/v1', mode='live', provider=chosen['name'],
        model=chosen['model'],provider_hash=chosen['fingerprint'],
        seeds=SEEDS,budget=3,created=datetime.now(timezone.utc).isoformat(),universe='hs300',
        warmup='2021-09-01',screen_start='2022-01-01',screen_end='2022-12-30',test_start='2023-01-16',
        end='2023-07-31',horizon=5,top_n=30,cash_warmup=True,screen=v.default_protocol_ref('prescreen'),
        costs=v.default_protocol_ref('portfolio'),pool=pool,pool_sha256=mp.digest(raw.decode()),
        templates=TEMPLATES,menu={k:mp.menu(k) for k in mp.FAMILIES},family_order=list(mp.FAMILIES),
        system=mp.SYSTEM,temperature=.3,timeout_s=100,max_tokens=2400,
        code=code(),inputs=str(inputs.relative_to(v.RUNS)),data_sha256=sha(inputs/'data.json'),
        rule='每方向模型选参、随机抽取、固定模板各3，重复计预算。同式只评一次。零通过停止。通过者全部做开发配对。禁止正式终审。',
        protocol='日度收盘信号，次日开盘至第5日收盘。无缺值回退。共同样本截面分位等权，Top30等权，每5日调仓。市场及申万一级同行剔除自身，条件检验控制反转、规模、市场贝塔、行业和母信号。',
        increment_rules=dict(lag=5,alpha=.05,comparisons=36*7,min_rankic=0,min_bp=0,
                             max_extra_drawdown=0,max_extra_turnover=0,
                             scope='探索性零界限，双侧 Bonferroni，至少60日。不可据此申请入池。'))
    if web is not None:
        plan.update(web=web,provider=web['provider'],model=web['model'],family_order=web['families'],
                    seeds=[web['seed']+list(mp.FAMILIES).index(f) for f in web['families']])
        plan['increment_rules'].update(min_bp=web['min_bp'], min_rankic=web['min_rankic'],
                    comparisons=len(web['families'])*9*7,scope='预登记最低增量，双侧 Bonferroni，至少60日，仅用于开发复核')
    plan['protocols'] = {k:v.content_hash(v.get_protocol(plan[k])) for k in ('screen','costs')}
    from certalpha.proposal_review import batch
    plan['review_contract']='v2'
    plan['proposal_review']=batch(v.RUNS,plan,sample=(panel,industry))
    if preview:
        return plan['proposal_review']
    gate.require(plan['proposal_review'])
    plan['allocations']=[plan['proposal_review']['families'][k]['task']['limit'] for k in plan['family_order']]
    folder = HOME/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')+uuid4().hex[:8])
    folder.mkdir(parents=True)
    mp.once(folder/'registration.json',plan)
    print(folder.name,sha(folder/'registration.json'))
    return folder


def config(run):
    if not re.fullmatch('[0-9]{8}T[0-9]{6}Z_[a-f0-9]{8}',run):
        raise ValueError('实验编号错误')
    folder = HOME/run
    plan = json.loads((folder/'registration.json').read_bytes())
    inputs = v.RUNS/plan['inputs']
    if (plan['code']!=code() or plan['data_sha256']!=sha(inputs/'data.json') or
            any(v.content_hash(v.get_protocol(plan[k]))!=s for k,s in plan['protocols'].items())):
        raise ValueError('代码、数据或协议变化，请重新登记')
    v.check_window(plan['warmup'],plan['end'])
    if plan['end']>=v.DEFAULT_HOLDOUT_START:
        raise ValueError('封存期越界')
    return folder,plan,inputs


def propose(folder,plan,notify=None):
    gate.recheck(v.RUNS,plan)
    from scripts import workspace_server as ws
    from certalpha.llm_adapter import OpenAICompatClient
    provider = plan['provider']
    cfg = ws._load_providers()[provider]
    url = ws.normalize_base_url(cfg['base_url'])
    from certalpha.search_evidence_journal import digest
    pinned = plan.get('provider_hash') or (plan.get('web') or {}).get('provider_hash')
    matches = (pinned == digest([provider, plan['model'], cfg['base_url']])
               if pinned else cfg['model'] == plan['model'])
    if not (url.startswith('https://') and cfg.get('active') and matches
            and cfg['credential_storage']==ws.CREDENTIAL_STORAGE):
        raise ValueError('模型配置变化')
    key = ws.load_provider_key(provider,url)
    if not key:
        raise ValueError('未找到所选服务商的凭据')
    client = OpenAICompatClient(api_key=key,base_url=url,max_retries=1,
           **{k:plan[k] for k in ('model','temperature','timeout_s','max_tokens')})
    for family,seed in zip(plan['family_order'],plan['seeds']):
        review=plan['proposal_review']['families'][family]
        if not review['task']['limit']:
            continue
        if notify:
            notify('模型选参 · '+mp.FAMILIES[family][0])
        record = mp.request(folder,family,client,seed,review=review)
        print(family, record.get('error','ok'),record['seconds'],sum('expression' in x for x in mp.parse(family,record,review=review)),flush=True)
        if record.get('status') in (401,403):
            raise ValueError('认证失败，停止请求')


def proposals(folder,plan):
    rows,requests = [],[]
    for family,seed in zip(plan['family_order'],plan['seeds']):
        review=plan['proposal_review']['families'][family]
        skip=review.get('task',{}).get('limit')==0
        receipts = sorted(folder.glob(f'{family}-{seed}-*.response'))
        if skip and receipts:
            raise ValueError('无预算的方向不能包含模型回执')
        if not receipts and not skip:
            raise ValueError('请求未完成')
        record=dict(error='budget_skipped')
        for p in receipts:
            record = json.loads(p.read_bytes())
            if mp.digest(record.get('text',''))!=record['sha256']:
                raise ValueError('响应不一致')
            requests.append(dict(family=mp.FAMILIES[family][0],file=p.name,sha256=sha(p),
                                 **{k:record[k] for k in ('attempt','error','seconds','status') if k in record}))
        groups = dict(llm=mp.parse(family,record,review=review),random_dsl=[dict(expression=x) for x in
                      random.Random(seed).sample(plan['menu'][family],3)],
                      template=[dict(expression=x) for x in plan['templates'][family]])
        for route,items in groups.items():
            for i,item in enumerate(items):
                if i>=review.get('task',{}).get('limit',plan['budget']):
                    item=dict(error='budget_skipped')
                if item.get('expression') and item['expression'] not in plan['menu'][family]:
                    raise ValueError('未注册公式')
                rows.append(dict(item,route=route,seed=seed,ordinal=i,direction=1,
                            family=mp.FAMILIES[family][0],id=f'{route}_{seed}_{i+1}'))
                if plan.get('review_contract')=='v2':
                    gate.attach(rows[-1],plan)
    return rows,requests

def archive(path,obj):
    if not path.exists():
        mp.once(path,obj)
    if json.loads(path.read_bytes())!=obj:
        raise ValueError('已保存记录冲突 '+path.name)
    return sha(path)


def export(folder, rows):
    with (folder/'screen.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('编号 方向 来源 公式 首次出现 结果 RankIC ICIR 覆盖率 日均换手 失败原因 复测RankIC'.split())
        seen = {}
        for r in rows:
            expr = r.get('expression')
            writer.writerow([r['id'],r['family'],r['route'],expr,seen.get(expr),r['status'],
                             r.get('screen_ic'),r.get('screen_icir'),r.get('coverage'),r.get('turnover'),
                             ', '.join(r.get('failures',[])) or r.get('error'),r.get('validation',{}).get('rankic')])
            if expr:
                seen.setdefault(expr,r['id'])


def score(folder,plan,inputs, *, notify=None,checkpoint=None):
    plan = dict(plan)
    roster,requests = proposals(folder,plan)
    if (folder/'seal.json').exists():
        v.study.read_study(folder)
        publish(folder,json.loads((folder/'seal.json').read_bytes()))
        return
    plan['registration_sha256'] = sha(folder/'registration.json')
    seal = {'roster.json':archive(folder/'roster.json',roster)}
    panel,industry,cap,data = development_inputs(inputs)
    if data['end']!=plan['end'] or plan['end']>=v.DEFAULT_HOLDOUT_START:
        raise ValueError('探索数据区间不符')
    data['research_memory']=gate.declaration(plan)
    data['workflow'] = dict(generation=requests,industry=f"申万一级 P0218 · 成分行业缺失 {data['industry']['missing_members']} 个股日 · 总市值覆盖 {data['cap_coverage']:.2%}")
    binding = v.bind_protocol(plan['screen'],universe_id=plan['universe'],universe_type=data['universe_type'],
        data_source='csmar',date_start=plan['screen_start'],date_end=plan['screen_end'],
        code_hash=v.content_hash(plan['code']),data_hash=plan['data_sha256'])
    data.update(binding=binding['binding_hash'],thresholds=binding['protocol']['thresholds'])
    th = v.prescreen_thresholds_from_binding(binding)
    train = panel.loc[:plan['screen_end']]
    h = plan['horizon']
    screen = train.loc[plan['screen_start']:].iloc[:-h]
    forward = v.labels(train,h).loc[screen.index]
    member = screen['universe_member'].eq(True)
    dev = Signals(train,industry.loc[train.index])
    cut = Signals(train.iloc[:-37],industry.loc[train.index[:-37]])
    attempts,cache,passed = [],{},{}
    for r in roster:
        trial = dict(proposal=v.content_hash(r))
        attempts.append(trial)
        if 'error' in r:
            trial.update(status='unallocated' if r['error']=='budget_skipped' else 'generation_failed',error=r['error'])
            continue
        expr = r['expression']
        if expr not in cache:
            if notify:
                notify('预筛 · '+expr)
            x = dev.build(expr)[0]
            pd.testing.assert_frame_equal(x.iloc[:-37],cut.build(expr)[0],check_exact=False,atol=1e-10,rtol=1e-8)
            pre,_ = v.prescreen_with_ic(lambda _:x.loc[screen.index],screen,forward,
                                         thresholds=th,info_metrics=False,universe_mask=member)
            cache[expr] = dict(canonical=expr,screen_ic=pre.mean_rankic,screen_icir=pre.icir,
                      coverage=pre.coverage,turnover=pre.turnover,failures=pre.failures,
                      status='screened' if pre.passed else 'rejected')
            if pre.passed:
                passed[expr] = dict(name=r['family']+' '+expr,run=r['id'],expression=expr,
                                    direction=1,direction_source='original',sha256=trial['proposal'])
            print(expr,pre.mean_rankic,pre.icir,pre.passed,flush=True)
        trial.update(cache[expr])
    plan['candidates'] = list(passed.values())
    plan['screen_sha256'] = archive(folder/'screen.json',attempts)
    seal['plan.json'] = archive(folder/'plan.json',plan)
    increments = []
    if passed:
        full = Signals(panel,industry)
        test = panel.loc[plan['test_start']:plan['end']]
        idx = test.index
        target = v.labels(test,h).iloc[:-h]
        base = [v.signal(x['expression'],panel).loc[idx] for x in plan['pool']]
        beta = full.exposures(60,False)[0]
        execution = panel.copy(deep=False)
        execution.attrs = json.loads((inputs/'attrs.json').read_bytes())
        actions = json.loads((inputs/'events.json').read_bytes())
        for expr,c in passed.items():
            x,alt,controls = full.build(expr)
            pd.testing.assert_frame_equal(x.loc[train.index],dev.build(expr)[0],check_exact=False,atol=1e-10,rtol=1e-8)
            validation = v.study.describe(v.daily_rank_ic(x.loc[target.index],target))
            for a in attempts:
                if a.get('canonical')==expr:
                    a['validation'] = validation
            covariates = base+[z.loc[idx] for z in [np.log(cap.where(cap>0)),beta,*controls]]
            row = dict(run=c['run'])
            signals = {}
            if notify:
                notify('条件检验与组合复测 · '+expr)
            try:
                result = v.increment(plan,execution,actions,base,c,folder,
                    research=(x.loc[idx],alt.loc[idx],covariates,industry.loc[idx]),
                    checkpoint=checkpoint,signal_output=signals)
                row.update(result)
            except (ValueError,ArithmeticError,RuntimeError) as exc:
                row.update(status='blocked',reason=f'{type(exc).__name__}: {str(exc)[:180]}')
                if signals:
                    row['signals'] = signals
            increments.append(row)
            print(row['run'],row['status'],row.get('reason',''),flush=True)
    merged = [{**r,**t} for r,t in zip(roster,attempts)]
    v.study.route_totals(merged,plan['seeds'],plan['budget'],plan.get('allocations'))
    export(folder,merged)
    seal['results.json'] = archive(folder/'results.json',dict(plan=v.content_hash(plan),
             roster=v.content_hash(roster),data=data,attempts=attempts,increments=increments))
    if code()!=plan['code']:
        raise ValueError('评分中代码版本变化')
    archive(folder/'seal.json',seal)
    v.study.read_study(folder)
    print('counts',len(cache),len(passed))
    publish(folder,seal)


def publish(folder,seal):
    target = v.RUNS/'validation_studies'/folder.name
    # Publish only verified non-private evidence. Never serve raw model replies.
    target.mkdir(parents=True,exist_ok=True)
    for name in [*seal, 'registration.json','screen.json','screen.csv',
                 *[p.name for p in folder.glob('*-*.json')], 'seal.json']:
        src,dest = folder/name,target/name
        if not dest.exists():
            tmp = dest.with_suffix('.'+uuid4().hex+'.tmp')
            try:
                tmp.write_bytes(src.read_bytes())
                if os.name=='nt':
                    tmp.rename(dest)
                else:
                    os.link(tmp,dest)
            finally:
                tmp.unlink(missing_ok=True)
        if sha(src)!=sha(dest):
            raise ValueError('发布文件不一致')
    print('verified',v.study.read_study(target)['id'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('operation',choices=['register','propose','score'])
    parser.add_argument('target')
    parser.add_argument('--model', help='新登记使用的模型 ID，留空跟随工作台默认模型')
    args = parser.parse_args()
    if args.operation=='register':
        register(Path(args.target).resolve(), model=args.model)
    else:
        if args.model:
            parser.error('已登记的实验不能切换模型')
        folder,plan,inputs = config(args.target)
        if args.operation=='propose':
            propose(folder,plan)
        else:
            score(folder,plan,inputs)
