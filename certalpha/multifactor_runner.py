"""Source-bound development experiments, real execution, and risk monitoring."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import tempfile
import re
import uuid

import numpy as np
import pandas as pd
import scipy

from .backtest_data_guard import BacktestDataGapError, require_complete_backtest_inputs
from .evaluation_protocol import content_hash
from .multifactor_portfolio import (CombinationError, CombinationProtocol, PortfolioConstraints,
                                   combine_walk_forward, optimize_portfolio, require_frame)


class RiskAllocator:
    """Use only risk observations at/before the supplied decision date."""
    def __init__(self, returns, benchmark, industries, styles, constraints, *, lookback=120, min_history=60, alpha_scale=.001, execution_forecasts=None, execution_mode="baseline"):
        self.returns, self.benchmark = returns, benchmark
        self.industries, self.styles, self.constraints = industries, styles, constraints
        self.lookback, self.min_history, self.alpha_scale = lookback, min_history, alpha_scale
        self.execution_forecasts = execution_forecasts or {}
        self.execution_mode = execution_mode
        self.target_history = []
        if execution_mode not in {"baseline", "constraints", "costs"}:
            raise CombinationError("execution_forecast", "unknown execution mode")
        required = set() if execution_mode == "baseline" else {"buy_capacity", "sell_capacity"}
        if execution_mode == "costs":
            required |= {"linear_cost", "quadratic_cost"}
        if not required <= self.execution_forecasts.keys():
            raise CombinationError("execution_forecast", "missing required forecasts", fields=sorted(required))
        for name, frame in self.execution_forecasts.items():
            if name not in {"buy_capacity", "sell_capacity", "linear_cost", "quadratic_cost"}:
                raise CombinationError("execution_forecast", "unknown forecast", field=name)
            require_frame(frame, returns.index, returns.columns, "trade:"+name)
            if (frame < 0).any().any() or (name.endswith("capacity") and (frame > 1).any().any()):
                raise CombinationError("execution_forecast", "invalid forecast values", field=name)
        constraints.validate()
        dates, codes = returns.index, returns.columns
        if not np.isfinite(alpha_scale) or alpha_scale <= 0 or min_history < 3 or lookback < min_history:
            raise CombinationError("risk_model", "invalid risk window/alpha scale")
        require_frame(benchmark, dates, codes, "benchmark")
        if ((benchmark.sum(axis=1)-1).abs() > 1e-8).any() or (benchmark<0).any().any():
            raise CombinationError("risk_model", "benchmark weights invalid")
        if not industries.index.equals(dates) or not industries.columns.equals(codes) or industries.isna().any().any():
            raise BacktestDataGapError("risk_model", "行业分类缺口或轴不一致")
        if not styles:
            raise BacktestDataGapError("risk_model", "至少需要一个有明确单位的风格暴露")
        for name, frame in styles.items():
            require_frame(frame, dates, codes, "style:"+name)
        self.industry_names = sorted(set(industries.to_numpy().flatten()))

    def risk(self, date):
        date = pd.Timestamp(date)
        if date not in self.returns.index:
            raise BacktestDataGapError("risk_model", "缺少决策日期", date=date)
        i = self.returns.index.get_loc(date)
        sample = self.returns.iloc[max(1,i-self.lookback+1):i+1]
        if len(sample)<self.min_history:
            raise CombinationError("risk_model", "insufficient historical returns", date=str(date))
        require_frame(sample, sample.index, sample.columns, "risk_returns")
        cov = sample.cov().to_numpy()*self.constraints.annualization
        s = self.constraints.covariance_shrinkage
        cov = (1-s)*cov+s*np.diag(np.diag(cov))
        industry = self.industries.loc[date]
        ind = np.column_stack([(industry == name).to_numpy(float) for name in self.industry_names])
        styles = np.column_stack([frame.loc[date].to_numpy(float) for frame in self.styles.values()])
        return self.benchmark.loc[date].to_numpy(float), cov, ind, styles

    def __call__(self, *, date, scores, previous, eligible, initial):
        codes = self.returns.columns
        if not scores.index.equals(codes) or set(previous)-set(codes):
            raise CombinationError("optimizer", "holdings/scores outside frozen roster")
        mask = np.array([code in eligible for code in codes])
        if not np.isfinite(scores.to_numpy()[mask]).all():
            raise BacktestDataGapError("optimizer", "可交易证券分数缺失", date=date)
        b,cov,ind,sty = self.risk(date)
        a = np.where(mask, scores.to_numpy(float), 0.)*self.alpha_scale
        old = np.array([previous.get(code,0.) for code in codes])
        forecast = {}
        if self.execution_mode != "baseline":
            names = ["buy_capacity", "sell_capacity"]
            if self.execution_mode == "costs":
                names += ["linear_cost", "quadratic_cost"]
            forecast = {name:self.execution_forecasts[name].loc[date].to_numpy(float) for name in names}
        w, audit = optimize_portfolio(a,b,old,cov,ind,sty,constraints=self.constraints,
                                      initial=initial,eligible=mask,**forecast)
        self.target_history.append((pd.Timestamp(date), w.copy()))
        audit.update(execution_mode=self.execution_mode, forecast_asof=str(pd.Timestamp(date).date()))
        audit.update(risk_asof=str(pd.Timestamp(date).date()), alpha_scale=self.alpha_scale,
                     alpha_units='annualized score proxy; not a calibrated expected-return forecast',
                     risk_history_sessions=min(self.lookback,self.returns.index.get_loc(date)))
        return dict(zip(codes, w.tolist())),audit

    def monitor(self, journal):
        """Actual end-of-day exposures, including partial/blocked fills and cash.

        Alerts remain visible and veto readiness. They do not retroactively
        substitute target holdings for what the execution engine actually filled.
        """
        rows=[]; c=self.constraints
        for day in journal['days']:
            d=day['exec_date']; marks=journal['valuation_prices'][d]
            if journal.get('stale_marks',{}).get(d):
                raise BacktestDataGapError("risk_monitor", "持仓估值使用了过期价格", date=d)
            if journal.get('settlement',{}).get(d,{}).get('receivable_cents',0):
                raise CombinationError("risk_monitor", "noncash settlement exposure unsupported", date=d)
            values={k:q*marks[k] for k,q in day['positions_end'].items()}
            equity=sum(values.values())+day['cash_row']['end_cents']
            w=np.array([values.get(code,0)/equity for code in self.returns.columns])
            b,cov,ind,sty=self.risk(d); delta=w-b
            te=float(np.sqrt(max(0,delta@cov@delta)))
            industry=ind.T@delta; style=sty.T@delta
            breaches=[]
            for name,value,limit in [('max_weight',w.max(),c.max_weight),('max_active_weight',abs(delta).max(),c.max_active_weight),
                                     ('tracking_error',te,c.tracking_error),('industry',abs(industry).max(),c.industry_deviation),
                                     ('style',abs(style).max(),c.style_deviation)]:
                if value>limit+1e-7: breaches.append({'constraint':name,'observed':float(value),'limit':limit})
            prior_targets = [target for date,target in self.target_history if date < pd.Timestamp(d)]
            deviation = float(abs(w-prior_targets[-1]).sum()+abs(1-w.sum())) if prior_targets else None
            rows.append({'target_actual_l1_including_cash':deviation, 'date':d,'cash_weight':float(day['cash_row']['end_cents']/equity),'tracking_error':te,
                         'industry_active':industry.tolist(),'style_active':style.tolist(),'breaches':breaches})
        return {'days':rows,'breach_days':sum(bool(row['breaches']) for row in rows),
                'policy':'actual exposure breaches veto research readiness; no automatic constraint relaxation'}


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def _write(path,payload):
    # Validate and stage the entire document before publishing its final name.
    # A JSON/IO failure must not leave result.json claiming COMPUTED.
    data=json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False).encode('utf8')
    path=Path(path)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+'.',suffix='.tmp',delete=False) as f:
            temporary=Path(f.name); f.write(data);f.flush();os.fsync(f.fileno())
        os.link(temporary,path)  # atomic publication, refuses an existing result
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)


def code_inventory():
    root=Path(__file__).resolve().parent
    files=list(root.rglob('*.py'))+[root.parent/'scripts/run_multifactor_portfolio.py']
    return {str(p.relative_to(root.parent)):file_hash(p) for p in sorted(files)}


def _require_completed_certificate(spec,frozen,registry):
    """An execution entry alone does not prove that confirmation completed."""
    from . import dual_track
    run_id=frozen.get('run_id')
    entry=dual_track.confirmation_entry(run_id,registry_path=registry)
    if entry.get('hyp_id')!=spec.hyp_id or entry.get('contract_sha256')!=spec.contract_sha256:
        raise CombinationError('admission','confirmation entry binding invalid',factor=spec.factor_id)
    published=[e for e in dual_track._load_events(Path(registry))
               if e.get('kind')=='result_published' and e.get('run_id')==run_id]
    if (len(published)!=1 or published[0].get('status') not in {'success','passed'}
            or published[0].get('hyp_id')!=spec.hyp_id
            or published[0].get('contract_sha256')!=spec.contract_sha256
            or not re.fullmatch(r'[0-9a-fA-F]{64}',str(published[0].get('result_sha256','')))):
        raise CombinationError('admission','confirmation has no bound successful published result',factor=spec.factor_id)
    return published[0]['result_sha256']


def run_manifest(manifest_path, output):
    output=Path(output)
    if output.exists():
        raise FileExistsError(f"Experiment directory already exists: {output}")
    output.mkdir(parents=True,exist_ok=False)
    try:
        return _run_manifest(manifest_path,output)
    except Exception as exc:
        # Preflight errors (including missing input files) also leave a reason,
        # without rewriting an older result or reporting partial metrics.
        if not (output/'error.json').exists():
            _write(output/'error.json',{'status':'FAILED','evaluated':False,'metrics':{},
                                      'error_type':type(exc).__name__,'reason':str(exc),'details':getattr(exc,'details',{})})
            (output/'error.log').write_text(str(exc)+'\n',encoding='utf8')
        raise


def _run_manifest(manifest_path, output):
    """One new directory = one registered attempt, including failures.

    Input file digests and all protocol parameters are frozen before opening
    panel values. Existing directories cannot be overwritten. Formal evaluation
    remains under the existing confirmation/access system.
    """
    path=Path(manifest_path).resolve()
    manifest_bytes=path.read_bytes()
    m=json.loads(manifest_bytes)
    manifest_hash=hashlib.sha256(manifest_bytes).hexdigest()
    required={'scope','inputs','factor_ids','directions','start','feature_start','combination','constraints','risk','execution','hyp_id','hyp_registry'}
    if set(m)!=required:
        raise CombinationError('manifest','missing or unknown manifest keys',keys=sorted(set(m)^required))
    required_scope={'universe','data_version','label','costs','research_family_id'}
    if set(m['scope'])!=required_scope or any(not str(v).strip() for v in m['scope'].values()):
        raise CombinationError('scope','complete experiment scope required')
    mandatory={'panel','labels','benchmark','industries','calendar','pool','registry'}
    if not mandatory<=set(m['inputs']) or not any(k.startswith('style:') for k in m['inputs']) or set(m['inputs'])-mandatory-{k for k in m['inputs'] if k.startswith('style:')}-{'actions','trade:buy_capacity','trade:sell_capacity','trade:linear_cost','trade:quadratic_cost'}:
        raise CombinationError('manifest','input roster invalid')
    if 'actions' not in m['inputs']:
        raise CombinationError('manifest','explicit corporate actions file required')
    paths={k:(path.parent/v).resolve() for k,v in m['inputs'].items()}
    inputs={k:file_hash(v) for k,v in paths.items()}
    code=code_inventory()
    contract={'manifest':m,'manifest_sha256':manifest_hash,'inputs_sha256':inputs,'code_sha256':code,
              'runtime':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__},
              'formal_evaluation_authorized':False}
    contract['protocol_hash']=content_hash(contract)
    output=Path(output)
    _write(output/'registration.json',contract)
    started=time.perf_counter()
    try:
        from . import dual_track
        from .trial_ledger import increment
        hyp_registry=str((path.parent/m['hyp_registry']).resolve())
        run_id='multifactor_'+uuid.uuid4().hex
        dual_track.assert_run_entry(run_id,dual_track._now(),track='exploratory',hyp_id=m['hyp_id'],registry_path=hyp_registry)
        receipt=dual_track.consume_exploration_trial(m['hyp_id'],run_id,registry_path=hyp_registry)
        trial=increment(label='multifactor portfolio',event_type='multifactor_portfolio',trial_kind='exploration',
                        family_id=m['scope']['research_family_id'],protocol_hash=contract['protocol_hash'])
        _write(output/'trial.json',{'run_id':run_id,'hyp_id':m['hyp_id'],'trial_id':trial,'receipt':receipt})
        from .pool import FactorPool
        from .spec import FactorSpec
        from .orchestrator import compile_expression
        from .portfolio_execution import run_portfolio_execution
        p=CombinationProtocol(**m['combination']); p.validate()
        c=PortfolioConstraints(**m['constraints']); c.validate()
        pool=FactorPool.from_ledger(str(paths['pool']))
        specs={}
        for e in pool.entries:
            spec=FactorSpec.from_json(e['spec_json'])
            if spec.factor_id in specs: raise CombinationError('admission','duplicate pool id')
            specs[spec.factor_id]=spec
        ids=m['factor_ids']
        admission=[]
        if len(ids)!=len(set(ids)) or set(ids)-set(specs):
            raise CombinationError('admission','unknown or duplicate factor id')
        # Existing pool provenance is retained. A development run cannot promote
        # pool evidence or claim a fresh confirmation under a changed code hash.
        for name in ids:
            s=specs[name]
            if s.validate() or s.verdict!='passed' or not s.hyp_id or not s.contract_sha256:
                raise CombinationError('admission','missing validated pool certificate',factor=name)
            if s.label.horizon != p.horizon:
                raise CombinationError('admission','factor label horizon differs from combination protocol',factor=name)
            frozen=dual_track.frozen_contract(s.hyp_id,s.contract_sha256,registry_path=hyp_registry,strict_run_id=True)
            ok,why=dual_track.promotion_gate(hyp_id=s.hyp_id,contract_sha256=s.contract_sha256,registry_path=hyp_registry)
            if not ok or frozen.get('expression')!=s.expression:
                raise CombinationError('admission','factor certificate binding invalid',factor=name,reason_code=why)
            result_hash=_require_completed_certificate(s,frozen,hyp_registry)
            admission.append({'factor_id':name,'hyp_id':s.hyp_id,'contract_sha256':s.contract_sha256,
                              'source_result_sha256':result_hash,
                              'source_scope':{k:frozen.get(k,'待补全') for k in ('universe','sample_window','data_version','cost_tradability')},
                              'reuse':'historical certificate; combination remains exploratory'})
        if file_hash(path)!=manifest_hash or code_inventory()!=code or {k:file_hash(v) for k,v in paths.items()}!=inputs:
            raise CombinationError('integrity','registered manifest/code/input changed before replay')
        panel=pd.read_parquet(paths['panel']); labels=pd.read_parquet(paths['labels'])
        dates,codes=labels.index,labels.columns
        calendar=pd.DatetimeIndex(json.loads(paths['calendar'].read_text(encoding='utf8')))
        if not calendar.equals(dates) or not panel.index.equals(dates):
            raise BacktestDataGapError('calendar','冻结交易日历、行情和标签不一致；禁止跳过缺失交易日')
        if any(str(code)!=str(code).split('.')[0].zfill(6) for code in codes):
            raise CombinationError('alignment','use normalized six-digit security codes')
        for name in ids:
            require_complete_backtest_inputs(panel,labels,hold=p.horizon,expression=specs[name].expression)
        factors={name:compile_expression(specs[name],panel)(panel) for name in ids}
        feature_start=pd.Timestamp(m['feature_start'])
        if feature_start not in dates or feature_start>=pd.Timestamp(m['start']):
            raise CombinationError('protocol','feature_start must be a session before start')
        scores,research=combine_walk_forward({k:v.loc[feature_start:] for k,v in factors.items()},labels.loc[feature_start:],
                    panel['universe_member'].loc[feature_start:],start=m['start'],protocol=p,directions=m['directions'])
        allocator=RiskAllocator(panel['close'].pct_change(fill_method=None),pd.read_parquet(paths['benchmark']),
                                pd.read_parquet(paths['industries']),{k[6:]:pd.read_parquet(v) for k,v in paths.items() if k.startswith('style:')},c,execution_forecasts={k[6:]:pd.read_parquet(v) for k,v in paths.items() if k.startswith('trade:')},**m['risk'])
        settings=dict(m['execution'])
        allowed={'capital_cny','participation_rate','protocol_ref'}
        if set(settings)-allowed: raise CombinationError('execution','unknown execution setting')
        actions=json.loads(paths['actions'].read_text(encoding='utf8'))
        out=run_portfolio_execution(scores,panel.loc[scores.index],corporate_actions=actions,
                                   history_panel=panel.loc[panel.index<scores.index[0]],
                                   rebalance_days=p.rebalance_days,protocol_registry_path=str(paths['registry']),
                                   target_allocator=allocator,allocation_identity={'protocol_hash':contract['protocol_hash']},**settings)
        monitor=allocator.monitor(out['trade_journal'])
        # Fail if inputs changed during a long-running replay.
        if ({k:file_hash(v) for k,v in paths.items()}!=inputs or code_inventory()!=code or file_hash(path)!=manifest_hash):
            raise CombinationError('integrity','manifest/code/input changed during experiment')
        scope={**m['scope'],'start':str(scores.index[0].date()),'end':str(scores.index[-1].date()),
               'protocol_hash':contract['protocol_hash'],'evidence_ids':list(ids)}
        reasons=['isolated_confirmation_not_run','parameter_neighborhood_not_tested','paired_increment_not_tested']
        if monitor['breach_days']: reasons.append('actual_exposure_breach')
        if out['summary']['net_return'] <= 0: reasons.append('net_return_not_positive')
        result={'status':'COMPUTED','scope':scope,'research':research,'execution':out,'monitor':monitor,
                'admission':admission,
                'trial_id':trial,'run_id':run_id,
                'readiness':{'passed':False,'reasons':reasons},'certified':False,
                'elapsed_seconds':round(time.perf_counter()-started,3)}
        scores.to_parquet(output/'scores.parquet')
        _write(output/'result.json',result)
        return result
    except Exception as exc:
        failure={'status':'FAILED','error_type':type(exc).__name__,'reason':str(exc),
                 'details':getattr(exc,'details',{}),'protocol_hash':contract['protocol_hash'],
                 'evaluated':False,'metrics':{},'elapsed_seconds':round(time.perf_counter()-started,3)}
        _write(output/'error.json',failure)
        (output/'error.log').write_text(str(exc)+'\n',encoding='utf8')
        raise


def run_family(family_path, output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    try:
        family = json.loads(Path(family_path).read_text(encoding='utf8'))
        if family.get('mode') == 'execution_v1':
            from .multifactor_execution_family import run_execution_family
            return run_execution_family(family_path, output)
        return _run_family(family_path,output)
    except Exception as exc:
        _write(output/'error.json',{'status':'FAILED','evaluated':False,'metrics':{},
                                  'error_type':type(exc).__name__,'reason':str(exc),'details':getattr(exc,'details',{})})
        (output/'error.log').write_text(str(exc)+'\n',encoding='utf8')
        raise


def _run_family(family_path, output):
    """Freeze paired baseline/candidate, leave-one-out and parameter neighbors.

    All members must share exact input bytes and execution scope. A neighbor
    changes exactly ONE predeclared parameter. The report never selects a best
    historical configuration or opens an isolated confirmation interval.
    """
    path=Path(family_path).resolve()
    family=json.loads(path.read_text(encoding='utf8'))
    if set(family)!={'cases','max_rank_ic_drop','max_net_return_drop'}:
        raise CombinationError('family','unknown or missing family keys')
    for key in ('max_rank_ic_drop','max_net_return_drop'):
        if not np.isfinite(family[key]) or family[key]<0:
            raise CombinationError('family','invalid flatness threshold')
    cases=family['cases']
    if not isinstance(cases,dict) or not {'baseline','candidate'}<=set(cases) or any(not re.fullmatch(r'[A-Za-z0-9_-]+',k) for k in cases):
        raise CombinationError('family','baseline/candidate and safe case names required')
    manifests={k:(path.parent/v).resolve() for k,v in cases.items()}
    manifest_bytes={k:v.read_bytes() for k,v in manifests.items()}
    configs={k:json.loads(v) for k,v in manifest_bytes.items()}
    digests={k:hashlib.sha256(v).hexdigest() for k,v in manifest_bytes.items()}
    candidate=configs['candidate']; baseline=configs['baseline']
    added=set(candidate['factor_ids'])-set(baseline['factor_ids'])
    if not added or set(baseline['factor_ids'])-set(candidate['factor_ids']):
        raise CombinationError('family','candidate must extend frozen baseline')
    # Compare bytes rather than just the names of stock pools/data versions.
    def inputs(config, source):
        return {k:file_hash(source.parent/v) for k,v in config['inputs'].items()}
    input_hashes={k:inputs(configs[k],manifests[k]) for k in cases}
    neighbors=[]; ablated=set(); neighbor_sides={}
    for name,conf in configs.items():
        if input_hashes[name]!=input_hashes['candidate']:
            raise CombinationError('family','paired input bytes differ',case=name)
        for key in ('scope','start','feature_start','execution','risk','hyp_id','hyp_registry'):
            if conf[key]!=candidate[key]:
                raise CombinationError('family','paired scope/model changed',case=name,field=key)
        if (manifests[name].parent/conf['hyp_registry']).resolve()!=(manifests['candidate'].parent/candidate['hyp_registry']).resolve():
            raise CombinationError('family','paired hypothesis registry resolves to a different file',case=name)
        if any(candidate['directions'].get(k)!=v for k,v in conf['directions'].items()):
            raise CombinationError('family','factor direction changed',case=name)
        if name in ('candidate','baseline') or name.startswith('ablation_'):
            if conf['constraints']!=candidate['constraints'] or conf['combination']!=candidate['combination']:
                raise CombinationError('family','paired model/constraints changed',case=name)
            if name.startswith('ablation_'):
                removed=set(candidate['factor_ids'])-set(conf['factor_ids'])
                if len(removed)!=1 or not removed<=added or set(conf['factor_ids'])-set(candidate['factor_ids']):
                    raise CombinationError('family','ablation must omit exactly one added factor',case=name)
                ablated.update(removed)
        elif name.startswith('neighbor_'):
            if conf['factor_ids']!=candidate['factor_ids'] or conf['directions']!=candidate['directions']:
                raise CombinationError('family','neighbor changed factor roster',case=name)
            changes=[]
            for section in ('combination','constraints'):
                left=asdict(CombinationProtocol(**conf[section])) if section=='combination' else asdict(PortfolioConstraints(**conf[section]))
                right=asdict(CombinationProtocol(**candidate[section])) if section=='combination' else asdict(PortfolioConstraints(**candidate[section]))
                changes += [(section,k) for k in left if left[k]!=right[k]]
            if len(changes)!=1 or changes[0] not in {('constraints','risk_aversion'),('constraints','turnover'),('constraints','industry_deviation'),('constraints','tracking_error'),('combination','max_factor_weight')}:
                raise CombinationError('family','neighbor must change one allowed parameter',case=name)
            neighbors.append(name)
            section,key=changes[0]
            default=CombinationProtocol() if section=='combination' else PortfolioConstraints()
            value=conf[section].get(key,getattr(default,key))
            center=candidate[section].get(key,getattr(default,key))
            neighbor_sides.setdefault(section+'.'+key,set()).add('lower' if value<center else 'upper')
        else:
            raise CombinationError('family','unknown case role',case=name)
        # Fixed priority matters to sequential orthogonalization.
        if [x for x in candidate['factor_ids'] if x in conf['factor_ids']]!=conf['factor_ids']:
            raise CombinationError('family','factor priority changed',case=name)
    output=Path(output)
    code=code_inventory()
    registration={'family':family,'manifests_sha256':digests,'inputs_sha256':input_hashes,
                  'code_sha256':code,
                  'formal_evaluation_authorized':False}
    registration['family_hash']=content_hash(registration)
    _write(output/'family_registration.json',registration)
    results={}; failures={}
    for name,source in manifests.items():
        try:
            if file_hash(source)!=digests[name] or inputs(configs[name],source)!=input_hashes[name] or code_inventory()!=code:
                raise CombinationError('integrity','registered family input changed',case=name)
            results[name]=run_manifest(source,output/name)
            if code_inventory()!=code:
                raise CombinationError('integrity','registered family code changed during replay',case=name)
        except Exception as exc:
            results.pop(name,None)
            failures[name]={'type':type(exc).__name__,'reason':str(exc)}
    def metrics(r):
        return {'rank_ic':r['research']['evaluation']['rank_ic'],
                'net_return':r['execution']['summary']['net_return'],
                'max_drawdown':r['execution']['portfolio']['net']['max_drawdown'],
                'turnover':r['execution']['summary']['turnover'],
                'elapsed_seconds':r['elapsed_seconds']}
    comparisons={}
    if 'candidate' in results:
        cm=metrics(results['candidate'])
        for name,r in results.items():
            if name=='candidate':continue
            rm=metrics(r)
            windows=r['research']['evaluation']['windows']
            cw=results['candidate']['research']['evaluation']['windows']
            if [(w['start'],w['end']) for w in windows]!=[(w['start'],w['end']) for w in cw]:
                failures[name]={'type':'scope','reason':'evaluation windows differ'}
                continue
            comparisons[name]={'candidate_minus_case':{k:cm[k]-rm[k] for k in cm},
                               'window_rank_ic_deltas':[c['rank_ic']-b['rank_ic'] for c,b in zip(cw,windows)]}
    reasons=[]
    if failures:reasons.append('case_failed')
    if not neighbors:reasons.append('parameter_neighbors_missing')
    for parameter,sides in neighbor_sides.items():
        if sides!={'lower','upper'}:reasons.append('parameter_neighbors_one_sided:'+parameter)
    if len(added)>1 and not added<=ablated:reasons.append('leave_one_out_missing')
    for name in neighbors:
        if name in comparisons:
            delta=comparisons[name]['candidate_minus_case']
            if abs(delta['rank_ic'])>family['max_rank_ic_drop'] or abs(delta['net_return'])>family['max_net_return_drop']:
                reasons.append('parameter_cliff:'+name)
    if 'baseline' in comparisons:
        delta=comparisons['baseline']['candidate_minus_case']
        if delta['rank_ic']<=0 or delta['net_return']<=0:reasons.append('no_positive_paired_increment')
        if any(v<=0 for v in comparisons['baseline']['window_rank_ic_deltas']):reasons.append('increment_not_stable_across_windows')
    else:reasons.append('paired_result_missing')
    if any(r['monitor']['breach_days'] for r in results.values()):reasons.append('actual_exposure_breach')
    if any(r['execution']['summary']['net_return']<=0 for r in results.values()):reasons.append('net_return_not_positive')
    report={'status':'FAILED' if failures else 'COMPUTED','family_hash':registration['family_hash'],
            'comparisons':comparisons,'failures':failures,'research_checks_passed':not reasons,
            'veto_reasons':reasons,'certified':False,'isolated_confirmation':'not_run',
            'runtime_note':'wall time includes IO and compilation; not a stable complexity benchmark'}
    _write(output/'family_result.json',report)
    return report
