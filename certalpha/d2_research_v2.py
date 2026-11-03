"""Scoped numerical factor learning, paired contribution and causal allocation.

These are research decisions, never pool certificates or trading permissions.
Factor weights refer to original positive-direction signals; cash is explicit.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from . import d2_factor_learning as base
from .public_factor_catalog import file_sha, json_sha

SCHEMA = 'd2-three-layer-research/v2'
ROOT = Path(__file__).resolve().parents[1]


def code_binding():
    paths=['certalpha/d2_research_v2.py','certalpha/d2_factor_learning.py','scripts/run_d2_research_v2.py']
    return {p:file_sha(ROOT/p) for p in paths}


def validate_protocol(p):
    integer=['initial_train_sessions','rebalance_sessions','lookback','validation_sessions','horizon',
        'min_train_sessions','min_ic_days','min_state_days','min_stocks','shortlist_size','baseline_size',
        'max_candidates','epochs','top_k','bootstrap_draws','max_fits_per_decision',
        'weak_windows_to_suspend','strong_windows_to_restore','cooldown_windows']
    if p.get('schema')!='d2-three-layer-protocol/v2' or any(type(p.get(k)) is not int or p[k]<=0 for k in integer):
        raise ValueError('invalid D2 v2 protocol')
    if type(p.get('embargo')) is not int or p['embargo']<0 or type(p.get('seed')) is not int:
        raise ValueError('invalid maturity/seed')
    if not (p['min_train_sessions']<=p['lookback'] and p['min_ic_days']<=p['validation_sessions']
        and p['baseline_size']>=2 and p['baseline_size']+p['max_candidates']<=p['shortlist_size']):
        raise ValueError('infeasible research windows/pool bounds')
    for k in ('min_coverage','correlation_limit','max_factor_weight','max_factor_change'):
        if not np.isfinite(p[k]) or not 0<p[k]<=1: raise ValueError('invalid '+k)
    if not 0<=p['state_weight']<=1 or not np.isfinite(p['ridge_alpha']) or p['ridge_alpha']<=0:
        raise ValueError('invalid model/state parameter')
    if not np.isfinite(p['cost_bps']) or p['cost_bps']<0: raise ValueError('invalid costs')
    if p['scope']!='EXPLORATORY_DEVELOPMENT' or p['max_development_date']>'2023-08-31':
        raise ValueError('unapproved research scope')


def validate_pack(pack, ids, p):
    validate_protocol(p)
    x,y,e,s=pack['x'],pack['y'],pack['eligible'],pack['states']
    dates=list(pack['dates']); stocks=list(pack['stocks'])
    if x.ndim!=3 or x.shape!=(len(dates),len(stocks),len(ids)) or y.shape!=x.shape[:2]:
        raise ValueError('factor/label axes mismatch')
    if pack['returns'].shape!=y.shape or e.shape!=y.shape or e.dtype!=bool or s.shape!=(len(dates),4):
        raise ValueError('return/eligibility/state axes mismatch')
    if dates!=sorted(set(dates)) or not dates or dates[-1]>p['max_development_date']:
        raise ValueError('invalid or sealed date interval')
    if len(ids)!=len(set(ids)) or len(stocks)!=len(set(stocks)) or len(stocks)<p['min_stocks']:
        raise ValueError('duplicate or insufficient identities')
    # The frozen package has undefined rolling states during initialization.
    # They are not fabricated; only the first 20 sessions may be warm-up.
    if not np.isfinite(s[20:]).all() or np.isinf(s).any() or np.isinf(x).any() or np.isinf(y).any() or np.isinf(pack['returns']).any():
        raise ValueError('nonfinite state or infinite inputs')


def finite(value):
    return float(value) if value is not None and np.isfinite(value) else None


def ci_mean(values,p):
    """Descriptive circular block interval, preserving missing-date positions."""
    a=np.asarray(values,float); count=np.isfinite(a).sum()
    if count<p['min_state_days']: return None
    block=max(5,p['horizon']); rng=np.random.default_rng(p['seed'])
    starts=rng.integers(0,len(a),(p['bootstrap_draws'],int(np.ceil(len(a)/block))))
    ix=((starts[...,None]+np.arange(block))%len(a)).reshape(p['bootstrap_draws'],-1)[:,:len(a)]
    sampled=a[ix]; n=np.isfinite(sampled).sum(axis=1)
    means=np.nansum(sampled,axis=1)/np.maximum(n,1); means=means[n>0]
    return [float(np.quantile(means,.025)),float(np.quantile(means,.975))]


def ic_summary(ic,p):
    a=np.asarray(ic,float); good=a[np.isfinite(a)]; mean=finite(good.mean()) if len(good) else None
    std=float(good.std(ddof=1)) if len(good)>1 else 0.
    windows=[finite(z[np.isfinite(z)].mean()) if np.isfinite(z).any() else None for z in np.array_split(a,3)]
    return dict(rankic=mean,icir=finite(mean/std) if mean is not None and std>1e-10 else None,
        valid_ic_days=int(len(good)),total_days=len(a),rankic_interval=ci_mean(a,p),
        window_rankic=windows,worst_window_rankic=min([v for v in windows if v is not None],default=None),
        positive_window_fraction=float(sum(v is not None and v>0 for v in windows)/3),
        interval_scope='descriptive; selection and multiple comparisons are not independent confirmation')


def diagnostic(scores,y,returns,e,p,exposure=None):
    scores=np.where(e,scores,np.nan)
    ic=base.daily_ic(scores,y,minimum=p['min_stocks'])
    book=base.research_returns(scores,returns,top_k=p['top_k'],cost_bps=p['cost_bps'])
    if exposure is not None:
        exposure=np.asarray(exposure,float)
        if exposure.shape!=(len(scores),) or not np.isfinite(exposure).all() or (exposure<0).any() or (exposure>1+1e-8).any():
            raise ValueError('invalid diagnostic exposure')
        weights=book['weights']*exposure[:,None]; previous=np.zeros(scores.shape[1]); net=[]; turn=[]; gaps=0
        for w,r in zip(weights,returns):
            turnover=float(np.abs(w-previous).sum()); turn.append(turnover)
            if np.any((w>0)&~np.isfinite(r)):
                net.append(np.nan); gaps+=1; previous=w.copy(); continue
            gain=float(np.sum(w*np.nan_to_num(r)))
            net.append(gain-turnover*p['cost_bps']/10000)
            previous=w*(1+np.nan_to_num(r))/(1+gain) if gain>-1 else np.zeros_like(w)
        book=dict(net=np.array(net),turnover=np.array(turn),missing_return_days=gaps)
    metrics=ic_summary(ic,p); net=book['net']; gap=bool(book['missing_return_days'])
    std=float(np.std(net,ddof=1)) if len(net)>1 and not gap else 0
    nav=np.r_[1.,np.cumprod(1+net)] if not gap else None
    metrics.update(diagnostic_net_return=finite(nav[-1]-1) if nav is not None else None,
        diagnostic_net_sharpe=finite(np.mean(net)/std*np.sqrt(252)) if std>1e-10 else None,
        diagnostic_max_drawdown=finite(np.min(nav/np.maximum.accumulate(nav)-1)) if nav is not None else None,
        mean_two_way_turnover=finite(np.mean(book['turnover'])),missing_return_days=book['missing_return_days'],
        return_status='BLOCKED_DATA_GAP' if gap else 'IDEALIZED_RESEARCH_ONLY',tradable_sharpe=None)
    return metrics,ic


def regime(states,threshold):
    return np.asarray([('UP' if row[0]>=0 else 'DOWN')+('_HIGH_VOL' if row[1]>threshold else '_CALM') for row in states])


def lifecycle(previous,summary,p):
    old=previous or dict(status='OBSERVE',weak=0,strong=0,cooldown=0)
    if summary['valid_ic_days']<p['min_ic_days'] or summary['rankic'] is None:
        return {**old,'reason':'INSUFFICIENT_NO_ECONOMIC_UPDATE'}
    weak=old['weak']+1 if summary['rankic']<=0 else 0
    bound=summary['rankic_interval']; supported=bool(bound and bound[0]>0)
    strong=old['strong']+1 if supported else 0
    cooldown=max(0,old['cooldown']-1)
    if old['status']=='SUSPENDED':
        state='RETAIN' if cooldown==0 and strong>=p['strong_windows_to_restore'] else 'SUSPENDED'
    elif weak>=p['weak_windows_to_suspend']:
        state='SUSPENDED'; cooldown=p['cooldown_windows']
    else: state='RETAIN' if supported else 'DOWNWEIGHT' if summary['rankic']<=0 else 'REVIEW'
    return dict(status=state,weak=weak,strong=strong,cooldown=cooldown,
        reason='MATURED_RANKIC_RULE',return_evidence=summary.get('return_status','NOT_EVALUATED'))


@dataclass
class Budget:
    maximum: int
    events: list = field(default_factory=list)
    event_sink: object = None
    def spend(self,kind,features,count=1):
        if sum(e['fits'] for e in self.events)+count>self.maximum: raise ValueError('D2 fit budget exhausted')
        event=dict(kind=kind,features=list(features),fits=count)
        if self.event_sink is not None: self.event_sink(event)
        self.events.append(event)


def ridge_predict(x,y,e,train,valid,columns,p,budget,kind):
    budget.spend(kind,columns)
    a=np.nan_to_num(x[train][:,:,columns],nan=0.)
    b=np.nan_to_num(x[valid][:,:,columns],nan=0.)
    mask=e[train]&np.isfinite(y[train])
    if mask.sum()<max(100,len(columns)*5): raise ValueError('insufficient ridge training rows')
    mean=a[mask].mean(axis=0); scale=np.maximum(a[mask].std(axis=0),.05)
    za=np.clip((a-mean)/scale,-10,10); zb=np.clip((b-mean)/scale,-10,10)
    weight=np.broadcast_to(1/np.maximum(mask.sum(axis=1),1)[:,None],mask.shape)[mask]
    weight/=weight.mean()
    fit=Ridge(alpha=p['ridge_alpha']).fit(za[mask],y[train][mask],sample_weight=weight)
    return np.where(e[valid],fit.predict(zb.reshape(-1,len(columns))).reshape(zb.shape[:2]),np.nan)


def paired(a,b,y,returns,e,p):
    # Both arms must be evaluated on the same rows; no candidate-dependent deletion.
    if not np.array_equal(np.isfinite(a),np.isfinite(b)): raise ValueError('paired coverage mismatch')
    ma,ia=diagnostic(a,y,returns,e,p); mb,ib=diagnostic(b,y,returns,e,p)
    valid=np.isfinite(ia)&np.isfinite(ib); delta=np.where(valid,ib-ia,np.nan)
    ma.update(ic_summary(np.where(valid,ia,np.nan),p)); mb.update(ic_summary(np.where(valid,ib,np.nan),p))
    sm=ic_summary(delta,p)
    def raw_ic(scores):
        return pd.DataFrame(np.where(e,scores,np.nan)).corrwith(pd.DataFrame(y),axis=1).to_numpy()
    da,db=raw_ic(a),raw_ic(b); common=np.isfinite(da)&np.isfinite(db)
    net_keys=('icir','diagnostic_net_return','diagnostic_net_sharpe','diagnostic_max_drawdown','mean_two_way_turnover')
    change={k:finite(mb[k]-ma[k]) if mb[k] is not None and ma[k] is not None else None for k in net_keys}
    supported=(sm['valid_ic_days']>=p['min_ic_days'] and sm['rankic_interval'] is not None
        and sm['rankic_interval'][0]>0 and sm['positive_window_fraction']>=2/3)
    cost_worse=bool(change['diagnostic_net_return'] is not None and change['diagnostic_net_return']<0)
    return dict(baseline=ma,augmented=mb,delta_rankic=sm,delta_ic=finite((db-da)[common].mean()) if common.any() else None,
        delta_metrics=change,status=('PREDICTIVE_ONLY_COST_DETERIORATION' if cost_worse else 'PREDICTIVE_INCREMENT_SUPPORTED') if supported else 'NOT_ESTABLISHED',
        return_comparable=ma['return_status']!='BLOCKED_DATA_GAP' and mb['return_status']!='BLOCKED_DATA_GAP')


def daily_correlation(a,b,e):
    av=pd.DataFrame(np.where(e,a,np.nan)); bv=pd.DataFrame(np.where(e,b,np.nan))
    values=av.rank(axis=1).corrwith(bv.rank(axis=1),axis=1).abs()
    return finite(values.mean())


def bounded_weights(desired,previous,p):
    desired=np.asarray(desired,float); previous=np.asarray(previous,float)
    if not np.isfinite(desired).all() or not np.isfinite(previous).all() or (previous<0).any() or previous.sum()>1+1e-8:
        raise ValueError('invalid allocation input')
    cap=p['max_factor_weight']; step=p['max_factor_change']
    if (previous>cap+1e-8).any(): raise ValueError('previous allocation violates cap')
    if desired.sum()>0: desired=desired/desired.sum()
    lo=np.maximum(0,previous-step); hi=np.minimum(cap,previous+step)
    fit=minimize(lambda w:float(np.sum((w-desired)**2)),previous,method='SLSQP',
        bounds=list(zip(lo,hi)),constraints=[dict(type='ineq',fun=lambda w:1-w.sum())],
        options=dict(ftol=1e-12,maxiter=500))
    w=fit.x
    if not fit.success or not np.isfinite(w).all() or w.sum()>1+1e-7 or np.any(w<lo-1e-7) or np.any(w>hi+1e-7):
        raise ValueError('infeasible factor allocation: '+fit.message)
    w[np.abs(w)<1e-10]=0
    return w


def snapshot(pack,ids,p,day,previous=None,event_sink=None):
    """Decision at day t. Neither selection nor weights may see labels at/after stop."""
    stop=day-p['horizon']-p['embargo']; vs=stop-p['validation_sessions']
    fit_stop=vs-p['horizon']-p['embargo']; fit_start=max(0,fit_stop-p['lookback'])
    if fit_stop-fit_start<p['min_train_sessions']: raise ValueError('insufficient matured training history')
    x=pack['x']; y=pack['y']; e=pack['eligible']; returns=pack['returns']; states=pack['states']
    train=slice(fit_start,fit_stop); valid=slice(vs,stop); recent=slice(max(0,stop-p['lookback']),stop)
    dates=pack['dates']; budget=Budget(p['max_fits_per_decision'],event_sink=event_sink); previous=previous or {}
    prev_states=previous.get('factor_states',{}); prev_weights=previous.get('weights',{})
    calibration=states[train][np.isfinite(states[train]).all(axis=1)]
    if len(calibration)<p['min_state_days'] or not np.isfinite(states[recent]).all() or not np.isfinite(states[day]).all():
        raise ValueError('insufficient or missing state observations')
    threshold=float(np.quantile(calibration[:,1],.75)); current=str(regime(states[day:day+1],threshold)[0])
    historical_regime=regime(states[recent],threshold)
    rows=[]; screen=[]; selected_state={}
    for j,name in enumerate(ids):
        train_ic=base.daily_ic(np.where(e[train],x[train,:,j],np.nan),y[train],minimum=p['min_stocks'])
        training=ic_summary(train_ic,p)
        metric,ic=diagnostic(x[recent,:,j],y[recent],returns[recent],e[recent],p)
        coverage=float(np.isfinite(x[recent,:,j][e[recent]]).mean()) if e[recent].any() else 0.
        train_coverage=float(np.isfinite(x[train,:,j][e[train]]).mean()) if e[train].any() else 0.
        by_state={k:ic_summary(np.where(historical_regime==k,ic,np.nan),p) for k in sorted(set(historical_regime))}
        life=lifecycle(prev_states.get(name),metric,p); selected_state[name]=life
        conditional=by_state.get(current)
        score=max(0,metric['icir'] if metric['icir'] is not None else metric['rankic'] or 0)
        state_used=bool(conditional and conditional['valid_ic_days']>=p['min_state_days'] and conditional['icir'] is not None)
        if state_used: score=(1-p['state_weight'])*score+p['state_weight']*max(0,conditional['icir'])
        if life['status']=='SUSPENDED' or coverage<p['min_coverage']: score=0.
        rows.append(dict(factor_id=name,direction=1,metrics=metric,coverage=coverage,lifecycle=life,
            state_metrics=by_state,state_evidence_used=state_used,allocation_score=float(score)))
        if train_coverage>=p['min_coverage'] and training['valid_ic_days']>=p['min_ic_days'] and (training['rankic'] or 0)>0:
            screen.append((j,training['icir'] or 0))
    screen=sorted(screen,key=lambda z:(-z[1],ids[z[0]]))[:p['shortlist_size']]
    pool=[]; relations=[]
    for j,score in screen:
        comparisons=[(k,daily_correlation(x[train,:,j],x[train,:,k],e[train])) for k in pool]
        known=[(k,c) for k,c in comparisons if c is not None]
        closest=max(known,key=lambda z:z[1],default=(None,None))
        redundant=closest[1] is not None and closest[1]>=p['correlation_limit']
        relations.append(dict(factor_id=ids[j],closest_factor=ids[closest[0]] if closest[0] is not None else None,
            mean_absolute_daily_rank_correlation=closest[1],decision='REDUNDANT' if redundant else 'RETAIN',
            training_score=float(score)))
        if not redundant and len(pool)<p['baseline_size']+p['max_candidates']: pool.append(j)
    pairs=[]; ablations=[]; nonlinear=None; selected=[]
    if len(pool)>=p['baseline_size']:
        baseline=pool[:p['baseline_size']]; candidates=pool[p['baseline_size']:]
        bp=ridge_predict(x,y,e,train,valid,baseline,p,budget,'baseline')
        selected=baseline.copy()
        for j in candidates:
            columns=baseline+[j]
            cp=ridge_predict(x,y,e,train,valid,columns,p,budget,'candidate_addition')
            result=paired(bp,cp,y[valid],returns[valid],e[valid],p)
            # Regress candidate on baseline using training rows only, then test residual IC.
            budget.spend('residual_projection',columns)
            a=np.nan_to_num(x[train][:,:,baseline]); b=np.nan_to_num(x[valid][:,:,baseline])
            mask=e[train]&np.isfinite(x[train,:,j]); design=np.c_[np.ones(mask.sum()),a[mask]]
            coef=np.linalg.lstsq(design,x[train,:,j][mask],rcond=None)[0]
            residual=x[valid,:,j]-(b@coef[1:]+coef[0])
            residual_ic=ic_summary(base.daily_ic(np.where(e[valid],residual,np.nan),y[valid],minimum=p['min_stocks']),p)
            result.update(candidate_id=ids[j],baseline_ids=[ids[k] for k in baseline],residual_rankic=residual_ic,
                complexity=dict(baseline_features=len(baseline),augmented_features=len(columns),
                    baseline_parameters=len(baseline)+1,augmented_parameters=len(columns)+1,
                    estimator='fixed Ridge; no hyperparameter search'),
                comparison_id=json_sha(dict(day=str(dates[day]),baseline=[ids[k] for k in baseline],candidate=ids[j],protocol=p)))
            pairs.append(result)
            if result['status']=='PREDICTIVE_INCREMENT_SUPPORTED': selected.append(j)
        full=ridge_predict(x,y,e,train,valid,pool,p,budget,'full_pool')
        for j in pool:
            without=ridge_predict(x,y,e,train,valid,[k for k in pool if k!=j],p,budget,'leave_one_out')
            ablations.append(dict(removed_factor=ids[j],comparison=paired(without,full,y[valid],returns[valid],e[valid],p)))
        budget.spend('ridge_and_mlp_control',pool,count=3)
        expert=base.fit_experts(x[train][:,:,pool],y[train],e[train],
            len(pool),p['seed'],p['epochs'])
        predictions=base.expert_predict(expert,x[valid][:,:,pool],e[valid])
        nonlinear=paired(predictions[:,:,1],predictions[:,:,2],y[valid],returns[valid],e[valid],p)
        nonlinear['meaning']='same features, Ridge versus fixed MLP; no automatic promotion'
        nonlinear['complexity']=dict(features=len(pool),ridge_parameters=len(pool)+1,mlp_parameters=64*len(pool)+1121)
    desired=np.zeros(len(ids))
    for j in selected: desired[j]=rows[j]['allocation_score']
    old=np.array([prev_weights.get(name,0.) for name in ids])
    # Solve only on current/previous active factors, keeping the 455-name roster explicit.
    use=np.flatnonzero((desired>0)|(old>0)); weights=np.zeros(len(ids))
    if len(use): weights[use]=bounded_weights(desired[use],old[use],p)
    changes=[]
    for j in np.flatnonzero((weights>0)|(old>0)):
        reason='STATE_CONDITIONED' if rows[j]['state_evidence_used'] else 'GLOBAL_EVIDENCE_FALLBACK'
        if desired[j]==0: reason='EXITING_WITH_CHANGE_LIMIT' if weights[j]>0 else 'EXIT_COMPLETED'
        changes.append(dict(factor_id=ids[j],before=float(old[j]),after=float(weights[j]),
            reason=reason,lifecycle=rows[j]['lifecycle']['status'],direction=1))
    return dict(day=str(dates[day]),label_cutoff=str(dates[stop-1]),max_label_event=str(dates[stop-1+p['horizon']]),
        training=[str(dates[fit_start]),str(dates[fit_stop-1])],validation=[str(dates[vs]),str(dates[stop-1])],
        current_state=current,volatility_threshold=threshold,factors=rows,relationships=relations,
        incremental=pairs,ablation=ablations,nonlinear_comparison=nonlinear,
        selected_factors=[ids[j] for j in selected],weights={name:float(weights[j]) for j,name in enumerate(ids) if weights[j]>0},
        cash_weight=float(max(0,1-weights.sum())),changes=changes,factor_states=selected_state,
        budget=dict(limit=budget.maximum,used=sum(ev['fits'] for ev in budget.events),events=budget.events),
        scope='EXPLORATORY_DEVELOPMENT',production_use_allowed=False,independent_evaluation=False,
        requires_portfolio_admission=True)


def compose_factor_scores(x,ids,eligible,weights):
    if len(ids)!=len(set(ids)) or set(weights)-set(ids): raise ValueError('unknown or duplicate factor identity')
    if x.shape[:2]!=eligible.shape or x.shape[-1]!=len(ids): raise ValueError('combination axes mismatch')
    w=np.array([weights.get(f,0.) for f in ids],float)
    if not np.isfinite(w).all() or (w<0).any() or w.sum()>1+1e-7:
        raise ValueError('invalid factor weights')
    if not w.sum(): return np.full(eligible.shape,np.nan),0.
    return np.where(eligible,np.nan_to_num(x)@w,np.nan),float(w.sum())


def load_combination_proposal(report_path,expected_report_sha256,expected_scope):
    """Verified research handoff; the existing portfolio admission still applies."""
    report_path=Path(report_path).resolve()
    if file_sha(report_path)!=expected_report_sha256: raise ValueError('research report changed')
    report=json.loads(report_path.read_text(encoding='utf-8'))
    if report.get('schema')!=SCHEMA or report.get('status')!='COMPLETED_DEVELOPMENT':
        raise ValueError('incomplete D2 report')
    if report['scope']!=expected_scope or report['scope']['code_version']!=code_binding():
        raise ValueError('combination scope/code mismatch')
    path=report_path.parent/'combination_proposal.json'
    if file_sha(path)!=report['artifacts']['combination_proposal.json']: raise ValueError('proposal changed')
    proposal=json.loads(path.read_text(encoding='utf-8'))
    if proposal['scope']!=expected_scope or proposal['production_use_allowed'] is not False or proposal['requires_portfolio_admission'] is not True:
        raise ValueError('invalid proposal authority')
    factors=proposal['factors']; ids=[f['factor_id'] for f in factors]; w=np.array([f['weight'] for f in factors])
    if len(ids)!=len(set(ids)) or not np.isfinite(w).all() or (w<0).any() or (w>report['protocol']['max_factor_weight']+1e-7).any():
        raise ValueError('invalid proposal weights')
    if any(f['direction']!=1 for f in factors) or abs(float(w.sum())+proposal['cash_weight']-1)>1e-7:
        raise ValueError('proposal direction/budget mismatch')
    return proposal
